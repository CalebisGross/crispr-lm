"""PyTorch hook utilities for activation capture and patching.

These context managers install forward hooks on named modules to either cache
their outputs (capture) or replace them with pre-computed tensors (patch).
Hooks are always cleaned up on exit, including on exception.

Handles the common case where attention modules return tuples
(hidden_states, attn_weights/cache) while MLP modules return plain tensors.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

import torch
import torch.nn as nn


def get_module_by_name(model: nn.Module, name: str) -> nn.Module:
    """Resolve a dot-separated module name to the actual module.

    Parameters
    ----------
    model : nn.Module
        The root model.
    name : str
        Dot-separated path, e.g. "model.layers.0.self_attn".

    Returns
    -------
    nn.Module

    Raises
    ------
    AttributeError
        If any component in the path doesn't exist.
    """
    module = model
    for attr in name.split("."):
        module = getattr(module, attr)
    return module


def detect_model_structure(model: nn.Module) -> tuple[str, str]:
    """Detect the layers prefix and embedding module name for a transformer model.

    Handles standard models (``model.layers``, ``model.embed_tokens``) and multimodal
    models with nested language models (``model.language_model.layers``,
    ``model.language_model.embed_tokens``).

    Parameters
    ----------
    model : nn.Module
        The model to inspect.

    Returns
    -------
    tuple of (str, str)
        (layers_prefix, embed_module_name). For example:
        - ``("model.layers", "model.embed_tokens")`` for Qwen, Llama
        - ``("model.language_model.layers", "model.language_model.embed_tokens")`` for Gemma 4

    Raises
    ------
    ValueError
        If no layers structure is found.
    """
    # Search paths in order of specificity
    search_paths = [
        ("model.layers", "model.embed_tokens"),
        ("model.language_model.layers", "model.language_model.embed_tokens"),
    ]

    for layers_prefix, embed_name in search_paths:
        try:
            layers = get_module_by_name(model, layers_prefix)
            if hasattr(layers, "__len__") and len(layers) > 0:
                # Verify embed_tokens exists too
                get_module_by_name(model, embed_name)
                return layers_prefix, embed_name
        except AttributeError:
            continue

    raise ValueError(
        f"Model {type(model).__name__} has no recognized layers structure. "
        "Searched: model.layers, model.language_model.layers"
    )


def get_traceable_modules(model: nn.Module) -> list[str]:
    """Return module names suitable for causal tracing.

    For transformer models with a ``model.layers`` or ``model.language_model.layers``
    structure, returns all attention and MLP submodule names per layer.

    Parameters
    ----------
    model : nn.Module
        The model to inspect.

    Returns
    -------
    list of str
        Module names in layer order: [layer0.attn, layer0.mlp, layer1.attn, ...].

    Raises
    ------
    ValueError
        If the model doesn't have a recognized layers structure.
    """
    layers_prefix, _ = detect_model_structure(model)
    layers = get_module_by_name(model, layers_prefix)

    modules = []
    for i in range(len(layers)):
        layer = layers[i]
        # Check for attention and MLP submodules
        attn_name = None
        for candidate in ["self_attn", "attention"]:
            if hasattr(layer, candidate):
                attn_name = candidate
                break
        mlp_name = None
        for candidate in ["mlp", "feed_forward"]:
            if hasattr(layer, candidate):
                mlp_name = candidate
                break

        if attn_name:
            modules.append(f"{layers_prefix}.{i}.{attn_name}")
        if mlp_name:
            modules.append(f"{layers_prefix}.{i}.{mlp_name}")

    if not modules:
        raise ValueError(f"Found layers in {type(model).__name__} but no attention/mlp submodules.")
    return modules


def _extract_hidden_states(output: torch.Tensor | tuple) -> torch.Tensor:
    """Extract the hidden states tensor from a module output.

    Attention modules return tuples (hidden_states, ...), MLP modules return
    plain tensors. This handles both.
    """
    if isinstance(output, tuple):
        return output[0]
    return output


def _replace_hidden_states(
    output: torch.Tensor | tuple, replacement: torch.Tensor
) -> torch.Tensor | tuple:
    """Replace the hidden states in a module output, preserving tuple structure."""
    if isinstance(output, tuple):
        return (replacement,) + output[1:]
    return replacement


@contextmanager
def capture_activations(
    model: nn.Module,
    module_names: list[str],
) -> Generator[dict[str, torch.Tensor], None, None]:
    """Context manager that captures output activations from named modules.

    Captures the hidden states tensor from each module's forward pass output.
    For attention modules that return tuples, captures only element [0].

    Parameters
    ----------
    model : nn.Module
        The model to hook.
    module_names : list of str
        Dot-separated module names to capture, e.g. ["model.layers.0.self_attn"].

    Yields
    ------
    dict of str -> Tensor
        Maps module name to captured output tensor. Populated during forward pass.

    Examples
    --------
    >>> with capture_activations(model, ["model.layers.0.mlp"]) as cache:
    ...     model(input_ids)
    >>> cache["model.layers.0.mlp"].shape
    torch.Size([1, 10, 1536])
    """
    cache: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(name: str):
        def hook_fn(module, input, output):
            cache[name] = _extract_hidden_states(output).detach()

        return hook_fn

    try:
        for name in module_names:
            module = get_module_by_name(model, name)
            handle = module.register_forward_hook(make_hook(name))
            handles.append(handle)
        yield cache
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def patch_activations(
    model: nn.Module,
    patches: dict[str, torch.Tensor],
) -> Generator[None, None, None]:
    """Context manager that replaces output activations of named modules.

    During the forward pass, when a patched module produces output, its hidden
    states are replaced with the corresponding tensor from ``patches``.
    Preserves tuple structure for attention modules.

    Parameters
    ----------
    model : nn.Module
        The model to hook.
    patches : dict of str -> Tensor
        Maps module name to the replacement tensor.

    Examples
    --------
    >>> with patch_activations(model, {"model.layers.5.mlp": clean_mlp_output}):
    ...     output = model(corrupted_input_ids)
    """
    handles = []

    def make_hook(name: str):
        def hook_fn(module, input, output):
            return _replace_hidden_states(output, patches[name])

        return hook_fn

    try:
        for name in patches:
            module = get_module_by_name(model, name)
            handle = module.register_forward_hook(make_hook(name))
            handles.append(handle)
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def corrupt_embeddings(
    model: nn.Module,
    noise: torch.Tensor,
    embedding_module_name: str = "model.embed_tokens",
) -> Generator[None, None, None]:
    """Context manager that adds pre-generated noise to embedding outputs.

    Parameters
    ----------
    model : nn.Module
        The model to hook.
    noise : Tensor
        Noise tensor to add, same shape as embedding output [batch, seq_len, hidden].
    embedding_module_name : str
        Name of the embedding module.
    """
    handles = []

    def hook_fn(module, input, output):
        return output + noise

    try:
        embed_module = get_module_by_name(model, embedding_module_name)
        handle = embed_module.register_forward_hook(hook_fn)
        handles.append(handle)
        yield
    finally:
        for handle in handles:
            handle.remove()
