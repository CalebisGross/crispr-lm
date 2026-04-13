"""Activation patching for causal tracing of model defects.

Implements the causal tracing algorithm from Meng et al. (2022):
1. Run clean forward pass, cache all component activations
2. Run corrupted forward pass (noised embeddings)
3. For each component: restore its clean activation in the corrupted pass,
   measure the change in P(target_token)

The causal effect of a component is how much restoring it alone recovers the
model's ability to produce the correct output.

References:
    Meng et al. (2022) "Locating and Editing Factual Associations in GPT"
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from crispr_lm.data.failure_cases import FailureCase
from crispr_lm.tracing.hooks import (
    capture_activations,
    corrupt_embeddings,
    detect_model_structure,
    get_module_by_name,
    get_traceable_modules,
    patch_activations,
)


@dataclass
class TracingConfig:
    """Configuration for causal tracing.

    Parameters
    ----------
    noise_sigma_multiplier : float
        Multiply embedding std by this for corruption noise. Default 3.0 (Meng et al.).
    seed : int
        Random seed for reproducibility.
    device : str
        "cuda" or "cpu".
    dtype : torch.dtype
        Model precision.
    """

    noise_sigma_multiplier: float = 3.0
    seed: int = 42
    device: str = "cuda"
    dtype: torch.dtype = torch.float16


@dataclass
class TracingResult:
    """Result of causal tracing on a single failure case.

    Parameters
    ----------
    case_id : str
        The failure case ID.
    component_names : list of str
        Module names for each component.
    causal_effects : np.ndarray
        Causal effect score per component (absolute formulation).
    contrastive_effects : np.ndarray
        Contrastive causal effects: delta(P(correct) - P(incorrect)).
    p_correct_clean : float
        P(correct_token) in clean forward pass.
    p_incorrect_clean : float
        P(incorrect_token) in clean forward pass.
    p_correct_corrupted : float
        P(correct_token) in fully corrupted forward pass.
    p_incorrect_corrupted : float
        P(incorrect_token) in fully corrupted forward pass.
    p_correct_patched : dict of str -> float
        P(correct_token) when each component is restored.
    p_incorrect_patched : dict of str -> float
        P(incorrect_token) when each component is restored.
    noise_sigma : float
        Noise sigma used for corruption.
    config : TracingConfig
        The configuration used.
    """

    case_id: str
    component_names: list[str]
    causal_effects: np.ndarray
    contrastive_effects: np.ndarray
    p_correct_clean: float
    p_incorrect_clean: float
    p_correct_corrupted: float
    p_incorrect_corrupted: float
    p_correct_patched: dict[str, float] = field(default_factory=dict)
    p_incorrect_patched: dict[str, float] = field(default_factory=dict)
    noise_sigma: float = 0.0
    config: TracingConfig = field(default_factory=TracingConfig)


def _get_embed_module_name(model: nn.Module) -> str:
    """Return the embedding module name for this model architecture."""
    _, embed_name = detect_model_structure(model)
    return embed_name


def compute_noise_sigma(model: nn.Module, config: TracingConfig) -> float:
    """Compute corruption noise sigma from embedding weight statistics.

    sigma = config.noise_sigma_multiplier * std(embedding_weights)

    Parameters
    ----------
    model : nn.Module
        The model (must have an embedding layer).
    config : TracingConfig
        Configuration with noise_sigma_multiplier.

    Returns
    -------
    float
        The noise standard deviation.
    """
    embed_name = _get_embed_module_name(model)
    embed = get_module_by_name(model, embed_name)
    embed_std = embed.weight.data.float().std().item()
    return config.noise_sigma_multiplier * embed_std


def _get_token_id(tokenizer: PreTrainedTokenizerBase, token_str: str) -> int:
    """Convert a token string to a single token ID.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        The tokenizer.
    token_str : str
        The token string (e.g. " Canberra").

    Returns
    -------
    int
        The token ID for the first token of the string.

    Raises
    ------
    ValueError
        If the string encodes to zero tokens.
    """
    ids = tokenizer.encode(token_str, add_special_tokens=False)
    if len(ids) == 0:
        raise ValueError(f"Token string '{token_str}' encodes to zero tokens")
    return ids[0]


def _get_next_token_probs(
    logits: torch.Tensor,
    correct_id: int,
    incorrect_id: int,
) -> tuple[float, float]:
    """Extract P(correct) and P(incorrect) from logits at last position.

    Parameters
    ----------
    logits : Tensor
        Model output logits, shape [batch, seq_len, vocab_size].
    correct_id : int
        Token ID for the correct response.
    incorrect_id : int
        Token ID for the incorrect response.

    Returns
    -------
    tuple of (float, float)
        (P(correct), P(incorrect)) after softmax.
    """
    last_logits = logits[0, -1, :].float()
    probs = torch.softmax(last_logits, dim=-1)
    return probs[correct_id].item(), probs[incorrect_id].item()


def _generate_noise(
    model: nn.Module,
    input_ids: torch.Tensor,
    sigma: float,
    seed: int,
) -> torch.Tensor:
    """Generate noise tensor for embedding corruption.

    Produces a deterministic noise tensor matching the embedding output shape.

    Parameters
    ----------
    model : nn.Module
        The model.
    input_ids : Tensor
        Input token IDs, shape [1, seq_len].
    sigma : float
        Noise standard deviation.
    seed : int
        Random seed.

    Returns
    -------
    Tensor
        Noise tensor, shape [1, seq_len, hidden_dim].
    """
    embed_name = _get_embed_module_name(model)
    embed = get_module_by_name(model, embed_name)
    hidden_dim = embed.weight.shape[1]
    seq_len = input_ids.shape[1]

    rng = torch.Generator(device=input_ids.device)
    rng.manual_seed(seed)

    noise = torch.randn(
        1,
        seq_len,
        hidden_dim,
        generator=rng,
        device=input_ids.device,
        dtype=embed.weight.dtype,
    )
    return noise * sigma


@torch.no_grad()
def causal_trace(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    case: FailureCase,
    config: TracingConfig,
    module_names: list[str] | None = None,
) -> TracingResult:
    """Run full causal tracing on a single failure case.

    Algorithm:
    1. Clean pass: cache activations from all components, get P(correct) and P(incorrect)
    2. Corrupted pass: add Gaussian noise to embeddings, get P(correct) and P(incorrect)
    3. For each component: run corrupted pass but restore that component's clean activation,
       measure P(correct) and P(incorrect)
    4. Causal effect = P(correct | patched) - P(correct | corrupted)
    5. Contrastive effect = [P(correct) - P(incorrect)] | patched
                          - [P(correct) - P(incorrect)] | corrupted

    Parameters
    ----------
    model : nn.Module
        The language model (must support model.embed_tokens and model.layers).
    tokenizer : PreTrainedTokenizerBase
        The tokenizer for the model.
    case : FailureCase
        The failure case to trace.
    config : TracingConfig
        Tracing configuration.
    module_names : list of str, optional
        Module names to trace. If None, auto-detects from model.

    Returns
    -------
    TracingResult
        Per-component causal effects and metadata.
    """
    if module_names is None:
        module_names = get_traceable_modules(model)
    components: list[str] = module_names

    # Tokenize
    input_ids = tokenizer.encode(case.prompt, return_tensors="pt").to(config.device)
    correct_id = _get_token_id(tokenizer, case.correct_token)
    incorrect_id = _get_token_id(tokenizer, case.incorrect_token)

    # Detect embedding module for this architecture
    embed_name = _get_embed_module_name(model)

    # Compute noise
    sigma = compute_noise_sigma(model, config)
    noise = _generate_noise(model, input_ids, sigma, config.seed)

    # 1. Clean pass: cache all component activations
    with capture_activations(model, components) as clean_cache:
        clean_logits = model(input_ids).logits
    p_correct_clean, p_incorrect_clean = _get_next_token_probs(
        clean_logits, correct_id, incorrect_id
    )

    # 2. Corrupted pass: noise on embeddings
    with corrupt_embeddings(model, noise, embedding_module_name=embed_name):
        corrupted_logits = model(input_ids).logits
    p_correct_corrupted, p_incorrect_corrupted = _get_next_token_probs(
        corrupted_logits, correct_id, incorrect_id
    )

    # 3. For each component: restore clean activation in corrupted pass
    p_correct_patched = {}
    p_incorrect_patched = {}
    causal_effects = np.zeros(len(components))
    contrastive_effects = np.zeros(len(components))

    corrupted_contrast = p_correct_corrupted - p_incorrect_corrupted

    for i, name in enumerate(components):
        # Corrupted pass with this one component restored
        with corrupt_embeddings(model, noise, embedding_module_name=embed_name):
            with patch_activations(model, {name: clean_cache[name]}):
                patched_logits = model(input_ids).logits

        p_c, p_i = _get_next_token_probs(patched_logits, correct_id, incorrect_id)
        p_correct_patched[name] = p_c
        p_incorrect_patched[name] = p_i

        # Absolute causal effect
        causal_effects[i] = p_c - p_correct_corrupted
        # Contrastive causal effect
        contrastive_effects[i] = (p_c - p_i) - corrupted_contrast

    return TracingResult(
        case_id=case.id,
        component_names=components,
        causal_effects=causal_effects,
        contrastive_effects=contrastive_effects,
        p_correct_clean=p_correct_clean,
        p_incorrect_clean=p_incorrect_clean,
        p_correct_corrupted=p_correct_corrupted,
        p_incorrect_corrupted=p_incorrect_corrupted,
        p_correct_patched=p_correct_patched,
        p_incorrect_patched=p_incorrect_patched,
        noise_sigma=sigma,
        config=config,
    )
