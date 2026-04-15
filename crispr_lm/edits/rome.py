"""ROME: Rank-One Model Editing (Meng et al., NeurIPS 2022).

Applies a rank-1 update to an MLP's value projection (down_proj) to change
the model's factual association for a specific prompt. The update is computed
to minimize disruption to the model's behavior on other inputs (via covariance
normalization).

Algorithm:
    1. Compute key vector k* (MLP input at target layer for the prompt)
    2. Compute covariance C of MLP inputs over diverse texts
    3. Optimize target value v* to maximize P(correct_token)
    4. Rank-1 update: delta_W = (v* - W @ k*) @ (C_inv @ k*).T / (k*.T @ C_inv @ k*)
    5. Apply: W_new = W + delta_W

References:
    Meng et al. (2022) "Locating and Editing Factual Associations in GPT"
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from crispr_lm.tracing.hooks import get_module_by_name

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ROMEConfig:
    """Configuration for a ROME edit."""

    n_covariance_samples: int = 200
    covariance_seq_len: int = 128
    v_lr: float = 5e-1
    v_steps: int = 10
    v_weight_decay: float = 0.0625  # KL-penalty weight
    n_key_contexts: int = 5
    seed: int = 42
    device: str = "cuda"
    dtype: torch.dtype = torch.float16


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class ROMEResult:
    """Result of a ROME edit computation."""

    delta_W: torch.Tensor  # rank-1 update to apply to down_proj.weight
    k_star: torch.Tensor  # key vector used
    v_star: torch.Tensor  # optimized target value
    target_layer: str  # MLP module name
    loss_history: list[float]  # optimization loss per step


# ---------------------------------------------------------------------------
# Key vector computation
# ---------------------------------------------------------------------------

# Prefixes for computing key vector across diverse contexts
_KEY_PREFIXES = [
    "",
    "In summary, ",
    "The answer is that ",
    "According to Wikipedia, ",
    "It is well known that ",
]


def compute_key_vector(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    mlp_module_name: str,
    config: ROMEConfig,
) -> torch.Tensor:
    """Compute the key vector k* for a prompt at the target MLP's down_proj.

    k* = mean of down_proj input vectors across diverse prefix contexts.
    The down_proj input is the intermediate representation after gate*up,
    which is the "key" in ROME's key-value formulation for SwiGLU MLPs.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    prompt : str
        The failure case prompt (e.g., "The capital of Australia is").
    mlp_module_name : str
        Full module path (e.g., "model.layers.5.mlp").
    config : ROMEConfig

    Returns
    -------
    Tensor
        Key vector of shape [intermediate_size], on config.device.
    """
    model.eval()
    prefixes = _KEY_PREFIXES[: config.n_key_contexts]
    k_vectors = []

    for prefix in prefixes:
        text = prefix + prompt
        inputs = tokenizer(text, return_tensors="pt").to(config.device)
        seq_len = inputs["input_ids"].shape[1]

        # Capture down_proj input (intermediate representation after gate*up).
        # This is the "key" for the down_proj weight matrix.
        down_proj = get_module_by_name(model, f"{mlp_module_name}.down_proj")
        captured = {}

        def pre_hook(module, args):
            inp = args[0] if isinstance(args, tuple) else args
            captured["input"] = inp.detach()
            return None

        handle = down_proj.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                model(**inputs)
        finally:
            handle.remove()

        # Take the last token position
        k = captured["input"][0, seq_len - 1, :].float()
        k_vectors.append(k)

    k_star = torch.stack(k_vectors).mean(dim=0)
    return k_star.to(config.device)


# ---------------------------------------------------------------------------
# Covariance computation
# ---------------------------------------------------------------------------


def compute_covariance(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    mlp_module_name: str,
    config: ROMEConfig,
) -> torch.Tensor:
    """Compute covariance matrix C of down_proj input vectors over diverse texts.

    C = (1/N) * sum_i(k_i @ k_i.T) where k_i is the down_proj input
    (intermediate representation) at the last token of each text.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    texts : list[str]
        Diverse sentences for covariance estimation.
    mlp_module_name : str
    config : ROMEConfig

    Returns
    -------
    Tensor
        Covariance matrix of shape [intermediate_size, intermediate_size], float32.
    """
    model.eval()
    down_proj = get_module_by_name(model, f"{mlp_module_name}.down_proj")
    k_list = []

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            max_length=config.covariance_seq_len,
            truncation=True,
        ).to(config.device)
        seq_len = inputs["input_ids"].shape[1]

        captured = {}

        def pre_hook(module, args):
            inp = args[0] if isinstance(args, tuple) else args
            captured["input"] = inp.detach()
            return None

        handle = down_proj.register_forward_pre_hook(pre_hook)
        try:
            with torch.no_grad():
                model(**inputs)
        finally:
            handle.remove()

        k = captured["input"][0, seq_len - 1, :].float()
        k_list.append(k)

    K = torch.stack(k_list)  # [N, intermediate_size]
    C = (K.T @ K) / K.shape[0]  # [intermediate_size, intermediate_size]
    return C.to(config.device)


# ---------------------------------------------------------------------------
# Target value optimization
# ---------------------------------------------------------------------------


def optimize_target_value(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    correct_token: str,
    mlp_module_name: str,
    config: ROMEConfig,
) -> tuple[torch.Tensor, list[float]]:
    """Optimize v* to maximize P(correct_token) when injected at the MLP output.

    Runs gradient descent on a delta vector added to the MLP's output,
    optimizing for next-token probability of correct_token with a KL penalty
    to avoid large deviations from the original output.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    prompt : str
    correct_token : str
    mlp_module_name : str
    config : ROMEConfig

    Returns
    -------
    tuple of (Tensor, list[float])
        (v_star, loss_history) where v_star is shape [hidden_size].
    """
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(config.device)
    correct_id = tokenizer.encode(correct_token, add_special_tokens=False)
    if not correct_id:
        raise ValueError(f"Cannot tokenize correct_token: '{correct_token}'")
    correct_id = correct_id[0]

    # Get original MLP output and logits
    mlp = get_module_by_name(model, mlp_module_name)
    original_output = {}

    def capture_hook(module, args, output):
        if isinstance(output, tuple):
            original_output["val"] = output[0].detach().clone()
        else:
            original_output["val"] = output.detach().clone()
        return output

    handle = mlp.register_forward_hook(capture_hook)
    with torch.no_grad():
        base_logits = model(**inputs).logits[0, -1, :]
    handle.remove()

    base_log_probs = torch.nn.functional.log_softmax(base_logits.float(), dim=-1)

    # Optimize delta to add to MLP output
    seq_len = inputs["input_ids"].shape[1]
    delta = torch.zeros(
        original_output["val"].shape[-1],
        device=config.device,
        dtype=torch.float32,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam([delta], lr=config.v_lr)

    loss_history = []
    for _ in range(config.v_steps):

        def edit_hook(module, args, output):
            if isinstance(output, tuple):
                h = output[0]
                # Only modify last token position
                modified = h.clone()
                modified[0, seq_len - 1, :] = h[0, seq_len - 1, :] + delta.to(h.dtype)
                return (modified,) + output[1:]
            else:
                modified = output.clone()
                modified[0, seq_len - 1, :] = output[0, seq_len - 1, :] + delta.to(output.dtype)
                return modified

        handle = mlp.register_forward_hook(edit_hook)
        logits = model(**inputs).logits[0, -1, :]
        handle.remove()

        log_probs = torch.nn.functional.log_softmax(logits.float(), dim=-1)

        # Negative log prob of correct token (minimize = maximize P(correct))
        nll = -log_probs[correct_id]

        # KL divergence penalty (keep distribution close to original)
        kl = torch.nn.functional.kl_div(
            log_probs, base_log_probs.exp(), reduction="batchmean", log_target=False
        )

        loss = nll + config.v_weight_decay * kl
        loss_history.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # v* = original MLP output + optimized delta at the last token
    v_star = (original_output["val"][0, seq_len - 1, :].float() + delta.detach()).to(config.device)
    return v_star, loss_history


# ---------------------------------------------------------------------------
# Rank-1 update computation
# ---------------------------------------------------------------------------


def compute_rome_update(
    k_star: torch.Tensor,
    v_star: torch.Tensor,
    W: torch.Tensor,
    C_inv: torch.Tensor,
) -> torch.Tensor:
    """Compute the rank-1 weight update for ROME.

    delta_W = (v* - W @ k*) @ (C_inv @ k*).T / (k*.T @ C_inv @ k*)

    For SwiGLU MLPs, W = down_proj.weight [hidden_size, intermediate_size],
    k* is in intermediate_size (down_proj input), v* is in hidden_size
    (desired down_proj output), C_inv is [intermediate_size, intermediate_size].

    Parameters
    ----------
    k_star : Tensor [intermediate_size]
    v_star : Tensor [hidden_size] (desired down_proj output)
    W : Tensor [hidden_size, intermediate_size] (down_proj.weight)
    C_inv : Tensor [intermediate_size, intermediate_size] (inverse covariance)

    Returns
    -------
    Tensor [hidden_size, intermediate_size] — same shape as W
    """
    k = k_star.float()
    v = v_star.float()
    W_f = W.float()

    # Residual: what we need to add to down_proj output
    residual = v - W_f @ k  # [hidden_size]

    # Normalized direction in intermediate key space
    C_inv_k = C_inv @ k  # [intermediate_size]
    denominator = k @ C_inv_k  # scalar
    direction = C_inv_k / denominator  # [intermediate_size]

    # Rank-1 update: outer product [hidden_size, 1] @ [1, intermediate_size]
    delta_W = residual.unsqueeze(1) @ direction.unsqueeze(0)

    return delta_W


# ---------------------------------------------------------------------------
# Edit application
# ---------------------------------------------------------------------------


@contextmanager
def apply_edit(
    model: nn.Module,
    mlp_module_name: str,
    delta_W: torch.Tensor,
) -> Generator[None, None, None]:
    """Apply a rank-1 weight edit, restoring on exit.

    Modifies the down_proj.weight of the target MLP in-place, then restores
    the original weights when the context manager exits.

    Parameters
    ----------
    model : nn.Module
    mlp_module_name : str
        e.g., "model.layers.5.mlp"
    delta_W : Tensor
        The rank-1 update to add to down_proj.weight.
    """
    down_proj = get_module_by_name(model, f"{mlp_module_name}.down_proj")
    original = down_proj.weight.data.clone()
    try:
        down_proj.weight.data += delta_W.to(down_proj.weight.dtype).to(down_proj.weight.device)
        yield
    finally:
        down_proj.weight.data.copy_(original)


# ---------------------------------------------------------------------------
# High-level API
# ---------------------------------------------------------------------------


def rome_edit(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    correct_token: str,
    mlp_module_name: str,
    covariance_texts: list[str],
    config: ROMEConfig | None = None,
    C_cache: dict[str, torch.Tensor] | None = None,
) -> ROMEResult:
    """Compute a ROME edit for a single failure case.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    prompt : str
        The failure case prompt.
    correct_token : str
        The correct next token the model should produce.
    mlp_module_name : str
        Target MLP module path.
    covariance_texts : list[str]
        Diverse texts for covariance estimation.
    config : ROMEConfig, optional
    C_cache : dict, optional
        Cache of precomputed covariance matrices, keyed by mlp_module_name.
        If provided and the key exists, skips covariance computation.

    Returns
    -------
    ROMEResult
    """
    if config is None:
        config = ROMEConfig()

    # Step 1: Key vector
    k_star = compute_key_vector(model, tokenizer, prompt, mlp_module_name, config)

    # Step 2: Covariance (with caching)
    if C_cache is not None and mlp_module_name in C_cache:
        C = C_cache[mlp_module_name]
    else:
        C = compute_covariance(model, tokenizer, covariance_texts, mlp_module_name, config)
        if C_cache is not None:
            C_cache[mlp_module_name] = C

    # Step 3: Inverse covariance (regularized)
    C_reg = C + 1e-5 * torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    C_inv = torch.linalg.inv(C_reg)

    # Step 4: Target value
    v_star, loss_history = optimize_target_value(
        model, tokenizer, prompt, correct_token, mlp_module_name, config
    )

    # Step 5: Rank-1 update
    down_proj = get_module_by_name(model, f"{mlp_module_name}.down_proj")
    W = down_proj.weight.data  # [hidden_size, intermediate_size]
    delta_W = compute_rome_update(k_star, v_star, W, C_inv)

    return ROMEResult(
        delta_W=delta_W,
        k_star=k_star,
        v_star=v_star,
        target_layer=mlp_module_name,
        loss_history=loss_history,
    )
