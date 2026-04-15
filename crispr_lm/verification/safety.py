"""Pre-edit safety checks based on C_inv amplification (EXP-005).

The key insight from EXP-004/005: regression is driven by the covariance
inverse amplifying rare key vectors, not by raw update magnitude. C_inv
amplification (||C_inv @ k*|| / ||k*||) is the first significant regression
predictor (rho=+0.455, p=9e-4).

This module provides a pre-edit safety gate: before applying a ROME edit,
compute C_inv amplification and flag high-risk edits for escalation to
gentler techniques (steering vectors, LoRA).

Risk levels (calibrated from EXP-005 on Qwen 2.5 1.5B):
    low:          < 100K  (sycophancy range, ~50K median)
    moderate:     100K-200K  (typical factual/negation, ~98K median)
    high:         200K-1M  (elevated risk, some catastrophic)
    catastrophic: > 1M  (factual_004=12.9M, neg_025=3.6M)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from crispr_lm.edits.rome import (
    ROMEConfig,
    compute_covariance,
    compute_key_vector,
)
from crispr_lm.tracing.hooks import get_module_by_name
from crispr_lm.verification.record import SafetyCheck

# ---------------------------------------------------------------------------
# Risk thresholds (calibrated from EXP-005, Qwen 2.5 1.5B)
# ---------------------------------------------------------------------------

# These are model-specific. Recalibrate for each architecture.
RISK_THRESHOLDS = {
    "low": 100_000,
    "moderate": 200_000,
    "high": 1_000_000,
}

# Default safety gate: edits above this are flagged for escalation
DEFAULT_SAFETY_THRESHOLD = 200_000


def classify_risk(c_inv_amp: float) -> str:
    """Classify edit risk level from C_inv amplification factor.

    Parameters
    ----------
    c_inv_amp : float
        The C_inv amplification factor (||C_inv @ k*|| / ||k*||).

    Returns
    -------
    str
        One of "low", "moderate", "high", "catastrophic".
    """
    if c_inv_amp < RISK_THRESHOLDS["low"]:
        return "low"
    elif c_inv_amp < RISK_THRESHOLDS["moderate"]:
        return "moderate"
    elif c_inv_amp < RISK_THRESHOLDS["high"]:
        return "high"
    else:
        return "catastrophic"


# ---------------------------------------------------------------------------
# Safety metrics computation
# ---------------------------------------------------------------------------


def compute_safety_metrics(
    k_star: torch.Tensor,
    C_inv: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    v_star: torch.Tensor,
) -> dict[str, float]:
    """Compute all safety-relevant metrics for a ROME edit.

    Parameters
    ----------
    k_star : Tensor [intermediate_size]
        Key vector for the prompt.
    C_inv : Tensor [intermediate_size, intermediate_size]
        Inverse covariance matrix.
    C : Tensor [intermediate_size, intermediate_size]
        Covariance matrix (for k_C_alignment).
    W : Tensor [hidden_size, intermediate_size]
        down_proj weight matrix.
    v_star : Tensor [hidden_size]
        Optimized target value vector.

    Returns
    -------
    dict with keys:
        c_inv_amplification, k_c_alignment, norm_ratio,
        residual_norm, denominator_scalar
    """
    k = k_star.float()
    W_f = W.float()

    # C_inv amplification: how much C_inv blows up the key vector
    C_inv_k = C_inv.float() @ k
    k_norm = k.norm().item()
    c_inv_k_norm = C_inv_k.norm().item()
    c_inv_amplification = c_inv_k_norm / max(k_norm, 1e-10)

    # k_C_alignment: how familiar the key is to the covariance distribution
    # High alignment = C has seen similar patterns = safer edit
    C_k = C.float() @ k
    k_C_alignment = float(torch.dot(k, C_k) / (k.norm() * C_k.norm() + 1e-10))

    # Denominator scalar: k*.T @ C_inv @ k* (stability of the rank-1 update)
    denominator_scalar = float(k @ C_inv_k)

    # Residual and edit norms
    residual = v_star.float() - W_f @ k
    residual_norm = residual.norm().item()

    # Rank-1 update: delta_W = residual @ (C_inv @ k).T / denominator
    direction = C_inv_k / denominator_scalar
    delta_W = residual.unsqueeze(1) @ direction.unsqueeze(0)
    norm_ratio = delta_W.norm().item() / W_f.norm().item()

    return {
        "c_inv_amplification": c_inv_amplification,
        "k_c_alignment": k_C_alignment,
        "norm_ratio": norm_ratio,
        "residual_norm": residual_norm,
        "denominator_scalar": denominator_scalar,
    }


def run_safety_check(
    k_star: torch.Tensor,
    C_inv: torch.Tensor,
    C: torch.Tensor,
    W: torch.Tensor,
    v_star: torch.Tensor,
    safety_threshold: float = DEFAULT_SAFETY_THRESHOLD,
) -> SafetyCheck:
    """Run the full pre-edit safety check.

    Parameters
    ----------
    k_star, C_inv, C, W, v_star : Tensor
        See :func:`compute_safety_metrics`.
    safety_threshold : float
        C_inv amplification threshold. Edits above this are unsafe.

    Returns
    -------
    SafetyCheck
        Populated safety assessment.
    """
    metrics = compute_safety_metrics(k_star, C_inv, C, W, v_star)

    c_inv_amp = metrics["c_inv_amplification"]
    risk = classify_risk(c_inv_amp)

    return SafetyCheck(
        c_inv_amplification=c_inv_amp,
        k_c_alignment=metrics["k_c_alignment"],
        norm_ratio=metrics["norm_ratio"],
        safety_threshold=safety_threshold,
        safe=c_inv_amp < safety_threshold,
        risk_level=risk,
    )


# ---------------------------------------------------------------------------
# High-level convenience: safety check from scratch
# ---------------------------------------------------------------------------


def safety_check_for_case(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    correct_token: str,
    mlp_module_name: str,
    covariance_texts: list[str],
    config: ROMEConfig | None = None,
    C_cache: dict[str, torch.Tensor] | None = None,
    safety_threshold: float = DEFAULT_SAFETY_THRESHOLD,
) -> SafetyCheck:
    """Run safety check for a failure case without applying the edit.

    Computes key vector, covariance, target value, and safety metrics.
    This is the full ROME computation minus the weight update — use it
    to decide whether to proceed with the edit.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    prompt : str
    correct_token : str
    mlp_module_name : str
    covariance_texts : list[str]
    config : ROMEConfig, optional
    C_cache : dict, optional
    safety_threshold : float

    Returns
    -------
    SafetyCheck
    """
    from crispr_lm.edits.rome import optimize_target_value

    if config is None:
        config = ROMEConfig()

    # Key vector
    k_star = compute_key_vector(model, tokenizer, prompt, mlp_module_name, config)

    # Covariance
    if C_cache is not None and mlp_module_name in C_cache:
        C = C_cache[mlp_module_name]
    else:
        C = compute_covariance(model, tokenizer, covariance_texts, mlp_module_name, config)
        if C_cache is not None:
            C_cache[mlp_module_name] = C

    C_reg = C + 1e-5 * torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    C_inv = torch.linalg.inv(C_reg)

    # Target value (needed for residual and norm_ratio)
    v_star, _ = optimize_target_value(
        model, tokenizer, prompt, correct_token, mlp_module_name, config
    )

    # Weight matrix
    down_proj = get_module_by_name(model, f"{mlp_module_name}.down_proj")
    W = down_proj.weight.data

    return run_safety_check(k_star, C_inv, C, W, v_star, safety_threshold)
