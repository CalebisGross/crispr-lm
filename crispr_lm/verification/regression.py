"""Regression testing for model edits.

Measures collateral damage from edits via:
- Perplexity delta on held-out text (primary)
- KL divergence between pre-edit and post-edit distributions
- Cross-category regression (fixing one category degrades another)
- Regression budget enforcement (0.5% PPL from design spec)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from crispr_lm.verification.evaluate import measure_perplexity, measure_token_probs

# ---------------------------------------------------------------------------
# KL divergence measurement
# ---------------------------------------------------------------------------


def measure_kl_divergence(
    model_pre: nn.Module,
    model_post: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    device: str = "cuda",
    max_length: int = 128,
) -> float:
    """Compute mean KL(post || pre) over next-token distributions.

    For each text, compares the full vocabulary distribution at the last
    token position. This catches distributional shifts that perplexity
    (which only looks at the correct next token) might miss.

    Parameters
    ----------
    model_pre : nn.Module
        Model state before the edit (or a separate copy).
    model_post : nn.Module
        Model state after the edit.
    tokenizer : PreTrainedTokenizerBase
    texts : list[str]
        Neutral texts for comparison.
    device : str
    max_length : int

    Returns
    -------
    float
        Mean KL divergence (nats). 0 = identical distributions.
    """
    total_kl = 0.0
    n_valid = 0

    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True).to(
            device
        )

        if inputs["input_ids"].shape[1] < 2:
            continue

        with torch.no_grad():
            logits_pre = model_pre(**inputs).logits[0, -1, :].float()
            logits_post = model_post(**inputs).logits[0, -1, :].float()

        log_probs_pre = F.log_softmax(logits_pre, dim=-1)
        log_probs_post = F.log_softmax(logits_post, dim=-1)

        # KL(post || pre) = sum p_post * (log p_post - log p_pre)
        kl = F.kl_div(log_probs_pre, log_probs_post.exp(), reduction="sum", log_target=False)
        total_kl += kl.item()
        n_valid += 1

    if n_valid == 0:
        return float("inf")

    return total_kl / n_valid


def measure_kl_divergence_single_model(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    pre_logits_cache: dict[int, torch.Tensor],
    texts: list[str],
    device: str = "cuda",
    max_length: int = 128,
) -> float:
    """Compute KL divergence using cached pre-edit logits.

    More memory-efficient than keeping two model copies. Cache pre-edit
    logits with :func:`cache_logits`, then call this after editing.

    Parameters
    ----------
    model : nn.Module
        Model with edit applied.
    tokenizer : PreTrainedTokenizerBase
    pre_logits_cache : dict[int, Tensor]
        Mapping from text index to pre-edit last-token logits.
    texts : list[str]
    device : str
    max_length : int

    Returns
    -------
    float
        Mean KL divergence (nats).
    """
    total_kl = 0.0
    n_valid = 0

    for i, text in enumerate(texts):
        if i not in pre_logits_cache:
            continue

        inputs = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True).to(
            device
        )

        if inputs["input_ids"].shape[1] < 2:
            continue

        with torch.no_grad():
            logits_post = model(**inputs).logits[0, -1, :].float()

        logits_pre = pre_logits_cache[i].float().to(device)
        log_probs_pre = F.log_softmax(logits_pre, dim=-1)
        log_probs_post = F.log_softmax(logits_post, dim=-1)

        kl = F.kl_div(log_probs_pre, log_probs_post.exp(), reduction="sum", log_target=False)
        total_kl += kl.item()
        n_valid += 1

    if n_valid == 0:
        return float("inf")

    return total_kl / n_valid


def cache_logits(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    device: str = "cuda",
    max_length: int = 128,
) -> dict[int, torch.Tensor]:
    """Cache last-token logits for each text (pre-edit snapshot).

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    texts : list[str]
    device : str
    max_length : int

    Returns
    -------
    dict[int, Tensor]
        Mapping from text index to logits tensor (on CPU to save VRAM).
    """
    model.eval()
    cache = {}

    for i, text in enumerate(texts):
        inputs = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True).to(
            device
        )

        if inputs["input_ids"].shape[1] < 2:
            continue

        with torch.no_grad():
            logits = model(**inputs).logits[0, -1, :].float()

        cache[i] = logits.cpu()

    return cache


# ---------------------------------------------------------------------------
# Cross-category regression
# ---------------------------------------------------------------------------


@dataclass
class CrossCategoryResult:
    """Result of cross-category regression test."""

    category: str
    n_cases: int
    p_correct_mean_before: float
    p_correct_mean_after: float
    delta_pct: float  # (after - before) / before * 100
    n_degraded: int  # cases where P(correct) decreased
    degradation_rate: float  # n_degraded / n_cases


def measure_cross_category_regression(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    held_out_cases: dict[str, list],
    device: str = "cuda",
) -> list[CrossCategoryResult]:
    """Test whether an edit degrades performance on other failure categories.

    For each held-out category, measures P(correct) before and after
    the edit on cases the edit was NOT targeting.

    Parameters
    ----------
    model : nn.Module
        Model with edit applied.
    tokenizer : PreTrainedTokenizerBase
    held_out_cases : dict[str, list]
        Mapping from category name to list of FailureCase objects.
        Each case must have .prompt, .correct_token, .incorrect_token.
    device : str

    Returns
    -------
    list[CrossCategoryResult]
        One result per category.

    Notes
    -----
    Caller must measure P(correct) before the edit and pass cases with
    a `p_correct_baseline` attribute, OR call this function both before
    and after the edit. The simpler pattern is to use
    :func:`measure_cross_category_before_after`.
    """
    results = []

    for category, cases in held_out_cases.items():
        if not cases:
            continue

        p_corrects = []
        for case in cases:
            probs = measure_token_probs(
                model, tokenizer, case.prompt, case.correct_token, case.incorrect_token, device
            )
            p_corrects.append(probs["p_correct"])

        mean_p = sum(p_corrects) / len(p_corrects)
        results.append(
            CrossCategoryResult(
                category=category,
                n_cases=len(cases),
                p_correct_mean_before=0.0,  # filled by caller
                p_correct_mean_after=mean_p,
                delta_pct=0.0,  # filled by caller
                n_degraded=0,  # filled by caller
                degradation_rate=0.0,  # filled by caller
            )
        )

    return results


def measure_cross_category_before_after(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    held_out_cases: dict[str, list],
    apply_edit_fn,
    device: str = "cuda",
) -> list[CrossCategoryResult]:
    """Measure cross-category regression with before/after comparison.

    Measures P(correct) for all held-out cases, applies the edit,
    then measures again. Reports per-category degradation.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    held_out_cases : dict[str, list]
        Mapping from category to list of FailureCases (not the edited category).
    apply_edit_fn : callable
        Context manager that applies the edit. Used as:
        ``with apply_edit_fn(): ...``
    device : str

    Returns
    -------
    list[CrossCategoryResult]
    """
    results = []

    for category, cases in held_out_cases.items():
        if not cases:
            continue

        # Before edit
        before_probs = []
        for case in cases:
            probs = measure_token_probs(
                model, tokenizer, case.prompt, case.correct_token, case.incorrect_token, device
            )
            before_probs.append(probs["p_correct"])

        # After edit
        after_probs = []
        with apply_edit_fn():
            for case in cases:
                probs = measure_token_probs(
                    model, tokenizer, case.prompt, case.correct_token, case.incorrect_token, device
                )
                after_probs.append(probs["p_correct"])

        mean_before = sum(before_probs) / len(before_probs)
        mean_after = sum(after_probs) / len(after_probs)
        delta_pct = ((mean_after - mean_before) / max(mean_before, 1e-10)) * 100

        n_degraded = sum(1 for b, a in zip(before_probs, after_probs) if a < b * 0.95)

        results.append(
            CrossCategoryResult(
                category=category,
                n_cases=len(cases),
                p_correct_mean_before=mean_before,
                p_correct_mean_after=mean_after,
                delta_pct=delta_pct,
                n_degraded=n_degraded,
                degradation_rate=n_degraded / len(cases),
            )
        )

    return results


# ---------------------------------------------------------------------------
# Regression budget enforcement
# ---------------------------------------------------------------------------

# Design spec default: 0.5% perplexity increase
DEFAULT_REGRESSION_BUDGET_PCT = 0.5

# Practical "clean fix" threshold from EXP-003 analysis
CLEAN_FIX_BUDGET_PCT = 5.0


@dataclass
class RegressionVerdict:
    """Verdict on whether an edit passes the regression budget."""

    perplexity_before: float
    perplexity_after: float
    perplexity_delta_pct: float
    budget_pct: float
    passed: bool
    kl_divergence: float | None = None
    cross_category: list[CrossCategoryResult] | None = None

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"[{status}] PPL: {self.perplexity_before:.2f} -> "
            f"{self.perplexity_after:.2f} ({self.perplexity_delta_pct:+.2f}%, "
            f"budget: {self.budget_pct}%)"
        )

    def to_dict(self) -> dict:
        d = {
            "perplexity_before": self.perplexity_before,
            "perplexity_after": self.perplexity_after,
            "perplexity_delta_pct": self.perplexity_delta_pct,
            "budget_pct": self.budget_pct,
            "passed": self.passed,
            "kl_divergence": self.kl_divergence,
        }
        if self.cross_category:
            d["cross_category"] = [
                {
                    "category": r.category,
                    "n_cases": r.n_cases,
                    "p_correct_mean_before": r.p_correct_mean_before,
                    "p_correct_mean_after": r.p_correct_mean_after,
                    "delta_pct": r.delta_pct,
                    "n_degraded": r.n_degraded,
                    "degradation_rate": r.degradation_rate,
                }
                for r in self.cross_category
            ]
        return d


def check_regression(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    regression_texts: list[str],
    perplexity_before: float,
    budget_pct: float = DEFAULT_REGRESSION_BUDGET_PCT,
    device: str = "cuda",
) -> RegressionVerdict:
    """Check whether an edit passes the regression budget.

    Parameters
    ----------
    model : nn.Module
        Model with edit applied.
    tokenizer : PreTrainedTokenizerBase
    regression_texts : list[str]
        Held-out texts for perplexity measurement.
    perplexity_before : float
        Pre-edit baseline perplexity.
    budget_pct : float
        Maximum allowed perplexity increase (percentage).
    device : str

    Returns
    -------
    RegressionVerdict
    """
    ppl_after = measure_perplexity(model, tokenizer, regression_texts, device)
    delta_pct = ((ppl_after - perplexity_before) / perplexity_before) * 100

    return RegressionVerdict(
        perplexity_before=perplexity_before,
        perplexity_after=ppl_after,
        perplexity_delta_pct=delta_pct,
        budget_pct=budget_pct,
        passed=abs(delta_pct) < budget_pct,
    )
