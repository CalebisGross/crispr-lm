"""Multi-edit composition testing.

From the design spec: "When applying multiple edits, test for interactions.
Edit A alone works, Edit B alone works, but A+B together might conflict."

Two edits can interact via:
1. Same-layer conflict: both target the same MLP, rank-1 updates interfere
2. Cross-layer interference: edit A changes layer 5 output, which changes
   layer 12 input where edit B operates
3. Distribution shift: edit A shifts the model distribution enough that
   edit B's covariance assumptions become invalid

This module tests for all three by comparing individual vs composed outcomes.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from crispr_lm.edits.rome import apply_edit
from crispr_lm.verification.evaluate import measure_perplexity, measure_token_probs

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class SingleEditOutcome:
    """Outcome of applying one edit in isolation."""

    edit_id: str
    case_id: str
    target_layer: str
    fix_success: bool
    p_correct_after: float
    perplexity_after: float
    perplexity_delta_pct: float


@dataclass
class CompositionResult:
    """Result of testing two or more edits composed together."""

    edit_ids: list[str]
    n_edits: int

    # Individual outcomes (each edit alone)
    individual: list[SingleEditOutcome]

    # Composed outcome (all edits applied simultaneously)
    composed_perplexity: float
    composed_perplexity_delta_pct: float
    composed_fix_rates: dict[str, bool]  # case_id -> fix_success

    # Interaction metrics
    ppl_interaction: float  # composed - sum(individual deltas) - baseline
    has_same_layer_conflict: bool
    conflicting_layers: list[str]

    # Verdict
    composition_safe: bool  # composed PPL within budget

    def to_dict(self) -> dict[str, Any]:
        return {
            "edit_ids": self.edit_ids,
            "n_edits": self.n_edits,
            "individual": [
                {
                    "edit_id": o.edit_id,
                    "case_id": o.case_id,
                    "target_layer": o.target_layer,
                    "fix_success": o.fix_success,
                    "p_correct_after": o.p_correct_after,
                    "perplexity_after": o.perplexity_after,
                    "perplexity_delta_pct": o.perplexity_delta_pct,
                }
                for o in self.individual
            ],
            "composed_perplexity": self.composed_perplexity,
            "composed_perplexity_delta_pct": self.composed_perplexity_delta_pct,
            "composed_fix_rates": self.composed_fix_rates,
            "ppl_interaction": self.ppl_interaction,
            "has_same_layer_conflict": self.has_same_layer_conflict,
            "conflicting_layers": self.conflicting_layers,
            "composition_safe": self.composition_safe,
        }


# ---------------------------------------------------------------------------
# Same-layer conflict detection
# ---------------------------------------------------------------------------


def detect_layer_conflicts(
    edits: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Check if any edits target the same MLP layer.

    Parameters
    ----------
    edits : list[dict]
        Each dict must have 'target_layer' key (MLP module path).

    Returns
    -------
    tuple of (bool, list[str])
        (has_conflict, list of conflicting layer names)
    """
    layers = [e["target_layer"] for e in edits]
    seen = {}
    conflicts = []

    for layer in layers:
        if layer in seen:
            if layer not in conflicts:
                conflicts.append(layer)
        seen[layer] = True

    return len(conflicts) > 0, conflicts


# ---------------------------------------------------------------------------
# Composition testing
# ---------------------------------------------------------------------------


@contextmanager
def apply_multiple_edits(
    model: nn.Module,
    edits: list[dict[str, Any]],
) -> Generator[None, None, None]:
    """Apply multiple rank-1 edits simultaneously.

    Each edit dict must have:
        - 'mlp_module_name': str (e.g., "model.layers.5.mlp")
        - 'delta_W': Tensor

    If multiple edits target the same layer, their delta_W values are summed.

    Parameters
    ----------
    model : nn.Module
    edits : list[dict]
        Each must have 'mlp_module_name' and 'delta_W'.
    """
    from crispr_lm.tracing.hooks import get_module_by_name

    # Group edits by target layer
    layer_deltas: dict[str, torch.Tensor] = {}
    for edit in edits:
        layer = edit["mlp_module_name"]
        delta = edit["delta_W"]
        if layer in layer_deltas:
            layer_deltas[layer] = layer_deltas[layer] + delta
        else:
            layer_deltas[layer] = delta.clone()

    # Save originals and apply
    originals = {}
    try:
        for layer, total_delta in layer_deltas.items():
            down_proj = get_module_by_name(model, f"{layer}.down_proj")
            originals[layer] = down_proj.weight.data.clone()
            down_proj.weight.data += total_delta.to(down_proj.weight.dtype).to(
                down_proj.weight.device
            )
        yield
    finally:
        for layer, original in originals.items():
            down_proj = get_module_by_name(model, f"{layer}.down_proj")
            down_proj.weight.data.copy_(original)


def test_composition(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    edits: list[dict[str, Any]],
    cases: list,
    regression_texts: list[str],
    perplexity_baseline: float,
    budget_pct: float = 0.5,
    device: str = "cuda",
) -> CompositionResult:
    """Test whether multiple edits compose safely.

    Applies each edit individually, then all together, comparing outcomes.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    edits : list[dict]
        Each must have: 'edit_id', 'case_id', 'mlp_module_name', 'delta_W',
        and a matching entry in `cases`.
    cases : list
        FailureCase objects corresponding to each edit (same order).
    regression_texts : list[str]
        Held-out texts for perplexity.
    perplexity_baseline : float
    budget_pct : float
    device : str

    Returns
    -------
    CompositionResult
    """
    # Check for same-layer conflicts
    has_conflict, conflict_layers = detect_layer_conflicts(edits)

    # Test each edit individually
    individual_outcomes = []
    for edit, case in zip(edits, cases):
        with apply_edit(model, edit["mlp_module_name"], edit["delta_W"]):
            probs = measure_token_probs(
                model, tokenizer, case.prompt, case.correct_token, case.incorrect_token, device
            )
            ppl = measure_perplexity(model, tokenizer, regression_texts, device)

        ppl_delta = ((ppl - perplexity_baseline) / perplexity_baseline) * 100
        individual_outcomes.append(
            SingleEditOutcome(
                edit_id=edit["edit_id"],
                case_id=edit["case_id"],
                target_layer=edit["mlp_module_name"],
                fix_success=probs["p_correct"] > probs["p_incorrect"],
                p_correct_after=probs["p_correct"],
                perplexity_after=ppl,
                perplexity_delta_pct=ppl_delta,
            )
        )

    # Test all edits composed
    with apply_multiple_edits(model, edits):
        composed_fix_rates = {}
        for edit, case in zip(edits, cases):
            probs = measure_token_probs(
                model, tokenizer, case.prompt, case.correct_token, case.incorrect_token, device
            )
            composed_fix_rates[case.id] = probs["p_correct"] > probs["p_incorrect"]

        composed_ppl = measure_perplexity(model, tokenizer, regression_texts, device)

    composed_delta = ((composed_ppl - perplexity_baseline) / perplexity_baseline) * 100

    # Interaction: is composed PPL worse than sum of individual deltas?
    # If edits are independent, composed_delta ~ sum(individual_deltas)
    # If they interact negatively, composed_delta > sum(individual_deltas)
    sum_individual_deltas = sum(o.perplexity_delta_pct for o in individual_outcomes)
    ppl_interaction = composed_delta - sum_individual_deltas

    return CompositionResult(
        edit_ids=[e["edit_id"] for e in edits],
        n_edits=len(edits),
        individual=individual_outcomes,
        composed_perplexity=composed_ppl,
        composed_perplexity_delta_pct=composed_delta,
        composed_fix_rates=composed_fix_rates,
        ppl_interaction=ppl_interaction,
        has_same_layer_conflict=has_conflict,
        conflicting_layers=conflict_layers,
        composition_safe=abs(composed_delta) < budget_pct,
    )
