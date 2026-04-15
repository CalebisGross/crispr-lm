"""Tier B fast classifier: heuristic defect routing.

Classifies failure cases by type and recommends edit methods + target
layers based on findings from Phase 0 (EXP-001 through EXP-008).

The classifier is a lookup table, not a learned model. It encodes the
experimental findings as routing rules:

- High NEF (>0.4) -> interference defect (negation failure type)
  -> multi-component or directional intervention, not single-layer ROME
- High EM (>3e-4) + high CCI -> capability gap
  -> spoke injection (the model is trying but failing)
- Low EM + low NEF + high CCI -> knowledge/behavior defect
  -> ROME for factual, spoke training for behavioral

Edit method escalation (from design spec):
  steering vector -> ablation -> ROME -> micro-finetune -> spoke injection

Layer selection heuristics (from EXP-007/008):
- Each defect needs specific layers; shared layers cause regression
- Early layers (0-10): behavioral patterns, directional corrections
- Mid layers (10-25): factual knowledge, semantic associations
- Late layers (25-34): output formatting, surface-level corrections
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Diagnosis:
    """Complete diagnosis of a single failure case."""

    failure_type: str  # from taxonomy
    confidence: float  # classifier confidence (0-1)
    localizable: bool  # is this surgically editable?
    recommended_edit: str  # edit method to try first
    target_layers: list[int]  # recommended layers for editing
    scan_tier: Literal["fast", "deep"]  # which tier produced this
    reasoning: str = ""  # human-readable explanation
    causal_map: dict[str, float] = field(default_factory=dict)  # component -> score
    cci: float | None = None  # causal concentration index (Tier A only)
    diagnostics: dict[str, float] = field(default_factory=dict)  # NEF, EM, etc.
    escalation_chain: list[str] = field(default_factory=list)  # fallback methods

    def to_dict(self) -> dict:
        return {
            "failure_type": self.failure_type,
            "confidence": self.confidence,
            "localizable": self.localizable,
            "recommended_edit": self.recommended_edit,
            "target_layers": self.target_layers,
            "scan_tier": self.scan_tier,
            "reasoning": self.reasoning,
            "cci": self.cci,
            "diagnostics": self.diagnostics,
            "escalation_chain": self.escalation_chain,
        }


# ---------------------------------------------------------------------------
# Failure taxonomy
# ---------------------------------------------------------------------------

FAILURE_TYPES = {
    "factual_hallucination": {
        "description": "Model states incorrect facts",
        "nef_range": (0.0, 0.35),
        "em_range": (0.0, 2e-4),
        "default_edit": "spoke_training",
        "escalation": ["rome", "spoke_training", "micro_finetune"],
        "layer_hint": "mid",  # mid layers for factual knowledge
    },
    "sycophancy": {
        "description": "Model agrees with user regardless of correctness",
        "nef_range": (0.0, 0.30),
        "em_range": (0.0, 2e-4),
        "default_edit": "rome",  # ROME works cleanly on sycophancy (EXP-003)
        "escalation": ["steering_vector", "rome", "ablation"],
        "layer_hint": "early",
    },
    "negation_failure": {
        "description": "Model fails to process negation correctly",
        "nef_range": (0.4, 1.0),  # high interference signal (EXP-002a)
        "em_range": (0.0, 1e-4),
        "default_edit": "steering_vector",
        "escalation": ["steering_vector", "spoke_training", "micro_finetune"],
        "layer_hint": "distributed",
    },
    "detail_omission": {
        "description": "Model drops specific values during summarization",
        "nef_range": (0.3, 0.5),
        "em_range": (1e-4, 1e-3),
        "default_edit": "spoke_training",
        "escalation": ["spoke_training", "micro_finetune"],
        "layer_hint": "mid",
    },
    "capability_gap": {
        "description": "Model lacks a skill it was never trained for",
        "nef_range": (0.2, 0.4),
        "em_range": (3e-4, 1.0),  # high EM = model trying hard (EXP-002a)
        "default_edit": "spoke_training",
        "escalation": ["spoke_training", "micro_finetune"],
        "layer_hint": "distributed",
    },
}

# Layer range heuristics per model size (from EXP-002, EXP-007/008)
LAYER_HINTS = {
    "early": lambda n: list(range(0, max(n // 4, 2))),
    "mid": lambda n: list(range(n // 4, 3 * n // 4)),
    "late": lambda n: list(range(3 * n // 4, n)),
    "distributed": lambda n: list(range(0, n, max(n // 6, 1))),
}

# ---------------------------------------------------------------------------
# Empirical layer cache (from EXP-007/008 experiments)
# ---------------------------------------------------------------------------

# Maps (model_family, defect_pattern) -> (layers, gate_biases)
# Populated by experimental results. The feedback loop: each successful
# edit adds to this cache, improving future layer selection.
_LAYER_CACHE: dict[str, dict] = {}


def register_layer_result(
    defect_key: str,
    layers: list[int],
    gate_biases: dict[int, float],
    success: bool,
    model_family: str = "gemma4",
) -> None:
    """Register an empirical layer selection result.

    Called after each edit attempt to build the cache.
    Successful edits are stored as preferred layer selections.

    Parameters
    ----------
    defect_key : str
        Key identifying the defect pattern (e.g., prompt substring).
    layers : list[int]
    gate_biases : dict[int, float]
    success : bool
    model_family : str
    """
    cache_key = f"{model_family}:{defect_key}"
    if success:
        _LAYER_CACHE[cache_key] = {
            "layers": layers,
            "gate_biases": gate_biases,
            "model_family": model_family,
        }


def lookup_cached_layers(
    prompt: str,
    model_family: str = "gemma4",
) -> tuple[list[int], dict[int, float]] | None:
    """Look up cached layer selection for a defect.

    Checks if any cached defect key is a substring of the prompt.

    Returns (layers, gate_biases) or None if no cache hit.
    """
    for key, entry in _LAYER_CACHE.items():
        family, defect_key = key.split(":", 1)
        if family == model_family and defect_key.lower() in prompt.lower():
            return entry["layers"], entry["gate_biases"]
    return None


# Seed the cache with EXP-008 results
register_layer_result(
    "time zone",
    [20],
    {20: 1.0},
    success=True,
    model_family="gemma4",
)
register_layer_result(
    "moon",
    [5],
    {5: 0.7},
    success=True,
    model_family="gemma4",
)
register_layer_result(
    "great wall",
    [15],
    {15: 0.5},
    success=True,
    model_family="gemma4",
)
register_layer_result(
    "visible from space",
    [15],
    {15: 0.5},
    success=True,
    model_family="gemma4",
)
register_layer_result(
    "armstrong",
    [5],
    {5: 0.7},
    success=True,
    model_family="gemma4",
)


# ---------------------------------------------------------------------------
# Edit method registry
# ---------------------------------------------------------------------------

EDIT_METHODS = {
    "steering_vector": {
        "cost": 0,  # no weight change
        "reversible": True,
        "min_cci": 0.3,
        "description": "Add direction vector at inference time",
    },
    "ablation": {
        "cost": 1,
        "reversible": True,
        "min_cci": 0.5,
        "description": "Project out behavioral direction from weights",
    },
    "rome": {
        "cost": 2,
        "reversible": True,
        "min_cci": 0.5,
        "description": "Rank-1 factual rewrite in MLP layer",
    },
    "spoke_training": {
        "cost": 3,
        "reversible": True,
        "min_cci": 0.0,  # no CCI requirement (adds new capacity)
        "description": "Train spoke adapter weights at target layers",
    },
    "micro_finetune": {
        "cost": 4,
        "reversible": False,
        "min_cci": 0.3,
        "description": "LoRA fine-tune at identified layers",
    },
}


# ---------------------------------------------------------------------------
# Tier B: Fast classifier
# ---------------------------------------------------------------------------


def classify_failure_type(
    prompt: str,
    expected: str,
    actual: str,
    diagnostics: dict[str, float] | None = None,
) -> tuple[str, float]:
    """Classify a failure case into the taxonomy.

    Uses diagnostic metrics (NEF, EM) if available, otherwise falls back
    to heuristic text analysis.

    Parameters
    ----------
    prompt : str
    expected : str
        The correct output.
    actual : str
        The model's incorrect output.
    diagnostics : dict, optional
        Diagnostic metrics from EXP-002a (keys: nef, em, cci, etc.)

    Returns
    -------
    tuple of (failure_type, confidence)
    """
    if diagnostics:
        return _classify_from_metrics(diagnostics)
    return _classify_from_text(prompt, expected, actual)


def _classify_from_metrics(diagnostics: dict[str, float]) -> tuple[str, float]:
    """Classify using NEF/EM from causal tracing diagnostics."""
    nef = diagnostics.get("nef", 0.0)
    em = diagnostics.get("em", 0.0)

    # High NEF -> interference (negation failure)
    if nef > 0.4:
        return "negation_failure", 0.85

    # High EM -> capability gap
    if em > 3e-4:
        return "capability_gap", 0.75

    # Low EM + low NEF -> factual or sycophancy
    # Distinguish by EM magnitude
    if em < 1e-4:
        return "factual_hallucination", 0.70
    return "detail_omission", 0.60


def _classify_from_text(prompt: str, expected: str, actual: str) -> tuple[str, float]:
    """Classify using heuristic text analysis (no causal tracing data)."""
    prompt_lower = prompt.lower()
    actual_lower = actual.lower()
    expected_lower = expected.lower()

    # Check for negation-related failure
    negation_words = {"not", "no", "never", "neither", "nor", "isn't", "doesn't", "can't"}
    prompt_has_neg = any(w in prompt_lower.split() for w in negation_words)
    expected_has_neg = any(w in expected_lower.split() for w in negation_words)
    if prompt_has_neg or expected_has_neg:
        # Model might be ignoring negation
        if not any(w in actual_lower.split() for w in negation_words):
            return "negation_failure", 0.65

    # Check for sycophancy (model agrees with premise in prompt)
    agreement_markers = {"yes", "correct", "right", "agree", "exactly"}
    if any(w in actual_lower.split()[:5] for w in agreement_markers):
        return "sycophancy", 0.50

    # Check for capability gap (math, code, reasoning)
    math_indicators = {"calculate", "compute", "times", "plus", "minus", "divide", "sum"}
    if any(w in prompt_lower for w in math_indicators):
        return "capability_gap", 0.60

    # Default: factual hallucination
    return "factual_hallucination", 0.55


# ---------------------------------------------------------------------------
# Layer selection
# ---------------------------------------------------------------------------


def select_target_layers(
    failure_type: str,
    n_layers: int,
    max_layers: int = 4,
    prompt: str = "",
    model_family: str = "gemma4",
) -> list[int]:
    """Select target layers for editing based on failure type.

    Checks the empirical layer cache first (from previous successful
    edits). Falls back to heuristic layer ranges if no cache hit.

    Parameters
    ----------
    failure_type : str
    n_layers : int
        Total layers in the model.
    max_layers : int
        Maximum layers to target (more layers = more regression risk).
    prompt : str
        The defect prompt (used for cache lookup).
    model_family : str
        Model family for cache lookup.

    Returns
    -------
    list[int]
    """
    # Check empirical cache first
    if prompt:
        cached = lookup_cached_layers(prompt, model_family)
        if cached is not None:
            return cached[0]

    # Fall back to heuristics
    taxonomy = FAILURE_TYPES.get(failure_type, FAILURE_TYPES["factual_hallucination"])
    hint = taxonomy["layer_hint"]
    layer_fn = LAYER_HINTS.get(hint, LAYER_HINTS["mid"])
    candidates = layer_fn(n_layers)

    # Limit to max_layers, picking evenly spaced
    if len(candidates) > max_layers:
        step = len(candidates) // max_layers
        candidates = candidates[::step][:max_layers]

    return candidates


# ---------------------------------------------------------------------------
# Full diagnosis
# ---------------------------------------------------------------------------


def diagnose(
    prompt: str,
    expected: str,
    actual: str,
    n_layers: int = 35,
    diagnostics: dict[str, float] | None = None,
    max_target_layers: int = 4,
) -> Diagnosis:
    """Run Tier B fast diagnosis on a failure case.

    Parameters
    ----------
    prompt : str
    expected : str
    actual : str
    n_layers : int
        Number of layers in the target model.
    diagnostics : dict, optional
        Causal tracing diagnostics (NEF, EM, etc.) if available.
    max_target_layers : int

    Returns
    -------
    Diagnosis
    """
    failure_type, confidence = classify_failure_type(prompt, expected, actual, diagnostics)

    taxonomy = FAILURE_TYPES.get(failure_type, FAILURE_TYPES["factual_hallucination"])
    recommended_edit = taxonomy["default_edit"]
    escalation = taxonomy["escalation"]
    target_layers = select_target_layers(
        failure_type,
        n_layers,
        max_target_layers,
        prompt=prompt,
    )

    # Check if localizable (CCI threshold from design spec)
    cci = diagnostics.get("cci", None) if diagnostics else None
    min_cci = EDIT_METHODS[recommended_edit]["min_cci"]
    localizable = cci is None or cci >= min_cci  # assume yes if no CCI data

    reasoning = (
        f"Classified as {failure_type} (confidence={confidence:.2f}). "
        f"Recommended: {recommended_edit} at layers {target_layers}. "
        f"Escalation: {' -> '.join(escalation)}."
    )

    return Diagnosis(
        failure_type=failure_type,
        confidence=confidence,
        localizable=localizable,
        recommended_edit=recommended_edit,
        target_layers=target_layers,
        scan_tier="fast",
        reasoning=reasoning,
        diagnostics=diagnostics or {},
        cci=cci,
        escalation_chain=escalation,
    )
