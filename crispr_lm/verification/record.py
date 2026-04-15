"""EditRecord: traceable, serializable record of every model edit.

Every edit in CRISPR-LM is recorded with full provenance — what was changed,
why, whether it worked, and what it cost. EditRecords are the primary artifact
of the verification framework (Phase 3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class EditMetrics:
    """Measured outcomes of an edit."""

    # Target fix
    p_correct_before: float
    p_correct_after: float
    p_incorrect_before: float
    p_incorrect_after: float
    fix_success: bool  # P(correct) > P(incorrect) after edit

    # Regression
    perplexity_before: float
    perplexity_after: float
    perplexity_delta_pct: float  # (after - before) / before * 100
    kl_divergence: float | None = None  # KL(post-edit || pre-edit) on neutral data

    # Generalization
    paraphrase_fix_rate: float | None = None  # fraction of paraphrases fixed
    paraphrase_results: list[dict] = field(default_factory=list)

    # Cross-category regression
    cross_category_deltas: dict[str, float] = field(default_factory=dict)

    @property
    def clean_fix(self) -> bool:
        """Fix succeeded with acceptable regression (< 5% PPL delta)."""
        return self.fix_success and abs(self.perplexity_delta_pct) < 5.0

    @property
    def within_budget(self) -> bool:
        """Regression is within the 0.5% budget from design spec."""
        return abs(self.perplexity_delta_pct) < 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_correct_before": self.p_correct_before,
            "p_correct_after": self.p_correct_after,
            "p_incorrect_before": self.p_incorrect_before,
            "p_incorrect_after": self.p_incorrect_after,
            "fix_success": self.fix_success,
            "perplexity_before": self.perplexity_before,
            "perplexity_after": self.perplexity_after,
            "perplexity_delta_pct": self.perplexity_delta_pct,
            "kl_divergence": self.kl_divergence,
            "paraphrase_fix_rate": self.paraphrase_fix_rate,
            "paraphrase_results": self.paraphrase_results,
            "cross_category_deltas": self.cross_category_deltas,
            "clean_fix": self.clean_fix,
            "within_budget": self.within_budget,
        }


@dataclass
class SafetyCheck:
    """Pre-edit safety assessment from C_inv amplification (EXP-005)."""

    c_inv_amplification: float
    k_c_alignment: float
    norm_ratio: float  # ||delta_W||_F / ||W||_F
    safety_threshold: float  # model-specific threshold
    safe: bool  # c_inv_amplification < safety_threshold
    risk_level: str  # "low", "moderate", "high", "catastrophic"

    def to_dict(self) -> dict[str, Any]:
        return {
            "c_inv_amplification": self.c_inv_amplification,
            "k_c_alignment": self.k_c_alignment,
            "norm_ratio": self.norm_ratio,
            "safety_threshold": self.safety_threshold,
            "safe": self.safe,
            "risk_level": self.risk_level,
        }


@dataclass
class EditRecord:
    """Complete, traceable record of a single model edit.

    From the design spec: "Every edit is traceable, reproducible, and
    reversible where possible."
    """

    # Identity
    id: str  # e.g. "edit_001_factual_003"
    case_id: str  # failure case ID
    model: str  # e.g. "Qwen/Qwen2.5-1.5B"
    failure_type: str  # category from taxonomy

    # Edit specification
    edit_type: str  # "rome", "steering", "ablation", "micro_finetune", "spoke"
    target_layer: str  # module path, e.g. "model.layers.5.mlp"
    edit_params: dict[str, Any] = field(default_factory=dict)  # full config

    # Safety (pre-edit)
    safety: SafetyCheck | None = None

    # Outcomes (post-edit)
    metrics: EditMetrics | None = None

    # Metadata
    timestamp: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    seed: int = 42
    reversible: bool = True
    notes: str = ""

    @property
    def verdict(self) -> str:
        """Summarize the edit outcome."""
        if self.metrics is None:
            return "pending"
        if not self.metrics.fix_success:
            return "failed"
        if self.metrics.within_budget:
            return "clean"
        if self.metrics.clean_fix:
            return "acceptable"
        return "regressive"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "case_id": self.case_id,
            "model": self.model,
            "failure_type": self.failure_type,
            "edit_type": self.edit_type,
            "target_layer": self.target_layer,
            "edit_params": self.edit_params,
            "safety": self.safety.to_dict() if self.safety else None,
            "metrics": self.metrics.to_dict() if self.metrics else None,
            "timestamp": self.timestamp,
            "seed": self.seed,
            "reversible": self.reversible,
            "verdict": self.verdict,
            "notes": self.notes,
        }


def save_records(records: list[EditRecord], path: str | Path) -> None:
    """Save edit records to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [r.to_dict() for r in records]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_records(path: str | Path) -> list[dict]:
    """Load edit records from a JSON file (as dicts)."""
    with open(path) as f:
        return json.load(f)
