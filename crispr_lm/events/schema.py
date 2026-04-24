"""Typed events emitted by the CRISPR-LM pipeline.

Events are immutable records. Every event has a stable ``event_type`` string
tag, a monotonic ``seq`` per run (assigned by the bus), a ``run_id`` grouping
the events of one pipeline execution, and a UTC ISO-8601 ``timestamp``. The
``event_type`` is what per-type renderers dispatch on in the GUI, and what
subscribers filter by.

Adding a new event type requires:
  1. A new frozen dataclass inheriting :class:`Event`.
  2. Registering it in :data:`_EVENT_REGISTRY` so :func:`event_from_dict` can
     round-trip JSONL back into typed objects for replay.
  3. (Optional) A renderer template at ``splice/templates/events/_<type>.html``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from typing import Any, ClassVar


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True, slots=True)
class Event:
    """Base for every event. Subclasses set ``event_type`` as a class var.

    ``seq`` is assigned by the bus on emit (so callers pass ``seq=0``).
    """

    event_type: ClassVar[str] = "event"

    run_id: str
    timestamp: str = field(default_factory=_now_iso)
    seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"event_type": self.event_type}
        for f in fields(self):
            out[f.name] = getattr(self, f.name)
        return out


# ── Lifecycle ────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RunStarted(Event):
    event_type: ClassVar[str] = "run_started"

    mode: str = "manual"  # manual | policy | observe
    trigger: str = "human"  # human | monitor | self_learning
    defect: dict[str, Any] = field(default_factory=dict)  # {prompt, expected, wrong}


@dataclass(frozen=True, slots=True)
class RunCompleted(Event):
    event_type: ClassVar[str] = "run_completed"

    elapsed_s: float = 0.0
    defect_fixed: bool = False
    regression_ok: int = 0
    regression_total: int = 0


@dataclass(frozen=True, slots=True)
class RunAborted(Event):
    event_type: ClassVar[str] = "run_aborted"

    reason: str = ""
    at_step: str = ""


@dataclass(frozen=True, slots=True)
class StepStarted(Event):
    event_type: ClassVar[str] = "step_started"

    step: str = ""  # diagnose | localize | train | push | verify


@dataclass(frozen=True, slots=True)
class StepFinished(Event):
    event_type: ClassVar[str] = "step_finished"

    step: str = ""
    elapsed_s: float = 0.0


@dataclass(frozen=True, slots=True)
class StepFailed(Event):
    event_type: ClassVar[str] = "step_failed"

    step: str = ""
    error: str = ""
    traceback: str = ""


# ── Signals inside steps ─────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class DiagnosisEmitted(Event):
    event_type: ClassVar[str] = "diagnosis_emitted"

    failure_type: str = ""
    confidence: float = 0.0
    recommended_edit: str = ""
    target_layers: list[int] = field(default_factory=list)
    escalation_chain: list[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass(frozen=True, slots=True)
class LensLayerScanned(Event):
    """One layer of the logit-lens trajectory. Streams during localization."""

    event_type: ClassVar[str] = "lens_layer_scanned"

    layer: int = 0
    p_correct: float = 0.0
    p_incorrect: float = 0.0
    top_token: str = ""


@dataclass(frozen=True, slots=True)
class LayersSelected(Event):
    event_type: ClassVar[str] = "layers_selected"

    layers: list[int] = field(default_factory=list)
    source: str = ""  # lens | heuristic | cache | user
    peak_layer: int = -1


@dataclass(frozen=True, slots=True)
class TrainStep(Event):
    """One optimizer step. Streams during training."""

    event_type: ClassVar[str] = "train_step"

    step_index: int = 0
    loss: float = 0.0
    lr: float = 0.0


@dataclass(frozen=True, slots=True)
class SpokePushed(Event):
    event_type: ClassVar[str] = "spoke_pushed"

    layers: list[int] = field(default_factory=list)
    gate_biases: dict[str, float] = field(default_factory=dict)
    prev_gate_biases: dict[str, float] = field(default_factory=dict)
    quantized_bytes: int = 0
    latency_s: float = 0.0


@dataclass(frozen=True, slots=True)
class VerifyResult(Event):
    event_type: ClassVar[str] = "verify_result"

    defect_fixed: bool = False
    answer_before: str = ""
    answer_after: str = ""
    regression_ok: int = 0
    regression_total: int = 0
    regression_details: list[dict[str, Any]] = field(default_factory=list)
    # EXP-042c matched-sysprompt audit. ``defect_fixed_clean`` is the
    # library-statistics gate: ``cells['on_empty']=fixed AND
    # cells['off_empty']≠fixed``. ``cells`` keys are
    # ``{on,off}_{thinking,empty,benign}``.
    defect_fixed_clean: bool = False
    cells: dict[str, Any] = field(default_factory=dict)


# ── Policy / HITL ────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class GateEvaluated(Event):
    """Policy decision at one of three gates (g1_diagnose, g2_lens, g3_push)."""

    event_type: ClassVar[str] = "gate_evaluated"

    gate: str = ""  # g1_diagnose | g2_lens | g3_push
    action: str = ""  # auto_proceed | halt_for_human | abort
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    policy_version: str = ""


@dataclass(frozen=True, slots=True)
class ApprovalRequested(Event):
    """Emitted when a gate halts for human. GUI renders an approval modal."""

    event_type: ClassVar[str] = "approval_requested"

    gate: str = ""
    preview: dict[str, Any] = field(default_factory=dict)
    policy_version: str = ""


@dataclass(frozen=True, slots=True)
class HumanDecision(Event):
    event_type: ClassVar[str] = "human_decision"

    gate: str = ""
    decision: str = ""  # approve | modify | reject
    reason: str = ""
    overrides: dict[str, Any] = field(default_factory=dict)


# ── Autonomy ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class MonitorTriggered(Event):
    """The daemon monitor detected a watchlist defect (good→bad transition)."""

    event_type: ClassVar[str] = "monitor_triggered"

    watchlist_id: str = ""
    prompt: str = ""
    expected: str = ""
    observed: str = ""
    consecutive_failures: int = 0


@dataclass(frozen=True, slots=True)
class InconsistencyDetected(Event):
    """Self-consistency probe found the daemon disagreeing with itself.

    The prober re-asked a semantically-equivalent paraphrase of a recent
    prompt; the two answers cleared the EXP-038 dissimilarity threshold,
    so the daemon is inconsistent on this topic. Not necessarily wrong —
    this is a *candidate* defect the user should triage.
    """

    event_type: ClassVar[str] = "inconsistency_detected"

    prompt_a: str = ""
    answer_a: str = ""
    prompt_b: str = ""  # paraphrase of prompt_a
    answer_b: str = ""
    similarity: float = 0.0
    defect_id: int = -1  # paraphrase-bank cluster id, -1 if out-of-bank
    topic: str = ""


@dataclass(frozen=True, slots=True)
class AblationDisagreement(Event):
    """Gate-bias ablation disagreed with the spoked completion.

    A paired request was issued against the mnemonic daemon: one with the
    current spoke stack active (``ablate=false``) and one with the
    gate_biases zeroed (``ablate=true``). The two answers were compared
    via the EXP-038c substring-override stack; a disagreement on a prompt
    not obviously covered by the spoke library is a candidate *regression*
    (the spokes changed behavior we didn't intend to change).

    Neutral naming ("disagreement", not "regression") intentional: EXP-039
    is where we calibrate the false-positive rate. Until that verdict
    lands, the event surfaces candidate cases without presupposing them.

    Fields mirror :class:`InconsistencyDetected` so the GUI can render a
    near-identical side-by-side card.
    """

    event_type: ClassVar[str] = "ablation_disagreement"

    prompt: str = ""
    answer_normal: str = ""
    answer_ablated: str = ""
    ablated_layers: list[int] = field(default_factory=list)
    n_variants_checked: int = 0  # M: paraphrases (including original)
    n_variants_disagreed: int = 0  # K of M
    variant_summaries: list[dict[str, Any]] = field(default_factory=list)
    defect_id: int = -1  # paraphrase-bank cluster id for the original, -1 if OOB
    topic: str = ""


@dataclass(frozen=True, slots=True)
class ProbeEvaluated(Event):
    """One self-play probe in the learning loop."""

    event_type: ClassVar[str] = "probe_evaluated"

    round_number: int = 0
    probe_id: str = ""
    fix_success: bool = False
    ppl_delta_pct: float = 0.0


@dataclass(frozen=True, slots=True)
class RewardComputed(Event):
    event_type: ClassVar[str] = "reward_computed"

    round_number: int = 0
    reward: float = 0.0
    fix_rate: float = 0.0
    regression_delta_pct: float = 0.0


@dataclass(frozen=True, slots=True)
class LibraryUpdated(Event):
    event_type: ClassVar[str] = "library_updated"

    library_version: str = ""
    source: str = ""  # human | autonomous | reviewed | self_learned
    entry_count: int = 0


# ── Registry + deserialization ───────────────────────────────────────────────

_EVENT_CLASSES: tuple[type[Event], ...] = (
    RunStarted,
    RunCompleted,
    RunAborted,
    StepStarted,
    StepFinished,
    StepFailed,
    DiagnosisEmitted,
    LensLayerScanned,
    LayersSelected,
    TrainStep,
    SpokePushed,
    VerifyResult,
    GateEvaluated,
    ApprovalRequested,
    HumanDecision,
    MonitorTriggered,
    InconsistencyDetected,
    AblationDisagreement,
    ProbeEvaluated,
    RewardComputed,
    LibraryUpdated,
)

_EVENT_REGISTRY: dict[str, type[Event]] = {cls.event_type: cls for cls in _EVENT_CLASSES}


def event_from_dict(data: dict[str, Any]) -> Event:
    """Round-trip a serialized event back into its typed dataclass.

    Used for JSONL replay (GUI cold-start hydration) and tests.
    """
    event_type = data.get("event_type")
    if event_type is None:
        raise ValueError("event dict missing 'event_type' tag")
    cls = _EVENT_REGISTRY.get(event_type)
    if cls is None:
        raise ValueError(f"unknown event_type: {event_type!r}")
    kwargs = {k: v for k, v in data.items() if k != "event_type"}
    return cls(**kwargs)
