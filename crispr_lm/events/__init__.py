"""Event-sourced substrate for the autonomous pipeline.

Every significant decision the pipeline takes emits a typed event to the bus.
The bus appends to JSONL on disk and fans out to in-process subscribers (SSE,
policy engine, learner). This module is the GUI-agnostic source of truth for
what the system did and why.
"""

from crispr_lm.events.bus import EventBus, get_default_bus, new_run_id
from crispr_lm.events.context import PipelineAborted, StepContext
from crispr_lm.events.schema import (
    AblationDisagreement,
    ApprovalRequested,
    DiagnosisEmitted,
    Event,
    GateEvaluated,
    HumanDecision,
    InconsistencyDetected,
    LayersSelected,
    LensLayerScanned,
    LibraryUpdated,
    MonitorTriggered,
    ProbeEvaluated,
    RewardComputed,
    RunAborted,
    RunCompleted,
    RunStarted,
    SpokePushed,
    StepFailed,
    StepFinished,
    StepStarted,
    TrainStep,
    VerifyResult,
    event_from_dict,
)

__all__ = [
    "AblationDisagreement",
    "ApprovalRequested",
    "DiagnosisEmitted",
    "Event",
    "EventBus",
    "GateEvaluated",
    "HumanDecision",
    "InconsistencyDetected",
    "LayersSelected",
    "LensLayerScanned",
    "LibraryUpdated",
    "MonitorTriggered",
    "PipelineAborted",
    "ProbeEvaluated",
    "RewardComputed",
    "RunAborted",
    "RunCompleted",
    "RunStarted",
    "SpokePushed",
    "StepContext",
    "StepFailed",
    "StepFinished",
    "StepStarted",
    "TrainStep",
    "VerifyResult",
    "event_from_dict",
    "get_default_bus",
    "new_run_id",
]
