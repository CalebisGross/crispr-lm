"""Policy engine: three-gate human-in-the-loop decision layer.

Gates sit between pipeline steps and decide whether to auto-proceed, halt
for human approval, or abort outright. Thresholds are a committed scientific
artifact (``thresholds/v1.yaml``) — bumping a threshold requires a new file
and a pre-registration in ``experiments/registry.md``.

Three gates:

- ``g1_diagnose`` — after diagnose, before logit-lens. Is this defect in
  distribution for the library?
- ``g2_lens`` — after logit-lens, before training. Did the lens converge on a
  plausible edit location?
- ``g3_push`` — after training, before the live model is modified. Is the
  weight change safe? Does a known-safe path apply?

Each gate reads a :class:`GateContext`, consults versioned thresholds, and
returns a :class:`Decision`. Every decision emits a
:class:`~crispr_lm.events.GateEvaluated` event so the timeline records what
the system decided and why.
"""

from crispr_lm.policy.engine import (
    Decision,
    GateContext,
    PolicyEngine,
    load_policy,
)
from crispr_lm.policy.router import (
    MiniLMRouter,
    RouterResult,
    classify_or_none,
)

__all__ = [
    "Decision",
    "GateContext",
    "MiniLMRouter",
    "PolicyEngine",
    "RouterResult",
    "classify_or_none",
    "load_policy",
]
