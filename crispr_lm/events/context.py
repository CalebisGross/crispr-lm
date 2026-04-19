"""StepContext: per-run orchestration state threaded through the pipeline.

A ``StepContext`` binds a single pipeline execution to an event bus, a policy
(optional), and an abort signal. Callers either construct one explicitly (GUI,
autonomous runs, tests) or skip it (CLI ``fix()`` still works — events are
simply not emitted). The context manager :meth:`StepContext.step` wraps a
logical step and emits :class:`~crispr_lm.events.schema.StepStarted`,
:class:`~crispr_lm.events.schema.StepFinished`, and on failure
:class:`~crispr_lm.events.schema.StepFailed`.

Design note: the context does NOT wrap around the existing step functions in
``crispr_lm/pipeline.py``. Those functions stay pure. The orchestrator (``fix``
/ ``fix_autonomous``) uses ``ctx.step("diagnose")`` to instrument its calls.
Finer-grained events (``TrainStep`` per optimizer iteration, ``LensLayerScanned``
per decoder layer) are plumbed separately via callbacks in a later slice.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback as _tb
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from crispr_lm.events.bus import EventBus, get_default_bus, new_run_id
from crispr_lm.events.schema import (
    ApprovalRequested,
    Event,
    GateEvaluated,
    RunAborted,
    StepFailed,
    StepFinished,
    StepStarted,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

_log = logging.getLogger(__name__)


class PipelineAborted(Exception):  # noqa: N818 — a signal, not an error (cf. StopIteration)
    """Raised by ``StepContext.check_abort()`` when a run is asked to stop.

    Callers should let this propagate — the orchestrator catches it, emits
    :class:`RunAborted`, and returns the partial result.
    """


@dataclass
class StepContext:
    """Per-run orchestration state.

    Attributes
    ----------
    run_id
        Short unique identifier correlating all events of one run.
    bus
        Event bus to emit to. Defaults to the process-wide bus.
    mode
        Human-in-the-loop mode: ``"manual"``, ``"policy"``, or ``"observe"``.
        Passed into every :class:`GateContext` — the engine reads this to
        decide halt-on-every-gate vs threshold-based vs report-only.
    abort_event
        Threading event flipped by ``abort()`` or a GUI Stop button. Steps
        check it periodically via :meth:`check_abort`.
    policy
        Optional :class:`~crispr_lm.policy.PolicyEngine`. When present,
        callers invoke :meth:`evaluate_gate` at each gate boundary; when
        absent, gates are skipped (the pipeline runs unconditionally,
        matching manual CLI behavior).
    on_halt
        Optional blocking callback invoked when policy halts a gate.
        Signature ``(gate: str, approval_seq: int, preview: dict) -> str``
        returning ``"approve"`` (proceed) or ``"reject"`` (abort). When
        unset, halt ≡ abort (the CLI / observe-only behavior). The GUI
        installs a callback that waits on a ``threading.Event`` the
        ``/approve/{seq}`` and ``/reject/{seq}`` routes resolve.
    """

    run_id: str = field(default_factory=new_run_id)
    bus: EventBus = field(default_factory=get_default_bus)
    mode: str = "manual"
    abort_event: threading.Event = field(default_factory=threading.Event)
    policy: Any | None = None
    on_halt: Any | None = None  # Callable[[str, int, dict], str] — see above

    def emit(self, event: Event) -> int:
        """Shortcut for ``ctx.bus.emit(event)``."""
        return self.bus.emit(event)

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        """Context manager wrapping one pipeline step.

        Emits :class:`StepStarted` on enter and :class:`StepFinished` on clean
        exit, or :class:`StepFailed` on exception. Any exception propagates
        after the failure event is emitted; callers decide whether to abort
        the whole run.
        """
        self.check_abort(at_step=name)
        self.emit(StepStarted(run_id=self.run_id, step=name))
        t0 = time.time()
        try:
            yield
        except PipelineAborted:
            # RunAborted is emitted by the orchestrator; don't double-emit here.
            raise
        except Exception as exc:  # noqa: BLE001 — we re-raise after emitting
            self.emit(
                StepFailed(
                    run_id=self.run_id,
                    step=name,
                    error=f"{type(exc).__name__}: {exc}",
                    traceback=_tb.format_exc(limit=20),
                )
            )
            raise
        else:
            self.emit(
                StepFinished(
                    run_id=self.run_id,
                    step=name,
                    elapsed_s=time.time() - t0,
                )
            )

    def check_abort(self, at_step: str = "") -> None:
        """Raise :class:`PipelineAborted` if the abort flag is set."""
        if self.abort_event.is_set():
            raise PipelineAborted(at_step or "unknown step")

    def evaluate_gate(self, gate_ctx: object, preview: dict | None = None) -> str:
        """Run one policy gate and emit the canonical event pair.

        Always emits :class:`GateEvaluated`. On ``halt_for_human``, also emits
        :class:`ApprovalRequested` carrying ``preview`` so the GUI has enough
        info to render an approval modal. On ``abort`` or ``halt_for_human``
        (when no human is on the other end), flips the abort signal so the
        next step boundary unwinds via :class:`PipelineAborted`.

        Returns the decision's action string. Callers that want to ask a
        human (GUI) can block on an ``asyncio.Future`` registered in
        ``splice.app.PENDING_APPROVALS`` instead — that path is added when
        the approval modal lands; for now, halt ≡ abort at the orchestrator
        level.

        ``gate_ctx`` is a :class:`crispr_lm.policy.GateContext`; kept as
        ``object`` to avoid a circular import with the policy package.
        """
        if self.policy is None:
            return "auto_proceed"

        decision = self.policy.decide(gate_ctx)  # type: ignore[arg-type]
        # Derive the gate name for the event payload.
        gate_name = getattr(gate_ctx, "gate", "")
        self.emit(
            GateEvaluated(
                run_id=self.run_id,
                gate=gate_name,
                action=decision.action,
                reason=decision.reason,
                evidence=dict(decision.evidence),
                policy_version=decision.policy_version,
            )
        )
        if decision.action == "halt_for_human":
            approval_seq = self.emit(
                ApprovalRequested(
                    run_id=self.run_id,
                    gate=gate_name,
                    preview=dict(preview or {}),
                    policy_version=decision.policy_version,
                )
            )
            if self.on_halt is not None:
                # A human-on-the-other-end is listening. The callback blocks
                # until the user approves or rejects (or it times out with a
                # default-reject). Exceptions propagate — a broken approval
                # path should fail the run loudly.
                outcome = self.on_halt(gate_name, approval_seq, dict(preview or {}))
                if outcome == "approve":
                    # Fall through: decision is effectively auto_proceed now.
                    return "approve"
                # Any non-approve outcome (reject, timeout) aborts the run.
                self.abort(
                    reason=(
                        f"human rejected at {gate_name}: "
                        f"{decision.reason}"
                        if outcome == "reject"
                        else f"approval {outcome!r} at {gate_name}: "
                        f"{decision.reason}"
                    ),
                    at_step=gate_name,
                )
            else:
                # Without a registered approval callback, halt ≡ abort.
                self.abort(
                    reason=f"policy halt at {gate_name}: {decision.reason}",
                    at_step=gate_name,
                )
        elif decision.action == "abort":
            self.abort(
                reason=f"policy abort at {gate_name}: {decision.reason}",
                at_step=gate_name,
            )
        return decision.action

    def abort(self, reason: str = "user requested stop", at_step: str = "") -> None:
        """Signal this run to abort at the next checkpoint.

        Safe to call from any thread — flips the abort event and emits a
        :class:`RunAborted` event immediately. The orchestrator may emit its
        own ``RunAborted`` when it unwinds; the first wins the narrative.
        """
        if self.abort_event.is_set():
            return  # already aborted
        self.abort_event.set()
        self.emit(RunAborted(run_id=self.run_id, reason=reason, at_step=at_step))
        _log.info("run %s aborted: %s", self.run_id, reason)
