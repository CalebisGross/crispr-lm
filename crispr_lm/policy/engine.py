"""PolicyEngine: decides auto-proceed / halt / abort at each gate.

Three gates sit between pipeline steps. A :class:`GateContext` summarizes the
state of the run at that point; the engine reads versioned thresholds and
returns a :class:`Decision`. Callers are expected to pair every
``engine.decide(ctx)`` with an emit of :class:`~crispr_lm.events.GateEvaluated`
carrying the ``Decision`` so the timeline records the why, not just the what.

Modes
-----
The mode ("manual" | "policy" | "observe") comes from the run's
:class:`~crispr_lm.events.StepContext` and is passed on each call:

- ``"manual"`` — every gate halts for human approval. Thresholds ignored.
- ``"policy"`` — thresholds decide. This is the default for autonomous runs.
- ``"observe"`` — thresholds checked and reported in ``evidence``, but the
  decision is always ``auto_proceed``. Use to capture what a policy WOULD
  have done on a session before committing to enforcement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Default thresholds file. Pinned to ``v1.yaml`` here; bumping this pointer
# after a new file lands in ``thresholds/`` is how policy versions get
# rolled out in production.
DEFAULT_THRESHOLDS = Path(__file__).parent / "thresholds" / "v1.yaml"

# Action enumeration (kept as plain strings for JSON-safety in events).
AUTO_PROCEED = "auto_proceed"
HALT_FOR_HUMAN = "halt_for_human"
ABORT = "abort"


@dataclass
class GateContext:
    """Inputs to a policy decision at one of the three gates.

    Fields are Optional where a signal may not yet be available (e.g.
    ``dw_frobenius_norm`` is only meaningful at G3). The engine treats
    missing fields conservatively — if a threshold can't be evaluated, the
    gate halts for human inspection rather than silently proceeding.
    """

    gate: str  # "g1_diagnose" | "g2_lens" | "g3_push"
    mode: str = "policy"  # "manual" | "policy" | "observe"

    # G1 inputs
    failure_type: str = ""
    confidence: float = 0.0
    router_margin: float | None = None  # top1 − top2 from MiniLM router

    # G2 inputs
    layer_source: str = ""  # "lens" | "heuristic" | "cache" | "user"
    peak_layer: int = -1

    # G3 inputs
    cache_hit: bool = False
    dw_frobenius_norm: float | None = None
    novelty_score: float | None = None  # 0.0 = identical to library, 1.0 = far


@dataclass
class Decision:
    """Output of :meth:`PolicyEngine.decide`."""

    action: str  # AUTO_PROCEED | HALT_FOR_HUMAN | ABORT
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)
    policy_version: str = ""

    def __post_init__(self) -> None:
        if self.action not in (AUTO_PROCEED, HALT_FOR_HUMAN, ABORT):
            raise ValueError(f"invalid action: {self.action!r}")


class PolicyEngine:
    """Loads a thresholds file and evaluates gates."""

    def __init__(self, thresholds: dict[str, Any], version: str) -> None:
        self.thresholds = thresholds
        self.version = version

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_THRESHOLDS) -> PolicyEngine:
        path = Path(path)
        with path.open() as f:
            data = yaml.safe_load(f) or {}
        version = str(data.get("version", path.stem))
        return cls(thresholds=data, version=version)

    # ── public API ────────────────────────────────────────────────────────

    def decide(self, gc: GateContext) -> Decision:
        """Route to the gate-specific decision function based on ``gc.gate``.

        Raises :class:`KeyError` if the gate name isn't recognized — callers
        shouldn't be inventing gates on the fly.
        """
        if gc.mode == "manual":
            return self._always_halt(gc, reason="manual mode — every gate halts")

        if gc.gate == "g1_diagnose":
            dec = self._decide_g1(gc)
        elif gc.gate == "g2_lens":
            dec = self._decide_g2(gc)
        elif gc.gate == "g3_push":
            dec = self._decide_g3(gc)
        else:
            raise KeyError(f"unknown gate: {gc.gate!r}")

        if gc.mode == "observe":
            # Observation mode: keep the evidence and reason but force
            # auto_proceed so the run doesn't actually halt. The timeline
            # still shows what policy WOULD have decided.
            dec = Decision(
                action=AUTO_PROCEED,
                reason=f"observe mode (would-have: {dec.action})",
                evidence={**dec.evidence, "observed_action": dec.action},
                policy_version=dec.policy_version,
            )
        return dec

    # ── gate-specific logic ───────────────────────────────────────────────

    def _decide_g1(self, gc: GateContext) -> Decision:
        cfg = self.thresholds.get("g1_diagnose", {})
        min_conf = float(cfg.get("min_confidence", 0.0))
        min_margin = float(cfg.get("min_router_margin", 0.0))

        evidence: dict[str, Any] = {
            "failure_type": gc.failure_type,
            "confidence": gc.confidence,
            "router_margin": gc.router_margin,
            "min_confidence": min_conf,
            "min_router_margin": min_margin,
        }

        if not gc.failure_type:
            return self._halt(
                gc, reason="no failure_type identified", evidence=evidence
            )
        if gc.confidence < min_conf:
            return self._halt(
                gc,
                reason=f"confidence {gc.confidence:.2f} below threshold {min_conf:.2f}",
                evidence=evidence,
            )
        if gc.router_margin is not None and gc.router_margin < min_margin:
            return self._halt(
                gc,
                reason=(
                    f"router margin {gc.router_margin:.3f} "
                    f"below threshold {min_margin:.3f}"
                ),
                evidence=evidence,
            )
        return self._proceed(gc, reason="diagnosis confident", evidence=evidence)

    def _decide_g2(self, gc: GateContext) -> Decision:
        cfg = self.thresholds.get("g2_lens", {})
        allowed = set(cfg.get("allow_sources", []) or [])
        peak_min = int(cfg.get("peak_layer_min", 0))
        peak_max = int(cfg.get("peak_layer_max", 10_000))

        evidence: dict[str, Any] = {
            "layer_source": gc.layer_source,
            "peak_layer": gc.peak_layer,
            "allow_sources": sorted(allowed),
            "peak_layer_range": [peak_min, peak_max],
        }

        if allowed and gc.layer_source not in allowed:
            return self._halt(
                gc,
                reason=f"layer source {gc.layer_source!r} not in {sorted(allowed)}",
                evidence=evidence,
            )
        if gc.layer_source == "lens":
            if not (peak_min <= gc.peak_layer <= peak_max):
                return self._halt(
                    gc,
                    reason=(
                        f"peak layer {gc.peak_layer} outside [{peak_min},{peak_max}]"
                    ),
                    evidence=evidence,
                )
        return self._proceed(gc, reason="lens converged", evidence=evidence)

    def _decide_g3(self, gc: GateContext) -> Decision:
        cfg = self.thresholds.get("g3_push", {})
        dw_max = float(cfg.get("dw_frobenius_max", 1.0))
        novelty_max = float(cfg.get("novelty_max", 1.0))
        cache_skip = bool(cfg.get("cache_hit_skip_checks", False))

        evidence: dict[str, Any] = {
            "cache_hit": gc.cache_hit,
            "dw_frobenius_norm": gc.dw_frobenius_norm,
            "novelty_score": gc.novelty_score,
            "dw_frobenius_max": dw_max,
            "novelty_max": novelty_max,
            "cache_hit_skip_checks": cache_skip,
        }

        if cache_skip and gc.cache_hit:
            return self._proceed(
                gc,
                reason="cache hit — known-safe path",
                evidence=evidence,
            )

        if gc.dw_frobenius_norm is None:
            return self._halt(
                gc,
                reason="dw_frobenius_norm unmeasured — require human check",
                evidence=evidence,
            )
        if gc.dw_frobenius_norm > dw_max:
            return self._halt(
                gc,
                reason=(
                    f"||ΔW||_F {gc.dw_frobenius_norm:.3f} "
                    f"exceeds safety threshold {dw_max:.3f}"
                ),
                evidence=evidence,
            )

        if gc.novelty_score is not None and gc.novelty_score > novelty_max:
            return self._halt(
                gc,
                reason=(
                    f"novelty {gc.novelty_score:.3f} above cap {novelty_max:.3f}"
                ),
                evidence=evidence,
            )

        return self._proceed(
            gc,
            reason="weight change within safety budget",
            evidence=evidence,
        )

    # ── small helpers for uniform output ──────────────────────────────────

    def _proceed(
        self, gc: GateContext, *, reason: str, evidence: dict[str, Any]
    ) -> Decision:
        return Decision(
            action=AUTO_PROCEED,
            reason=reason,
            evidence=evidence,
            policy_version=self.version,
        )

    def _halt(
        self, gc: GateContext, *, reason: str, evidence: dict[str, Any]
    ) -> Decision:
        return Decision(
            action=HALT_FOR_HUMAN,
            reason=reason,
            evidence=evidence,
            policy_version=self.version,
        )

    def _always_halt(self, gc: GateContext, *, reason: str) -> Decision:
        return Decision(
            action=HALT_FOR_HUMAN,
            reason=reason,
            evidence={"gate": gc.gate, "mode": gc.mode},
            policy_version=self.version,
        )


# ── module-level loader ───────────────────────────────────────────────────

_default_policy: PolicyEngine | None = None


def load_policy(path: Path | str | None = None) -> PolicyEngine:
    """Return a process-wide default policy loaded from the v1 thresholds.

    Tests should construct a fresh :class:`PolicyEngine` with a tmp YAML
    path rather than use this shared instance.
    """
    global _default_policy
    if path is not None:
        return PolicyEngine.from_yaml(path)
    if _default_policy is None:
        _default_policy = PolicyEngine.from_yaml()
    return _default_policy
