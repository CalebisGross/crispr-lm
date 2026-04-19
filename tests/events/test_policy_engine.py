"""PolicyEngine: three-gate decisions under each mode + threshold breach."""

from __future__ import annotations

from pathlib import Path

import pytest

from crispr_lm.policy import Decision, GateContext, PolicyEngine, load_policy
from crispr_lm.policy.engine import AUTO_PROCEED, HALT_FOR_HUMAN


def test_default_policy_loads_v1() -> None:
    p = load_policy()
    assert p.version == "v1"
    assert "g1_diagnose" in p.thresholds


# ── G1: diagnose confidence + router margin ─────────────────────────────


def test_g1_confident_diagnosis_proceeds() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g1_diagnose",
            mode="policy",
            failure_type="factual_hallucination",
            confidence=0.82,
            router_margin=0.15,
        )
    )
    assert d.action == AUTO_PROCEED
    assert d.policy_version == "v1"
    assert "confidence" in d.evidence


def test_g1_low_confidence_halts() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g1_diagnose",
            mode="policy",
            failure_type="factual_hallucination",
            confidence=0.30,  # below 0.50 threshold
        )
    )
    assert d.action == HALT_FOR_HUMAN
    assert "confidence" in d.reason.lower()


def test_g1_missing_failure_type_halts() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g1_diagnose",
            mode="policy",
            failure_type="",
            confidence=0.9,
        )
    )
    assert d.action == HALT_FOR_HUMAN
    assert "failure_type" in d.reason


def test_g1_low_router_margin_halts() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g1_diagnose",
            mode="policy",
            failure_type="factual",
            confidence=0.9,
            router_margin=0.001,  # below 0.02
        )
    )
    assert d.action == HALT_FOR_HUMAN
    assert "margin" in d.reason


def test_g1_missing_router_margin_ignored() -> None:
    """If router_margin is None (router not wired yet), don't halt on it."""
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g1_diagnose",
            mode="policy",
            failure_type="factual",
            confidence=0.9,
            router_margin=None,
        )
    )
    assert d.action == AUTO_PROCEED


# ── G2: lens source + peak layer ────────────────────────────────────────


def test_g2_lens_source_proceeds() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g2_lens",
            mode="policy",
            layer_source="lens",
            peak_layer=18,
        )
    )
    assert d.action == AUTO_PROCEED


def test_g2_heuristic_source_halts() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g2_lens",
            mode="policy",
            layer_source="heuristic",
            peak_layer=-1,
        )
    )
    assert d.action == HALT_FOR_HUMAN
    assert "source" in d.reason


def test_g2_peak_out_of_range_halts() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g2_lens",
            mode="policy",
            layer_source="lens",
            peak_layer=999,
        )
    )
    assert d.action == HALT_FOR_HUMAN


# ── G3: dW norm + novelty + cache-hit bypass ────────────────────────────


def test_g3_small_edit_proceeds() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g3_push",
            mode="policy",
            dw_frobenius_norm=0.08,
            novelty_score=0.25,
        )
    )
    assert d.action == AUTO_PROCEED


def test_g3_large_dw_halts() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g3_push",
            mode="policy",
            dw_frobenius_norm=0.30,  # above 0.15
        )
    )
    assert d.action == HALT_FOR_HUMAN
    assert "ΔW" in d.reason or "dw" in d.reason.lower()


def test_g3_missing_dw_halts_conservatively() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g3_push",
            mode="policy",
            dw_frobenius_norm=None,
        )
    )
    assert d.action == HALT_FOR_HUMAN
    assert "unmeasured" in d.reason


def test_g3_cache_hit_bypasses_checks() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g3_push",
            mode="policy",
            cache_hit=True,
            dw_frobenius_norm=None,  # would otherwise halt
            novelty_score=0.99,  # would otherwise halt
        )
    )
    assert d.action == AUTO_PROCEED
    assert "cache" in d.reason.lower()


def test_g3_high_novelty_halts() -> None:
    p = load_policy()
    d = p.decide(
        GateContext(
            gate="g3_push",
            mode="policy",
            dw_frobenius_norm=0.10,
            novelty_score=0.80,  # above 0.40
        )
    )
    assert d.action == HALT_FOR_HUMAN


# ── Modes ───────────────────────────────────────────────────────────────


def test_manual_mode_always_halts() -> None:
    p = load_policy()
    for gate in ("g1_diagnose", "g2_lens", "g3_push"):
        d = p.decide(
            GateContext(
                gate=gate,
                mode="manual",
                failure_type="factual",
                confidence=1.0,
                layer_source="lens",
                peak_layer=18,
                dw_frobenius_norm=0.01,
            )
        )
        assert d.action == HALT_FOR_HUMAN


def test_observe_mode_always_proceeds_but_records_intent() -> None:
    p = load_policy()
    # A threshold breach that would normally halt
    d = p.decide(
        GateContext(
            gate="g3_push",
            mode="observe",
            dw_frobenius_norm=0.90,  # way above limit
        )
    )
    assert d.action == AUTO_PROCEED
    # The evidence should record what policy WOULD have done
    assert d.evidence.get("observed_action") == HALT_FOR_HUMAN


# ── Serialization ───────────────────────────────────────────────────────


def test_decision_is_json_safe_via_dict() -> None:
    """Decision fields must serialize cleanly into a GateEvaluated event."""
    d = Decision(
        action=AUTO_PROCEED,
        reason="ok",
        evidence={"a": 1, "b": [1, 2]},
        policy_version="v1",
    )
    import json

    json.dumps({
        "action": d.action,
        "reason": d.reason,
        "evidence": d.evidence,
        "policy_version": d.policy_version,
    })


def test_invalid_action_raises() -> None:
    with pytest.raises(ValueError):
        Decision(action="bogus", reason="x")


def test_unknown_gate_raises() -> None:
    p = load_policy()
    with pytest.raises(KeyError):
        p.decide(GateContext(gate="g4_made_up"))


def test_from_yaml_custom_path(tmp_path: Path) -> None:
    """A test-time policy can override any threshold via a tmp YAML."""
    custom = tmp_path / "test.yaml"
    custom.write_text(
        "version: test1\n"
        "g1_diagnose:\n"
        "  min_confidence: 0.95\n"
        "g2_lens:\n"
        "  allow_sources: [lens]\n"
        "  peak_layer_min: 0\n"
        "  peak_layer_max: 34\n"
        "g3_push:\n"
        "  dw_frobenius_max: 0.01\n"
        "  novelty_max: 0.05\n"
        "  cache_hit_skip_checks: false\n"
    )
    p = PolicyEngine.from_yaml(custom)
    assert p.version == "test1"
    d = p.decide(
        GateContext(
            gate="g1_diagnose",
            mode="policy",
            failure_type="factual",
            confidence=0.9,  # below 0.95 in test policy
        )
    )
    assert d.action == HALT_FOR_HUMAN
    assert d.policy_version == "test1"
