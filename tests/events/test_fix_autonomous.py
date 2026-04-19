"""fix_autonomous: policy gates wired into the pipeline.

Stubs the same step functions as ``test_pipeline_instrumentation`` and
verifies that GateEvaluated events fire at each gate boundary, and that
policy halts propagate to RunAborted.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crispr_lm import pipeline as pl
from crispr_lm.events import EventBus, StepContext
from crispr_lm.policy import PolicyEngine


def _write_policy(tmp_path: Path, overrides: dict) -> Path:
    """Write a minimal YAML policy for test; ``overrides`` merges into the
    default v1 structure."""
    import yaml

    base = {
        "version": "testv1",
        "g1_diagnose": {"min_confidence": 0.5, "min_router_margin": 0.02},
        "g2_lens": {
            "allow_sources": ["lens", "cache", "user"],
            "peak_layer_min": 0,
            "peak_layer_max": 34,
        },
        "g3_push": {
            "dw_frobenius_max": 0.15,
            "novelty_max": 0.40,
            "cache_hit_skip_checks": True,
        },
    }
    # shallow-merge so callers can override one subkey
    for k, v in overrides.items():
        if k in base and isinstance(v, dict):
            base[k] = {**base[k], **v}  # type: ignore[dict-item]
        else:
            base[k] = v
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(base))
    return path


@pytest.fixture
def _stub_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Reuse the stubbing pattern from test_pipeline_instrumentation."""
    monkeypatch.setattr(pl, "RESULTS_DIR", tmp_path)

    fake_daemon = MagicMock(spec=pl.Daemon)
    fake_daemon.url = "http://fake"
    fake_daemon.is_ready.return_value = False
    fake_daemon.get_gate_biases.return_value = {i: 0.0 for i in range(35)}
    monkeypatch.setattr(pl, "Daemon", lambda url: fake_daemon)

    def fake_diagnose(prompt, expected, wrong, n_layers=35):
        return {
            "diagnosis": {
                "failure_type": "factual_hallucination",
                "confidence": 0.8,
                "recommended_edit": "spoke_training",
                "escalation_chain": ["rome", "spoke_training"],
                "reasoning": "classified",
                "target_layers": [8, 12],
            },
            "target_layers": [8, 12],
            "recommended_edit": "spoke_training",
            "cached_gate_biases": None,
        }

    def fake_localize(prompt, expected, wrong, device="cuda", **kwargs):
        return {
            "layers": [14, 18],
            "peak_layer": 18,
            "commitment_layers": [14],
            "trajectory": "...",
            "chat_prompt": "",
            "lens_suffix": "",
            "candidates": [],
            "final_output_token": "",
            "p_correct_trajectory": [0.0] * 35,
            "p_wrong_trajectory": [0.0] * 35,
            "_model": None,
            "_tokenizer": None,
        }

    ckpt_file = tmp_path / "checkpoint.pt"
    ckpt_file.write_bytes(b"")

    def fake_train(*args, **kwargs):
        return ckpt_file

    def fake_push(ckpt_path, daemon, gate_biases, *, clear_existing=True):
        return {
            "n_tensors": 4,
            "push_seconds": 0.1,
            "trained_layers": [14, 18],
        }

    def fake_verify(daemon, prompt, expected, wrong, system="..."):
        return {
            "defect_fixed": True,
            "answer": "The answer is right.",
            "regression_ok": 4,
            "regression_total": 4,
            "regression_details": [],
        }

    monkeypatch.setattr(pl, "step_diagnose", fake_diagnose)
    monkeypatch.setattr(pl, "step_localize_with_lens", fake_localize)
    monkeypatch.setattr(pl, "step_train", fake_train)
    monkeypatch.setattr(pl, "step_push_spokes_f32", fake_push)
    monkeypatch.setattr(pl, "step_verify", fake_verify)
    monkeypatch.setattr(pl, "register_layer_result", lambda **kw: None)
    return fake_daemon


def test_fix_autonomous_observe_mode_emits_all_gates(
    _stub_pipeline, tmp_path: Path
) -> None:
    """observe mode runs through every gate and never halts."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(mode="observe", bus=bus)

    out = pl.fix_autonomous(
        prompt="Q?", expected="a", wrong="b", ctx=ctx, mode="observe"
    )
    assert out["result"]["defect_fixed"] is True

    events = bus.replay()
    gate_events = [e for e in events if e["event_type"] == "gate_evaluated"]
    gates = [e["gate"] for e in gate_events]
    assert gates == ["g1_diagnose", "g2_lens", "g3_push"]
    for e in gate_events:
        assert e["action"] == "auto_proceed"  # observe always proceeds
        # evidence should carry the "observed_action" field
        assert "observed_action" in e["evidence"]


def test_fix_autonomous_policy_halts_at_g1_on_low_confidence(
    _stub_pipeline, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Policy mode: low classifier confidence halts at G1 and emits
    ApprovalRequested + RunAborted."""
    # Override diagnose to return low confidence
    monkeypatch.setattr(
        pl,
        "step_diagnose",
        lambda prompt, expected, wrong, n_layers=35: {
            "diagnosis": {
                "failure_type": "factual_hallucination",
                "confidence": 0.2,  # below 0.5 threshold
                "recommended_edit": "spoke_training",
                "escalation_chain": [],
                "reasoning": "weak",
                "target_layers": [5],
            },
            "target_layers": [5],
            "recommended_edit": "spoke_training",
            "cached_gate_biases": None,
        },
    )

    policy_path = _write_policy(tmp_path, {})
    policy = PolicyEngine.from_yaml(policy_path)
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(mode="policy", bus=bus, policy=policy)

    with pytest.raises(Exception):  # PipelineAborted
        pl.fix_autonomous(
            prompt="Q?", expected="a", wrong="b", ctx=ctx, mode="policy"
        )

    events = bus.replay()
    types = [e["event_type"] for e in events]
    assert "gate_evaluated" in types
    assert "approval_requested" in types
    assert "run_aborted" in types

    halted = [e for e in events if e["event_type"] == "gate_evaluated"][0]
    assert halted["gate"] == "g1_diagnose"
    assert halted["action"] == "halt_for_human"
    assert halted["policy_version"] == "testv1"
    # Shouldn't have gotten to the later gates
    assert "spoke_pushed" not in types


def test_fix_autonomous_policy_halts_at_g2_on_heuristic_source(
    _stub_pipeline, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """If the lens fails and we fall back to heuristic layers, G2 halts."""

    def lens_fails(*args, **kwargs):
        raise RuntimeError("lens exploded")

    monkeypatch.setattr(pl, "step_localize_with_lens", lens_fails)

    policy_path = _write_policy(tmp_path, {})
    policy = PolicyEngine.from_yaml(policy_path)
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(mode="policy", bus=bus, policy=policy)

    with pytest.raises(Exception):
        pl.fix_autonomous(
            prompt="Q?", expected="a", wrong="b", ctx=ctx, mode="policy"
        )

    events = bus.replay()
    g2 = [
        e
        for e in events
        if e.get("event_type") == "gate_evaluated" and e.get("gate") == "g2_lens"
    ]
    assert len(g2) == 1
    assert g2[0]["action"] == "halt_for_human"
    assert "heuristic" in g2[0]["reason"]


def test_fix_autonomous_cache_hit_bypasses_g3(
    _stub_pipeline, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cache hit on known-safe edit lets G3 auto-proceed despite missing dW."""
    # Inject a cached_gate_biases to trigger the cache-hit path
    monkeypatch.setattr(
        pl,
        "step_diagnose",
        lambda prompt, expected, wrong, n_layers=35: {
            "diagnosis": {
                "failure_type": "factual_hallucination",
                "confidence": 0.9,
                "recommended_edit": "spoke_training",
                "escalation_chain": [],
                "reasoning": "cached",
                "target_layers": [8],
            },
            "target_layers": [8],
            "recommended_edit": "spoke_training",
            "cached_gate_biases": {8: 1.0},
        },
    )

    policy_path = _write_policy(tmp_path, {})
    policy = PolicyEngine.from_yaml(policy_path)
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(mode="policy", bus=bus, policy=policy)

    out = pl.fix_autonomous(
        prompt="Q?", expected="a", wrong="b", ctx=ctx, mode="policy"
    )
    assert out["result"]["defect_fixed"] is True

    events = bus.replay()
    g3 = [
        e
        for e in events
        if e.get("event_type") == "gate_evaluated" and e.get("gate") == "g3_push"
    ]
    assert len(g3) == 1
    assert g3[0]["action"] == "auto_proceed"
    assert "cache" in g3[0]["reason"].lower()
    # Run completed normally
    assert events[-1]["event_type"] == "run_completed"


def test_fix_autonomous_policy_halts_at_g3_without_cache_hit(
    _stub_pipeline, tmp_path: Path
) -> None:
    """No cache hit + unmeasured dW → G3 halts (conservative default)."""
    policy_path = _write_policy(tmp_path, {})
    policy = PolicyEngine.from_yaml(policy_path)
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(mode="policy", bus=bus, policy=policy)

    with pytest.raises(Exception):
        pl.fix_autonomous(
            prompt="Q?", expected="a", wrong="b", ctx=ctx, mode="policy"
        )

    events = bus.replay()
    g3 = [
        e
        for e in events
        if e.get("event_type") == "gate_evaluated" and e.get("gate") == "g3_push"
    ]
    assert len(g3) == 1
    assert g3[0]["action"] == "halt_for_human"
    assert "unmeasured" in g3[0]["reason"]


def test_fix_autonomous_default_mode_is_policy(
    _stub_pipeline, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Calling fix_autonomous without ctx auto-creates one in policy mode."""
    # Make cache hit so the run completes (bypasses G3 measurement)
    monkeypatch.setattr(
        pl,
        "step_diagnose",
        lambda prompt, expected, wrong, n_layers=35: {
            "diagnosis": {
                "failure_type": "factual_hallucination",
                "confidence": 0.9,
                "recommended_edit": "spoke_training",
                "escalation_chain": [],
                "reasoning": "cached",
                "target_layers": [8],
            },
            "target_layers": [8],
            "recommended_edit": "spoke_training",
            "cached_gate_biases": {8: 1.0},
        },
    )

    # No ctx, no explicit bus — uses module defaults
    out = pl.fix_autonomous(prompt="Q?", expected="a", wrong="b")
    # Run completed successfully — policy gates passed in default config
    assert out["result"]["defect_fixed"] is True
    assert out["run_id"] is not None
