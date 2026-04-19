"""MiniLM router wiring into pipeline.fix() G1.

We don't train a real MiniLM here — too slow + needs the model download.
Instead we inject a fake router via ``set_cached_router`` and verify:
  1. When the router returns a high margin, G1 receives it and auto-proceeds.
  2. When the router returns a margin below threshold, G1 halts.
  3. When no router is loaded, router_margin=None and G1 falls back to
     confidence only (matching pre-router behavior).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crispr_lm import pipeline as pl
from crispr_lm.events import EventBus, StepContext
from crispr_lm.policy import PolicyEngine, RouterResult
from crispr_lm.policy.router import reset_cached_router, set_cached_router


def _write_test_policy(tmp_path: Path) -> Path:
    import yaml

    path = tmp_path / "policy.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "version": "testv1",
                "g1_diagnose": {
                    "min_confidence": 0.5,
                    "min_router_margin": 0.02,
                },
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
        )
    )
    return path


@pytest.fixture
def _stub_pipeline_with_cache_hit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Reusable stub that ensures the run would complete (cache hit at G3)."""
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
                "escalation_chain": [],
                "reasoning": "",
                "target_layers": [8],
            },
            "target_layers": [8],
            "recommended_edit": "spoke_training",
            # cache hit so G3 auto-proceeds without dW measurement
            "cached_gate_biases": {8: 1.0},
        }

    def fake_localize(*a, **kw):
        return {
            "layers": [8],
            "peak_layer": 8,
            "commitment_layers": [8],
            "trajectory": "",
            "chat_prompt": "",
            "lens_suffix": "",
            "candidates": [],
            "final_output_token": "",
            "p_correct_trajectory": [0.0] * 35,
            "p_wrong_trajectory": [0.0] * 35,
            "_model": None,
            "_tokenizer": None,
        }

    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"")

    monkeypatch.setattr(pl, "step_diagnose", fake_diagnose)
    monkeypatch.setattr(pl, "step_localize_with_lens", fake_localize)
    monkeypatch.setattr(pl, "step_train", lambda *a, **kw: ckpt)
    monkeypatch.setattr(
        pl,
        "step_push_spokes_f32",
        lambda *a, **kw: {"n_tensors": 1, "push_seconds": 0.1, "trained_layers": [8]},
    )
    monkeypatch.setattr(
        pl,
        "step_verify",
        lambda *a, **kw: {
            "defect_fixed": True,
            "answer": "The answer is right.",
            "regression_ok": 4,
            "regression_total": 4,
            "regression_details": [],
        },
    )
    monkeypatch.setattr(pl, "register_layer_result", lambda **kw: None)


def _find_g1(events: list[dict]) -> dict:
    return next(
        e
        for e in events
        if e.get("event_type") == "gate_evaluated" and e.get("gate") == "g1_diagnose"
    )


def test_g1_receives_router_margin_when_router_loaded(
    _stub_pipeline_with_cache_hit, tmp_path: Path
) -> None:
    """A confident router result flows into G1's evidence + auto-proceeds."""
    fake_router = MagicMock()
    fake_router.classify.return_value = RouterResult(
        defect_id=42, margin=0.25, top_class=42, top_proba=0.90, topic="geography"
    )
    set_cached_router(fake_router)
    try:
        policy = PolicyEngine.from_yaml(_write_test_policy(tmp_path))
        bus = EventBus(log_path=tmp_path / "events.jsonl")
        ctx = StepContext(mode="policy", bus=bus, policy=policy)

        out = pl.fix_autonomous(prompt="Q?", expected="a", wrong="b", ctx=ctx)
        assert out["result"]["defect_fixed"] is True

        g1 = _find_g1(bus.replay())
        assert g1["action"] == "auto_proceed"
        assert g1["evidence"]["router_margin"] == pytest.approx(0.25)

        # ApprovalRequested preview should also carry the matched defect
        # so the GUI modal can surface "this looks like library entry #42".
        approvals = [
            e
            for e in bus.replay()
            if e["event_type"] == "approval_requested" and e.get("gate") == "g1_diagnose"
        ]
        # Auto-proceed → no approval emitted.
        assert approvals == []
    finally:
        reset_cached_router()


def test_g1_halts_when_router_margin_below_threshold(
    _stub_pipeline_with_cache_hit, tmp_path: Path
) -> None:
    """A weak router signal (margin below 0.02) makes G1 halt."""
    fake_router = MagicMock()
    fake_router.classify.return_value = RouterResult(
        defect_id=None,
        margin=0.005,  # below the 0.02 threshold
        top_class=-1,
        top_proba=0.15,
    )
    set_cached_router(fake_router)
    try:
        policy = PolicyEngine.from_yaml(_write_test_policy(tmp_path))
        bus = EventBus(log_path=tmp_path / "events.jsonl")
        ctx = StepContext(mode="policy", bus=bus, policy=policy)

        with pytest.raises(Exception):  # PipelineAborted
            pl.fix_autonomous(prompt="Q?", expected="a", wrong="b", ctx=ctx)

        g1 = _find_g1(bus.replay())
        assert g1["action"] == "halt_for_human"
        assert "margin" in g1["reason"].lower()
        assert g1["evidence"]["router_margin"] == pytest.approx(0.005)
    finally:
        reset_cached_router()


def test_g1_falls_back_to_confidence_when_no_router_artifact(
    _stub_pipeline_with_cache_hit, tmp_path: Path
) -> None:
    """No cached router → router_margin=None → G1 relies on confidence only."""
    # Explicitly disable the cached router so the loader short-circuits.
    set_cached_router(None)
    try:
        policy = PolicyEngine.from_yaml(_write_test_policy(tmp_path))
        bus = EventBus(log_path=tmp_path / "events.jsonl")
        ctx = StepContext(mode="policy", bus=bus, policy=policy)

        out = pl.fix_autonomous(prompt="Q?", expected="a", wrong="b", ctx=ctx)
        assert out["result"]["defect_fixed"] is True

        g1 = _find_g1(bus.replay())
        assert g1["action"] == "auto_proceed"
        assert g1["evidence"]["router_margin"] is None
    finally:
        reset_cached_router()
