"""Integration tests for pipeline ``fix()`` event emission.

The step functions and daemon client are monkeypatched so we can verify
what events are emitted without loading HF models or running a daemon. The
test exercises the orchestrator's ctx-wiring, not the editing itself.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crispr_lm import pipeline as pl
from crispr_lm.events import EventBus, StepContext


@pytest.fixture
def _stub_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Replace the expensive steps + daemon with minimal stubs."""

    # Redirect RESULTS_DIR so fix() writes into tmp_path.
    monkeypatch.setattr(pl, "RESULTS_DIR", tmp_path)

    # Daemon stub: stays "ready" and answers verify with a fixed good result.
    fake_daemon = MagicMock(spec=pl.Daemon)
    fake_daemon.url = "http://fake"
    fake_daemon.is_ready.return_value = False  # avoids the systemctl stop path
    fake_daemon.get_gate_biases.return_value = {i: 0.0 for i in range(35)}
    monkeypatch.setattr(pl, "Daemon", lambda url: fake_daemon)

    def fake_diagnose(prompt, expected, wrong, n_layers=35):
        return {
            "diagnosis": {
                "failure_type": "factual_hallucination",
                "confidence": 0.8,
                "recommended_edit": "spoke_training",
                "escalation_chain": ["rome", "spoke_training", "micro_finetune"],
                "reasoning": "classified as factual",
                "target_layers": [8, 12, 16, 20],
            },
            "target_layers": [8, 12, 16, 20],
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
    ckpt_file.write_bytes(b"")  # empty stub; push_stub doesn't touch it

    def fake_train(*args, **kwargs):
        # Simulate a 3-iteration training loop emitting via on_step if set.
        cb = kwargs.get("on_step")
        if cb is not None:
            for i, loss in enumerate([1.2, 0.6, 0.3]):
                cb(i, loss)
        return ckpt_file

    def fake_push(ckpt_path, daemon, gate_biases, *, clear_existing=True):
        return {
            "n_tensors": 6,
            "push_seconds": 0.123,
            "trained_layers": [14, 18],
        }

    def fake_verify(daemon, prompt, expected, wrong, system="..."):
        return {
            "defect_fixed": True,
            "answer": "The answer is 12.",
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


def test_fix_without_ctx_emits_nothing(
    _stub_pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backward compat: CLI callers pass no ctx and see no event emissions."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    # Monkeypatch the *default* bus too so any accidental emits would be caught.
    from crispr_lm.events import bus as busmod

    monkeypatch.setattr(busmod, "_default_bus", bus)

    result = pl.fix(
        prompt="How many time zones does France have?",
        expected="12",
        wrong="one",
    )

    assert result["result"]["defect_fixed"] is True
    # No events should have been emitted.
    assert bus.replay() == []


def test_fix_with_ctx_emits_full_narrative(_stub_pipeline, tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(mode="observe", bus=bus)

    result = pl.fix(
        prompt="How many time zones does France have?",
        expected="12",
        wrong="one",
        ctx=ctx,
        trigger="human",
    )

    assert result["result"]["defect_fixed"] is True
    assert result["run_id"] == ctx.run_id

    events = bus.replay()
    types = [e["event_type"] for e in events]

    # Lifecycle narrative: run starts, every step is bracketed by started/finished,
    # payload events come inside their step.
    assert types[0] == "run_started"
    assert types[-1] == "run_completed"
    assert "diagnosis_emitted" in types
    assert "layers_selected" in types
    assert "spoke_pushed" in types
    assert "verify_result" in types

    # Every step must have matched started/finished pairs.
    started = [e for e in events if e["event_type"] == "step_started"]
    finished = [e for e in events if e["event_type"] == "step_finished"]
    assert len(started) == len(finished)
    assert [e["step"] for e in started] == [e["step"] for e in finished]
    assert [e["step"] for e in started] == ["diagnose", "localize", "train", "push", "verify"]


def test_fix_with_ctx_emits_train_step_per_iteration(
    _stub_pipeline, tmp_path: Path
) -> None:
    """on_step callback from step_train plumbs into TrainStep events."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(bus=bus)

    pl.fix(prompt="Q", expected="a", wrong="b", ctx=ctx)

    train_steps = [e for e in bus.replay() if e["event_type"] == "train_step"]
    assert len(train_steps) == 3  # matches the 3 iterations in fake_train
    losses = [e["loss"] for e in train_steps]
    assert losses == [1.2, 0.6, 0.3]
    step_indices = [e["step_index"] for e in train_steps]
    assert step_indices == [0, 1, 2]


def test_fix_with_ctx_records_lens_selection(_stub_pipeline, tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(bus=bus)

    pl.fix(prompt="Q", expected="a", wrong="b", ctx=ctx)

    layer_events = [e for e in bus.replay() if e["event_type"] == "layers_selected"]
    assert len(layer_events) == 1
    assert layer_events[0]["source"] == "lens"
    assert layer_events[0]["layers"] == [14, 18]
    assert layer_events[0]["peak_layer"] == 18


def test_fix_with_ctx_captures_prior_gate_biases_for_rollback(
    _stub_pipeline, tmp_path: Path
) -> None:
    """SpokePushed.prev_gate_biases must be non-empty so /runs/<id>/revert works."""
    _stub_pipeline.is_ready.return_value = True  # force the prior-bias capture
    _stub_pipeline.get_gate_biases.return_value = {3: 0.5, 5: 0.5, 8: 0.0}

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(bus=bus)
    pl.fix(prompt="Q", expected="a", wrong="b", ctx=ctx)

    pushed = [e for e in bus.replay() if e["event_type"] == "spoke_pushed"]
    assert len(pushed) == 1
    assert pushed[0]["prev_gate_biases"] == {"3": 0.5, "5": 0.5, "8": 0.0}


def test_fix_aborts_cleanly_when_abort_event_set(
    _stub_pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    ctx = StepContext(bus=bus)

    # Set the abort flag DURING diagnose so the next ctx.step() check_abort
    # trips and unwinds via PipelineAborted.
    orig_diagnose = pl.step_diagnose

    def diagnose_then_abort(*args, **kwargs):
        out = orig_diagnose(*args, **kwargs)
        ctx.abort(reason="test stop")
        return out

    monkeypatch.setattr(pl, "step_diagnose", diagnose_then_abort)

    with pytest.raises(Exception):  # PipelineAborted
        pl.fix(prompt="Q", expected="a", wrong="b", ctx=ctx)

    events = bus.replay()
    types = [e["event_type"] for e in events]
    # At minimum: run_started, step_started/finished for diagnose, run_aborted
    assert "run_started" in types
    assert "run_aborted" in types
    # No spoke_pushed — we aborted before the push step.
    assert "spoke_pushed" not in types
