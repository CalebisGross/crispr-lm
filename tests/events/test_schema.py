"""Round-trip tests for the event schema."""

from __future__ import annotations

import pytest

from crispr_lm.events.schema import (
    DiagnosisEmitted,
    GateEvaluated,
    RunCompleted,
    RunStarted,
    SpokePushed,
    StepStarted,
    TrainStep,
    VerifyResult,
    event_from_dict,
)


def test_run_started_round_trip():
    evt = RunStarted(
        run_id="r1",
        mode="policy",
        trigger="monitor",
        defect={"prompt": "Q?", "expected": "A", "wrong": "B"},
    )
    data = evt.to_dict()
    assert data["event_type"] == "run_started"
    assert data["run_id"] == "r1"
    assert data["mode"] == "policy"
    assert data["defect"]["prompt"] == "Q?"

    back = event_from_dict(data)
    assert isinstance(back, RunStarted)
    assert back == evt


def test_train_step_round_trip():
    evt = TrainStep(run_id="r2", seq=17, step_index=5, loss=2.718, lr=1e-4)
    assert evt.to_dict()["event_type"] == "train_step"
    back = event_from_dict(evt.to_dict())
    assert isinstance(back, TrainStep)
    assert back.loss == pytest.approx(2.718)
    assert back.seq == 17


def test_all_registered_types_round_trip():
    """Every concrete event class must round-trip through event_from_dict."""
    cases = [
        RunStarted(run_id="r"),
        RunCompleted(run_id="r"),
        StepStarted(run_id="r", step="diagnose"),
        DiagnosisEmitted(run_id="r", failure_type="factual", confidence=0.8),
        TrainStep(run_id="r", step_index=0, loss=1.0),
        SpokePushed(
            run_id="r",
            layers=[3, 5],
            gate_biases={"3": 1.0, "5": 1.0},
            prev_gate_biases={"3": 0.0, "5": 0.0},
            quantized_bytes=4096,
            latency_s=0.25,
        ),
        VerifyResult(
            run_id="r",
            defect_fixed=True,
            answer_before="wrong",
            answer_after="right",
            regression_ok=4,
            regression_total=4,
        ),
        GateEvaluated(
            run_id="r",
            gate="g3_push",
            action="halt_for_human",
            reason="dW_frobenius above threshold",
            evidence={"dW": 0.2},
            policy_version="v1",
        ),
    ]
    for evt in cases:
        data = evt.to_dict()
        back = event_from_dict(data)
        assert type(back) is type(evt)
        assert back.run_id == evt.run_id


def test_unknown_event_type_raises():
    with pytest.raises(ValueError, match="unknown event_type"):
        event_from_dict({"event_type": "made_up", "run_id": "r"})


def test_missing_event_type_raises():
    with pytest.raises(ValueError, match="missing 'event_type'"):
        event_from_dict({"run_id": "r"})
