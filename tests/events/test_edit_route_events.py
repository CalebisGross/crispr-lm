"""POST /edit emits the full pipeline narrative to the event bus.

Stubs the HF worker + daemon + step_push + step_verify to verify the
/edit handler emits RunStarted, LayersSelected, per-step boundaries,
SpokePushed, VerifyResult, and RunCompleted in order.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from crispr_lm.events import EventBus


@pytest.fixture
def _client_and_bus(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import crispr_lm.pipeline as pipe
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    app_mod.ACTIVE_RUNS.clear()

    # Stub: daemon complete() (baseline + verify both come back clean).
    monkeypatch.setattr(
        app_mod,
        "complete",
        lambda prompt, system="", max_tokens=600: {
            "content": "<|channel>thought\nreasoning<channel|>The answer is wrong.",
        },
    )

    # Stub: HF worker subprocess call.
    async def fake_worker(config, timeout_s=600):
        return {"ckpt_path": str(tmp_path / "checkpoint.pt")}

    monkeypatch.setattr(app_mod, "_hf_worker", fake_worker)

    # Stub: daemon cycle helpers.
    monkeypatch.setattr(app_mod, "_stop_daemon", lambda: None)
    monkeypatch.setattr(app_mod, "_start_daemon_and_wait", lambda: True)
    monkeypatch.setattr(app_mod.requests, "get", lambda *a, **kw: MagicMock(status_code=200))

    # Stub: the Daemon + push + verify path imported inside the handler.
    fake_daemon = MagicMock()
    fake_daemon.is_ready.return_value = True
    fake_daemon.get_gate_biases.return_value = {i: 0.0 for i in range(35)}
    monkeypatch.setattr(pipe, "Daemon", lambda url: fake_daemon)
    monkeypatch.setattr(
        pipe,
        "step_push_spokes_f32",
        lambda *a, **kw: {
            "n_tensors": 6,
            "push_seconds": 0.2,
            "trained_layers": [12, 16],
        },
    )
    monkeypatch.setattr(
        pipe,
        "step_verify",
        lambda *a, **kw: {
            "defect_fixed": True,
            "answer": "The answer is 12.",
            "regression_ok": 4,
            "regression_total": 4,
            "regression_details": [],
        },
    )

    return TestClient(app_mod.app), bus


def test_edit_emits_full_narrative(_client_and_bus) -> None:
    client, bus = _client_and_bus

    r = client.post(
        "/edit",
        data={
            "prompt": "How many time zones does France have?",
            "expected": "12",
            "wrong": "one",
            "layers": [12, 16],
            "gate_bias": 1.0,
            "seed": 42,
            "thinking_mode": "on",
            "training_recipe": "thinking_scaffold",
        },
    )
    assert r.status_code == 200

    types = [e["event_type"] for e in bus.replay()]

    # Lifecycle brackets
    assert types[0] == "run_started"
    assert types[-1] == "run_completed"
    # Step boundaries for the four expected phases
    step_started = [
        e for e in bus.replay() if e["event_type"] == "step_started"
    ]
    assert [e["step"] for e in step_started] == [
        "baseline_probe",
        "train",
        "push",
        "verify",
    ]
    # Payload events
    assert "layers_selected" in types
    assert "diagnosis_emitted" in types
    assert "spoke_pushed" in types
    assert "verify_result" in types

    # User-sourced layer selection
    sel = [e for e in bus.replay() if e["event_type"] == "layers_selected"][0]
    assert sel["source"] == "user"
    assert sel["layers"] == [12, 16]


def test_edit_unregisters_active_run(_client_and_bus) -> None:
    import splice.app as app_mod

    client, _bus = _client_and_bus
    client.post(
        "/edit",
        data={
            "prompt": "Q",
            "expected": "a",
            "wrong": "b",
            "layers": [12],
            "gate_bias": 1.0,
            "seed": 42,
            "thinking_mode": "on",
            "training_recipe": "thinking_scaffold",
        },
    )
    assert len(app_mod.ACTIVE_RUNS) == 0


def test_edit_emits_run_aborted_on_exception(
    monkeypatch: pytest.MonkeyPatch, _client_and_bus
) -> None:
    client, bus = _client_and_bus

    import splice.app as app_mod

    async def raising_worker(config, timeout_s=600):
        raise RuntimeError("hf_worker died")

    monkeypatch.setattr(app_mod, "_hf_worker", raising_worker)

    r = client.post(
        "/edit",
        data={
            "prompt": "Q",
            "expected": "a",
            "wrong": "b",
            "layers": [12],
            "gate_bias": 1.0,
            "seed": 42,
            "thinking_mode": "on",
            "training_recipe": "thinking_scaffold",
        },
    )
    assert r.status_code == 200  # handler catches, renders _edit_result with error

    types = [e["event_type"] for e in bus.replay()]
    assert "run_aborted" in types
    assert types[-1] == "run_completed"  # finally block still emits completion
    aborted = [e for e in bus.replay() if e["event_type"] == "run_aborted"]
    assert "hf_worker died" in aborted[0]["reason"]
