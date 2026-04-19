"""Smoke tests for the live run-progress card integration.

The JS that renders the sparkline is non-critical and hard to unit-test
without a browser. These tests confirm the Python side: the card slot and
the hook into the timeline are wired, and the events that drive the card
render with the data attributes the client JS expects.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crispr_lm.events import (
    EventBus,
    RunCompleted,
    RunStarted,
    StepStarted,
    TrainStep,
)


@pytest.fixture
def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    return TestClient(app_mod.app)


def test_index_includes_progress_slot_and_script(_client: TestClient) -> None:
    r = _client.get("/")
    body = r.text
    assert 'id="run-progress-slot"' in body
    # The progress script exposes SpliceRunProgress.handle the timeline calls.
    assert "SpliceRunProgress" in body
    # Timeline integration: the appendRow function forwards to the hook.
    assert "window.SpliceRunProgress" in body


def test_train_step_event_renders_with_loss_and_index(_client: TestClient) -> None:
    import splice.app as app_mod

    app_mod.EVENT_BUS.emit(TrainStep(run_id="r", step_index=3, loss=0.512, lr=1e-4))

    body = _client.get("/events/replay").text
    assert 'data-step-index="3"' in body
    assert 'data-loss="0.512"' in body
    assert 'data-event-type="train_step"' in body


def test_step_events_carry_step_attribute(_client: TestClient) -> None:
    import splice.app as app_mod

    app_mod.EVENT_BUS.emit(StepStarted(run_id="r", step="train"))
    body = _client.get("/events/replay").text
    assert 'data-step="train"' in body


def test_run_lifecycle_events_render_with_run_id(_client: TestClient) -> None:
    import splice.app as app_mod

    app_mod.EVENT_BUS.emit(RunStarted(run_id="rr", mode="observe"))
    app_mod.EVENT_BUS.emit(TrainStep(run_id="rr", step_index=0, loss=1.0))
    app_mod.EVENT_BUS.emit(
        RunCompleted(
            run_id="rr",
            elapsed_s=1.0,
            defect_fixed=True,
            regression_ok=4,
            regression_total=4,
        )
    )

    body = _client.get("/events/replay").text
    # All three events present with matching run_id
    assert body.count('data-run-id="rr"') == 3
