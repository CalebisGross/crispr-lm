"""SSE + replay + abort routes in splice/app.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crispr_lm.events import EventBus, RunStarted, StepContext, StepStarted, TrainStep


@pytest.fixture
def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    """Build a TestClient with a fresh, isolated EventBus per test."""
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    # ACTIVE_RUNS is a module-level dict; clear it per test.
    app_mod.ACTIVE_RUNS.clear()
    return TestClient(app_mod.app)


def test_events_replay_returns_rendered_rows(_client: TestClient) -> None:
    import splice.app as app_mod

    app_mod.EVENT_BUS.emit(RunStarted(run_id="abc", mode="observe"))
    app_mod.EVENT_BUS.emit(StepStarted(run_id="abc", step="diagnose"))

    r = _client.get("/events/replay")
    assert r.status_code == 200
    body = r.text
    # Each event renders to a row with its data-event-type attribute.
    assert 'data-event-type="run_started"' in body
    assert 'data-event-type="step_started"' in body
    assert "RUN STARTED" in body  # from _run_started.html
    assert "step: diagnose" in body


def test_events_replay_filters_by_run_id(_client: TestClient) -> None:
    import splice.app as app_mod

    app_mod.EVENT_BUS.emit(RunStarted(run_id="r1", mode="observe"))
    app_mod.EVENT_BUS.emit(RunStarted(run_id="r2", mode="policy"))

    r = _client.get("/events/replay", params={"run_id": "r1"})
    body = r.text
    assert 'data-run-id="r1"' in body
    assert 'data-run-id="r2"' not in body


def test_events_replay_json(_client: TestClient) -> None:
    import splice.app as app_mod

    app_mod.EVENT_BUS.emit(RunStarted(run_id="abc"))
    app_mod.EVENT_BUS.emit(TrainStep(run_id="abc", step_index=0, loss=1.5))

    r = _client.get("/events/replay.json")
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == 2
    types = [e["event_type"] for e in data["events"]]
    assert types == ["run_started", "train_step"]


def test_events_stream_route_is_registered() -> None:
    """The SSE endpoint is registered with the right path and method.

    Full bytes-level streaming verification needs a real uvicorn server —
    httpx.ASGITransport buffers streaming responses in a way that deadlocks.
    Subscribe-and-deliver is covered by tests/events/test_bus.py, and the
    per-event render path by ``test_events_replay_returns_rendered_rows``
    above, so a route-existence check here is sufficient to seal the slice.
    """
    import splice.app as app_mod

    routes = [(r.path, r.methods) for r in app_mod.app.routes if hasattr(r, "methods")]
    assert ("/events/stream", {"GET"}) in routes
    assert ("/events/replay", {"GET"}) in routes
    assert ("/events/replay.json", {"GET"}) in routes
    assert ("/runs/{run_id}/abort", {"POST"}) in routes


def test_abort_route_missing_run_returns_404(_client: TestClient) -> None:
    r = _client.post("/runs/nosuchid/abort", data={"reason": "test"})
    assert r.status_code == 404


def test_abort_route_sets_context_abort_flag(_client: TestClient) -> None:
    import splice.app as app_mod

    # A running loop is needed for the abort signal mechanism, though we
    # only verify the flag is flipped and the RunAborted event is emitted.
    bus = app_mod.EVENT_BUS
    ctx = StepContext(run_id="live1", bus=bus)
    app_mod._register_active_run(ctx)

    r = _client.post("/runs/live1/abort", data={"reason": "stop it"})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert ctx.abort_event.is_set()

    events = bus.replay()
    aborted = [e for e in events if e["event_type"] == "run_aborted"]
    assert len(aborted) == 1
    assert aborted[0]["reason"] == "stop it"


def test_abort_route_idempotent(_client: TestClient) -> None:
    """Aborting the same run twice should not double-emit RunAborted."""
    import splice.app as app_mod

    bus = app_mod.EVENT_BUS
    ctx = StepContext(run_id="idem", bus=bus)
    app_mod._register_active_run(ctx)

    _client.post("/runs/idem/abort", data={"reason": "first"})
    _client.post("/runs/idem/abort", data={"reason": "second"})

    aborted = [e for e in bus.replay() if e["event_type"] == "run_aborted"]
    assert len(aborted) == 1
