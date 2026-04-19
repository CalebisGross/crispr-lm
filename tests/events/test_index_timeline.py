"""Index page includes the live timeline section."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from crispr_lm.events import EventBus


@pytest.fixture
def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    return TestClient(app_mod.app)


def test_index_renders_with_timeline(_client: TestClient) -> None:
    r = _client.get("/")
    assert r.status_code == 200
    body = r.text
    # Existing sections still present
    assert "SPLICE" in body
    assert "Gate biases" in body
    # New timeline section and its hooks
    assert 'id="timeline-rows"' in body
    assert 'id="timeline-status"' in body
    assert "/events/replay" in body
    assert "/events/stream" in body
    assert "EventSource" in body  # the live-connect script is inline


def test_timeline_hydrates_with_existing_events(_client: TestClient) -> None:
    import splice.app as app_mod
    from crispr_lm.events import RunStarted

    app_mod.EVENT_BUS.emit(RunStarted(run_id="hydrate", mode="observe"))

    r = _client.get("/events/replay")
    assert r.status_code == 200
    assert 'data-run-id="hydrate"' in r.text
