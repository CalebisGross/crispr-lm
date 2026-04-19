"""Router admin routes — status-card rendering.

The /train/router endpoint itself is exercised manually by clicking the
GUI button; fitting MiniLM in a unit test costs a model download and
pulls in GPU code. These tests cover the state-machine rendering paths.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    import splice.app as app_mod
    from crispr_lm.policy import router as router_mod

    monkeypatch.setattr(router_mod, "DEFAULT_CACHE_PATH", tmp_path / "router.joblib")
    app_mod.ROUTER_STATUS.update({
        "state": "unknown",
        "message": "",
        "started_at": 0.0,
        "finished_at": 0.0,
        "n_defects": 0,
        "artifact_path": "",
    })
    return TestClient(app_mod.app)


def test_status_reports_idle_when_no_artifact(_client: TestClient) -> None:
    r = _client.get("/partial/router/status")
    assert r.status_code == 200
    body = r.text.lower()
    assert "router not trained" in body
    assert 'hx-post="/train/router"' in r.text


def test_status_reports_ready_when_artifact_exists(_client: TestClient) -> None:
    from crispr_lm.policy import router as router_mod

    router_mod.DEFAULT_CACHE_PATH.write_bytes(b"dummy-joblib-bytes")
    r = _client.get("/partial/router/status")
    assert r.status_code == 200
    body = r.text.lower()
    assert "router loaded" in body
    assert "retrain" in body
