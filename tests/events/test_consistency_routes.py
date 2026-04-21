"""Consistency probe routes in splice/app.py.

Covers the GUI start/stop toggles, the rendered status card, the /baseline
side-effect dispatch to the probe (fire-and-forget), and that disabling the
probe really stops future dispatches.

Does NOT exercise a real daemon or a real encoder — the :class:`ConsistencyProber`
singleton is replaced with a stubbed one per test so these are fast unit tests.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from crispr_lm.events import EventBus
from crispr_lm.monitor import ConsistencyProber, ProbeResult, Watchlist


@pytest.fixture
def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    monkeypatch.setattr(app_mod, "WATCHLIST", wl)
    app_mod.MONITOR_STATUS.update({
        "running": False,
        "interval_s": 60,
        "last_sweep_at": 0.0,
        "last_summary": {"checked": 0, "skipped": 0, "triggered": [], "errors": {}},
        "task": None,
    })
    app_mod.CONSISTENCY_STATUS.update({
        "enabled": False,
        "sample_rate": 20,
        "similarity_threshold": 0.75,
        "max_tokens": 20,
        "sampled": 0,
        "emitted": 0,
        "last_reason": "",
        "last_emitted_at": 0.0,
    })
    # Drop any cached singleton from a prior test.
    monkeypatch.setattr(app_mod, "_CONSISTENCY_PROBER", None)

    return TestClient(app_mod.app)


# ── rendering ───────────────────────────────────────────────────────────


def test_consistency_status_starts_idle(_client: TestClient) -> None:
    r = _client.get("/partial/consistency/status")
    assert r.status_code == 200
    assert "idle" in r.text.lower()
    assert "start probe" in r.text.lower()


def test_consistency_start_renders_running(_client: TestClient) -> None:
    r = _client.post(
        "/consistency/start",
        data={"sample_rate": 10, "similarity_threshold": 0.80},
    )
    assert r.status_code == 200
    assert "probing" in r.text.lower()
    assert "stop probe" in r.text.lower()
    # Shows the knobs the user selected.
    assert "1/10" in r.text
    assert "0.80" in r.text


def test_consistency_stop_returns_idle(_client: TestClient) -> None:
    _client.post(
        "/consistency/start",
        data={"sample_rate": 20, "similarity_threshold": 0.75},
    )
    r = _client.post("/consistency/stop")
    assert r.status_code == 200
    assert "idle" in r.text.lower()


# ── dispatch path ───────────────────────────────────────────────────────


def test_dispatch_skipped_when_disabled(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    ran = {"n": 0}

    def _stub(prompt: str, answer: str) -> None:
        ran["n"] += 1

    monkeypatch.setattr(app_mod, "_run_consistency_probe_sync", _stub)

    app_mod._maybe_dispatch_consistency_probe("Q", "A")
    assert ran["n"] == 0  # not scheduled


def test_dispatch_runs_probe_when_enabled(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import asyncio

    import splice.app as app_mod

    # Enable via API so state + lock semantics match production.
    _client.post(
        "/consistency/start",
        data={"sample_rate": 1, "similarity_threshold": 0.75},
    )

    ran = {"args": None}

    def _stub(prompt: str, answer: str) -> None:
        ran["args"] = (prompt, answer)

    monkeypatch.setattr(app_mod, "_run_consistency_probe_sync", _stub)

    async def _driver() -> None:
        app_mod._maybe_dispatch_consistency_probe("Q1", "A1")
        # Yield until the scheduled to_thread task finishes.
        await asyncio.sleep(0.05)

    asyncio.run(_driver())
    assert ran["args"] == ("Q1", "A1")


def test_status_counters_advance_after_probe(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    # Stub the singleton so _run_consistency_probe_sync hits a fake prober.
    fake = MagicMock(spec=ConsistencyProber)
    fake.maybe_probe.return_value = ProbeResult(
        sampled=True,
        probed=True,
        emitted=True,
        reason="emitted",
        similarity=0.42,
        prompt_b="Q2",
        answer_b="B",
    )
    monkeypatch.setattr(app_mod, "_get_consistency_prober", lambda: fake)

    app_mod._run_consistency_probe_sync("Q1", "A1")

    assert app_mod.CONSISTENCY_STATUS["sampled"] == 1
    assert app_mod.CONSISTENCY_STATUS["emitted"] == 1
    assert app_mod.CONSISTENCY_STATUS["last_reason"] == "emitted"


def test_status_counters_record_non_sampled(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    fake = MagicMock(spec=ConsistencyProber)
    fake.maybe_probe.return_value = ProbeResult(
        sampled=False, reason="not-sampled"
    )
    monkeypatch.setattr(app_mod, "_get_consistency_prober", lambda: fake)

    app_mod._run_consistency_probe_sync("Q1", "A1")

    assert app_mod.CONSISTENCY_STATUS["sampled"] == 0
    assert app_mod.CONSISTENCY_STATUS["emitted"] == 0
    assert app_mod.CONSISTENCY_STATUS["last_reason"] == "not-sampled"


def test_probe_exception_recorded_in_last_reason(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    def _raise() -> ConsistencyProber:
        raise RuntimeError("encoder unavailable")

    monkeypatch.setattr(app_mod, "_get_consistency_prober", _raise)

    app_mod._run_consistency_probe_sync("Q", "A")
    assert "encoder unavailable" in app_mod.CONSISTENCY_STATUS["last_reason"]


def test_restart_resets_singleton(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    """Changing knobs via /consistency/start must rebuild the prober."""
    import splice.app as app_mod

    sentinel = object()
    monkeypatch.setattr(app_mod, "_CONSISTENCY_PROBER", sentinel)

    _client.post(
        "/consistency/start",
        data={"sample_rate": 5, "similarity_threshold": 0.70},
    )
    assert app_mod._CONSISTENCY_PROBER is None  # invalidated, will lazy-build
    assert app_mod.CONSISTENCY_STATUS["sample_rate"] == 5
    assert app_mod.CONSISTENCY_STATUS["similarity_threshold"] == pytest.approx(0.70)


def test_start_persists_max_tokens(_client: TestClient) -> None:
    """``max_tokens`` from the start form is stored in CONSISTENCY_STATUS
    and surfaced in the rendered card so operators know the cap in force."""
    import splice.app as app_mod

    r = _client.post(
        "/consistency/start",
        data={"sample_rate": 20, "similarity_threshold": 0.75, "max_tokens": 16},
    )
    assert r.status_code == 200
    assert app_mod.CONSISTENCY_STATUS["max_tokens"] == 16
    assert "≤16t" in r.text


def test_start_defaults_max_tokens_to_20(_client: TestClient) -> None:
    """Omitting ``max_tokens`` must fall through to the handoff's 20-token
    cap, not revert to the daemon's 400-token default."""
    import splice.app as app_mod

    _client.post(
        "/consistency/start",
        data={"sample_rate": 20, "similarity_threshold": 0.75},
    )
    assert app_mod.CONSISTENCY_STATUS["max_tokens"] == 20
