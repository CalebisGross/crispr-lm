"""Ablation probe routes in splice/app.py (Feature #4 Phase D).

Covers start/stop toggles, status rendering, the /baseline side-effect
dispatch, and that layer discovery is called once on ``/ablation/start``
with the result snapshotted for subsequent probes.

Does NOT hit a real daemon — the :class:`AblationProber` singleton and
the ``get_non_zero_gate_bias_layers`` HTTP helper are stubbed.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from crispr_lm.events import EventBus
from crispr_lm.monitor import AblationProber, AblationResult, Watchlist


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
    app_mod.ABLATION_STATUS.update({
        "enabled": False,
        "sample_rate": 50,
        "n_variants": 3,
        "k_threshold": 2,
        "ablate_layers": [],
        "sampled": 0,
        "emitted": 0,
        "last_reason": "",
        "last_emitted_at": 0.0,
    })
    monkeypatch.setattr(app_mod, "_ABLATION_PROBER", None)

    # Default: layer discovery returns a fixed non-empty set so /ablation/start
    # successfully enables. Individual tests override this.
    monkeypatch.setattr(
        app_mod,
        "get_non_zero_gate_bias_layers",
        lambda *a, **kw: [8, 12, 16],
    )

    return TestClient(app_mod.app)


# ── rendering ───────────────────────────────────────────────────────────


def test_ablation_status_starts_idle(_client: TestClient) -> None:
    r = _client.get("/partial/ablation/status")
    assert r.status_code == 200
    assert "idle" in r.text.lower()
    assert "start probe" in r.text.lower()


def test_ablation_start_renders_running_with_layers(_client: TestClient) -> None:
    r = _client.post(
        "/ablation/start",
        data={"sample_rate": 10, "n_variants": 5, "k_threshold": 3},
    )
    assert r.status_code == 200
    assert "probing" in r.text.lower()
    assert "stop probe" in r.text.lower()
    # Shows knobs + snapshotted layers.
    assert "1/10" in r.text
    assert "3-of-5" in r.text
    assert "8,12,16" in r.text


def test_ablation_start_with_no_layers_stays_idle(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    """If the daemon has no non-zero gate biases, the probe refuses to
    start — there's nothing to ablate, so the probe would always agree."""
    import splice.app as app_mod

    monkeypatch.setattr(
        app_mod, "get_non_zero_gate_bias_layers", lambda *a, **kw: []
    )
    r = _client.post("/ablation/start", data={})
    assert r.status_code == 200
    assert "idle" in r.text.lower()
    assert app_mod.ABLATION_STATUS["enabled"] is False
    assert app_mod.ABLATION_STATUS["last_reason"] == "no-active-spoke-layers"


def test_ablation_start_swallows_discovery_error(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    """Daemon unavailable at start time must not 500 — returns idle card."""
    import splice.app as app_mod

    def _boom(*a, **kw):
        raise ConnectionError("daemon down")

    monkeypatch.setattr(app_mod, "get_non_zero_gate_bias_layers", _boom)
    r = _client.post("/ablation/start", data={})
    assert r.status_code == 200
    assert "idle" in r.text.lower()
    assert app_mod.ABLATION_STATUS["enabled"] is False


def test_ablation_stop_returns_idle(_client: TestClient) -> None:
    _client.post("/ablation/start", data={})
    r = _client.post("/ablation/stop")
    assert r.status_code == 200
    assert "idle" in r.text.lower()


def test_ablation_start_clamps_k_below_m(_client: TestClient) -> None:
    """``k_threshold`` can't exceed ``n_variants`` — would dead-lock the
    voter — so the server clamps."""
    import splice.app as app_mod

    _client.post(
        "/ablation/start",
        data={"sample_rate": 10, "n_variants": 3, "k_threshold": 10},
    )
    assert app_mod.ABLATION_STATUS["k_threshold"] == 3


# ── dispatch path ───────────────────────────────────────────────────────


def test_dispatch_skipped_when_disabled(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    ran = {"n": 0}

    def _stub(prompt: str) -> None:
        ran["n"] += 1

    monkeypatch.setattr(app_mod, "_run_ablation_probe_sync", _stub)

    app_mod._maybe_dispatch_ablation_probe("Q")
    assert ran["n"] == 0


def test_dispatch_runs_probe_when_enabled(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import asyncio

    import splice.app as app_mod

    _client.post(
        "/ablation/start",
        data={"sample_rate": 1, "n_variants": 3, "k_threshold": 2},
    )

    ran = {"args": None}

    def _stub(prompt: str) -> None:
        ran["args"] = prompt

    monkeypatch.setattr(app_mod, "_run_ablation_probe_sync", _stub)

    async def _driver() -> None:
        app_mod._maybe_dispatch_ablation_probe("Q1")
        await asyncio.sleep(0.05)

    asyncio.run(_driver())
    assert ran["args"] == "Q1"


def test_status_counters_advance_after_probe(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    fake = MagicMock(spec=AblationProber)
    fake.maybe_probe.return_value = AblationResult(
        sampled=True,
        probed=True,
        emitted=True,
        reason="emitted",
        n_variants_checked=3,
        n_variants_disagreed=3,
        ablated_layers=[8, 12],
    )
    monkeypatch.setattr(app_mod, "_get_ablation_prober", lambda: fake)

    app_mod._run_ablation_probe_sync("Q1")

    assert app_mod.ABLATION_STATUS["sampled"] == 1
    assert app_mod.ABLATION_STATUS["emitted"] == 1
    assert app_mod.ABLATION_STATUS["last_reason"] == "emitted"


def test_status_counters_record_not_sampled(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    fake = MagicMock(spec=AblationProber)
    fake.maybe_probe.return_value = AblationResult(
        sampled=False, reason="not-sampled"
    )
    monkeypatch.setattr(app_mod, "_get_ablation_prober", lambda: fake)

    app_mod._run_ablation_probe_sync("Q1")

    assert app_mod.ABLATION_STATUS["sampled"] == 0
    assert app_mod.ABLATION_STATUS["emitted"] == 0
    assert app_mod.ABLATION_STATUS["last_reason"] == "not-sampled"


def test_probe_exception_recorded_in_last_reason(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    import splice.app as app_mod

    def _raise():
        raise RuntimeError("daemon socket closed")

    monkeypatch.setattr(app_mod, "_get_ablation_prober", _raise)

    app_mod._run_ablation_probe_sync("Q")
    assert "daemon socket closed" in app_mod.ABLATION_STATUS["last_reason"]


def test_run_with_no_layers_short_circuits(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    """If the singleton factory returns None (no layers), the sync worker
    records the reason without touching the daemon."""
    import splice.app as app_mod

    monkeypatch.setattr(app_mod, "_get_ablation_prober", lambda: None)

    app_mod._run_ablation_probe_sync("Q")
    assert app_mod.ABLATION_STATUS["last_reason"] == "no-active-spoke-layers"
    assert app_mod.ABLATION_STATUS["sampled"] == 0


def test_restart_resets_singleton(
    monkeypatch: pytest.MonkeyPatch, _client: TestClient
) -> None:
    """Editing knobs via /ablation/start must rebuild the prober so the
    new sample rate / voting params / layer snapshot take effect."""
    import splice.app as app_mod

    sentinel = object()
    monkeypatch.setattr(app_mod, "_ABLATION_PROBER", sentinel)

    _client.post(
        "/ablation/start",
        data={"sample_rate": 5, "n_variants": 5, "k_threshold": 2},
    )
    assert app_mod._ABLATION_PROBER is None
    assert app_mod.ABLATION_STATUS["sample_rate"] == 5
    assert app_mod.ABLATION_STATUS["n_variants"] == 5
    assert app_mod.ABLATION_STATUS["k_threshold"] == 2
    assert app_mod.ABLATION_STATUS["ablate_layers"] == [8, 12, 16]
