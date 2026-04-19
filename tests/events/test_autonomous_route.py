"""POST /run/autonomous launches a background fix_autonomous and returns fast.

Stubs the expensive bits the same way the other pipeline tests do; the
route itself is what we're exercising here.
"""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from crispr_lm import pipeline as pl
from crispr_lm.events import EventBus


@pytest.fixture
def _client_with_stubs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    app_mod.ACTIVE_RUNS.clear()
    app_mod.PENDING_APPROVALS.clear()

    monkeypatch.setattr(pl, "RESULTS_DIR", tmp_path)

    fake_daemon = MagicMock(spec=pl.Daemon)
    fake_daemon.is_ready.return_value = False
    fake_daemon.get_gate_biases.return_value = {i: 0.0 for i in range(35)}
    monkeypatch.setattr(pl, "Daemon", lambda url: fake_daemon)

    def fake_diagnose(prompt, expected, wrong, n_layers=35):
        return {
            "diagnosis": {
                "failure_type": "factual_hallucination",
                "confidence": 0.9,
                "recommended_edit": "spoke_training",
                "escalation_chain": [],
                "reasoning": "",
                "target_layers": [8],
            },
            "target_layers": [8],
            "recommended_edit": "spoke_training",
            "cached_gate_biases": {8: 1.0},  # cache hit → G3 auto-proceeds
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
            "answer": "ok.",
            "regression_ok": 4,
            "regression_total": 4,
            "regression_details": [],
        },
    )
    monkeypatch.setattr(pl, "register_layer_result", lambda **kw: None)

    return TestClient(app_mod.app), bus


def test_autonomous_route_returns_run_id_and_launches_worker(
    _client_with_stubs,
) -> None:
    client, bus = _client_with_stubs

    r = client.post(
        "/run/autonomous",
        data={
            "prompt": "Q?",
            "expected": "a",
            "wrong": "b",
            "mode": "observe",  # observe never halts, run completes
            "gate_bias": 1.0,
            "seed": 42,
        },
    )
    assert r.status_code == 200
    assert "launched run" in r.text
    # The fragment carries the run_id as a span.
    assert 'class="text-white"' in r.text

    # Worker is async — poll the event log for run_completed.
    deadline = time.time() + 5.0
    seen_types: set[str] = set()
    while time.time() < deadline:
        seen_types = {e["event_type"] for e in bus.replay()}
        if "run_completed" in seen_types:
            break
        time.sleep(0.05)

    assert "run_started" in seen_types
    assert "run_completed" in seen_types
    # A full autonomous run also emits policy gate evaluations.
    assert "gate_evaluated" in seen_types


def test_autonomous_route_mode_is_clamped_to_valid(_client_with_stubs) -> None:
    client, bus = _client_with_stubs
    r = client.post(
        "/run/autonomous",
        data={
            "prompt": "Q",
            "expected": "a",
            "wrong": "b",
            "mode": "totally-invalid",
            "gate_bias": 1.0,
            "seed": 42,
        },
    )
    assert r.status_code == 200

    # Wait for run_started and check its mode was clamped to "policy".
    deadline = time.time() + 3.0
    started = None
    while time.time() < deadline and started is None:
        for e in bus.replay():
            if e["event_type"] == "run_started":
                started = e
                break
        time.sleep(0.05)
    assert started is not None
    assert started["mode"] == "policy"
