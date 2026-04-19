"""HITL approval mechanism: on_halt callback + /approve + /reject routes.

Two layers of coverage:
  1. Unit: StepContext.evaluate_gate calls on_halt and respects its
     "approve" vs "reject" return value.
  2. Route: POST /approve/{seq} and /reject/{seq} unblock a thread waiting
     on wait_for_approval, emit HumanDecision, and return HTMX-friendly
     HTML when the client sets HX-Request.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from crispr_lm import pipeline as pl
from crispr_lm.events import EventBus, StepContext
from crispr_lm.policy import PolicyEngine


def _write_policy(tmp_path: Path) -> Path:
    import yaml

    path = tmp_path / "policy.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "version": "testv1",
                "g1_diagnose": {
                    "min_confidence": 0.5,
                    "min_router_margin": 0.02,
                },
                "g2_lens": {
                    "allow_sources": ["lens", "cache", "user"],
                    "peak_layer_min": 0,
                    "peak_layer_max": 34,
                },
                "g3_push": {
                    "dw_frobenius_max": 0.15,
                    "novelty_max": 0.40,
                    "cache_hit_skip_checks": True,
                },
            }
        )
    )
    return path


@pytest.fixture
def _stub_pipeline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(pl, "RESULTS_DIR", tmp_path)

    fake_daemon = MagicMock(spec=pl.Daemon)
    fake_daemon.url = "http://fake"
    fake_daemon.is_ready.return_value = False
    fake_daemon.get_gate_biases.return_value = {i: 0.0 for i in range(35)}
    monkeypatch.setattr(pl, "Daemon", lambda url: fake_daemon)

    def fake_diagnose(prompt, expected, wrong, n_layers=35):
        return {
            "diagnosis": {
                "failure_type": "factual_hallucination",
                "confidence": 0.2,  # intentionally low to trigger G1 halt
                "recommended_edit": "spoke_training",
                "escalation_chain": [],
                "reasoning": "weak",
                "target_layers": [8],
            },
            "target_layers": [8],
            "recommended_edit": "spoke_training",
            "cached_gate_biases": {8: 1.0},  # cache hit so run can complete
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


# ── Unit: on_halt callback ───────────────────────────────────────────────


def test_on_halt_approve_lets_the_run_proceed(
    _stub_pipeline, tmp_path: Path
) -> None:
    """Low confidence halts G1; on_halt returns 'approve'; run completes."""
    policy = PolicyEngine.from_yaml(_write_policy(tmp_path))
    bus = EventBus(log_path=tmp_path / "events.jsonl")

    calls: list[tuple[str, int, dict]] = []

    def on_halt(gate: str, seq: int, preview: dict) -> str:
        calls.append((gate, seq, preview))
        return "approve"

    ctx = StepContext(mode="policy", bus=bus, policy=policy, on_halt=on_halt)
    out = pl.fix_autonomous(prompt="Q?", expected="a", wrong="b", ctx=ctx)

    # Run completed despite the halt.
    assert out["result"]["defect_fixed"] is True
    # on_halt was invoked for G1 (the halting gate).
    assert len(calls) == 1
    assert calls[0][0] == "g1_diagnose"
    assert "failure_type" in calls[0][2]

    # Both a GateEvaluated(halt) and a HumanDecision(approve)-style flow
    # aren't auto-emitted by evaluate_gate; the approve path emits only
    # the ApprovalRequested (for the GUI) and then proceeds.
    events = bus.replay()
    gates = [e for e in events if e["event_type"] == "gate_evaluated"]
    assert gates[0]["action"] == "halt_for_human"
    approvals = [e for e in events if e["event_type"] == "approval_requested"]
    assert len(approvals) == 1


def test_on_halt_reject_aborts_the_run(
    _stub_pipeline, tmp_path: Path
) -> None:
    policy = PolicyEngine.from_yaml(_write_policy(tmp_path))
    bus = EventBus(log_path=tmp_path / "events.jsonl")

    ctx = StepContext(
        mode="policy",
        bus=bus,
        policy=policy,
        on_halt=lambda g, s, p: "reject",
    )
    with pytest.raises(Exception):  # PipelineAborted
        pl.fix_autonomous(prompt="Q?", expected="a", wrong="b", ctx=ctx)

    aborted = [e for e in bus.replay() if e["event_type"] == "run_aborted"]
    assert len(aborted) == 1
    assert "rejected" in aborted[0]["reason"].lower()


# ── Route: /approve + /reject ────────────────────────────────────────────


@pytest.fixture
def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    app_mod.ACTIVE_RUNS.clear()
    app_mod.PENDING_APPROVALS.clear()
    return TestClient(app_mod.app)


def test_approve_route_missing_seq_404(_client: TestClient) -> None:
    r = _client.post("/approve/99999", data={"reason": "x"})
    assert r.status_code == 404


def test_approve_route_unblocks_waiter_and_emits_human_decision(
    _client: TestClient,
) -> None:
    """A thread waiting on _wait_for_approval gets released when the route
    is hit. The HumanDecision event is emitted with the gate name."""
    import splice.app as app_mod

    # Pre-emit an ApprovalRequested so the seq exists for run_id lookup.
    from crispr_lm.events import ApprovalRequested

    seq = app_mod.EVENT_BUS.emit(
        ApprovalRequested(run_id="rrun", gate="g3_push", policy_version="v1")
    )

    result_slot: dict[str, str] = {}

    def waiter() -> None:
        result_slot["decision"] = app_mod._wait_for_approval(
            gate="g3_push", approval_seq=seq, preview={"target_layers": [8]}
        )

    t = threading.Thread(target=waiter, daemon=True)
    t.start()

    # Give the waiter time to register in PENDING_APPROVALS.
    time.sleep(0.05)
    with app_mod._PENDING_LOCK:
        assert seq in app_mod.PENDING_APPROVALS

    r = _client.post(f"/approve/{seq}", data={"reason": "looks ok"})
    assert r.status_code == 200
    assert r.json()["decision"] == "approve"

    t.join(timeout=2.0)
    assert result_slot.get("decision") == "approve"

    # HumanDecision event emitted
    humans = [
        e for e in app_mod.EVENT_BUS.replay() if e["event_type"] == "human_decision"
    ]
    assert len(humans) == 1
    assert humans[0]["decision"] == "approve"
    assert humans[0]["run_id"] == "rrun"


def test_reject_route_unblocks_waiter_with_reject(_client: TestClient) -> None:
    import splice.app as app_mod
    from crispr_lm.events import ApprovalRequested

    seq = app_mod.EVENT_BUS.emit(
        ApprovalRequested(run_id="rrr", gate="g1_diagnose", policy_version="v1")
    )
    result_slot: dict[str, str] = {}

    def waiter() -> None:
        result_slot["decision"] = app_mod._wait_for_approval(
            gate="g1_diagnose", approval_seq=seq, preview={}
        )

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    time.sleep(0.05)

    r = _client.post(f"/reject/{seq}", data={"reason": "nope"})
    assert r.status_code == 200
    assert r.json()["decision"] == "reject"

    t.join(timeout=2.0)
    assert result_slot.get("decision") == "reject"


def test_approve_returns_html_fragment_for_htmx_clients(
    _client: TestClient,
) -> None:
    """HX-Request header → HTML fragment for inline swap, else JSON body."""
    import splice.app as app_mod
    from crispr_lm.events import ApprovalRequested

    seq = app_mod.EVENT_BUS.emit(
        ApprovalRequested(run_id="hr", gate="g2_lens", policy_version="v1")
    )

    result_slot: dict[str, str] = {}

    def waiter() -> None:
        result_slot["decision"] = app_mod._wait_for_approval(
            gate="g2_lens", approval_seq=seq, preview={}
        )

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    time.sleep(0.05)

    r = _client.post(
        f"/approve/{seq}",
        data={"reason": "ok"},
        headers={"HX-Request": "true"},
    )
    assert r.status_code == 200
    # HTML fragment, not JSON
    assert "APPROVED" in r.text
    assert "g2_lens" in r.text
    assert r.text.startswith("<div")

    t.join(timeout=2.0)
    assert result_slot.get("decision") == "approve"


def test_list_approvals_returns_pending_entries(_client: TestClient) -> None:
    import splice.app as app_mod
    from crispr_lm.events import ApprovalRequested

    seq = app_mod.EVENT_BUS.emit(
        ApprovalRequested(run_id="lp", gate="g1_diagnose", policy_version="v1")
    )

    def waiter() -> None:
        app_mod._wait_for_approval(
            gate="g1_diagnose",
            approval_seq=seq,
            preview={"target_layers": [8, 12]},
        )

    t = threading.Thread(target=waiter, daemon=True)
    t.start()
    time.sleep(0.05)

    r = _client.get("/approvals")
    assert r.status_code == 200
    data = r.json()
    assert data["count"] == 1
    assert data["pending"][0]["seq"] == seq
    assert data["pending"][0]["gate"] == "g1_diagnose"
    assert data["pending"][0]["preview"]["target_layers"] == [8, 12]

    # Clean up: resolve the approval so the waiter thread exits.
    _client.post(f"/reject/{seq}", data={"reason": "cleanup"})
    t.join(timeout=2.0)
