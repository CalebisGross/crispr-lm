"""Feature #1: thumbs-down triage flow. Feature #2: low-confidence badge."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from crispr_lm.events import EventBus
from crispr_lm.monitor import Watchlist


@pytest.fixture
def _client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    import splice.app as app_mod

    bus = EventBus(log_path=tmp_path / "events.jsonl")
    monkeypatch.setattr(app_mod, "EVENT_BUS", bus)
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    monkeypatch.setattr(app_mod, "WATCHLIST", wl)
    return TestClient(app_mod.app)


# ── Feature #1: triage flow ─────────────────────────────────────────────


def test_triage_open_returns_inline_form_prefilled(_client: TestClient) -> None:
    r = _client.post(
        "/watchlist/triage",
        data={"prompt": "Q?", "observed": "daemon made this up"},
    )
    assert r.status_code == 200
    body = r.text
    # Prompt + observed stored in hidden inputs for the confirm step.
    assert 'name="prompt"' in body
    assert "Q?" in body
    assert 'name="wrong"' in body
    assert "daemon made this up" in body
    # The form points the confirm POST at /watchlist/triage/confirm.
    assert 'hx-post="/watchlist/triage/confirm"' in body


def test_triage_confirm_adds_to_watchlist(_client: TestClient) -> None:
    import splice.app as app_mod

    r = _client.post(
        "/watchlist/triage/confirm",
        data={
            "prompt": "How many hearts does an octopus have?",
            "wrong": "one",
            "expected": "three",
        },
    )
    assert r.status_code == 200
    assert "added to watchlist" in r.text.lower()

    entries = app_mod.WATCHLIST.list_all()
    assert len(entries) == 1
    e = entries[0]
    assert e.prompt == "How many hearts does an octopus have?"
    assert e.expected == "three"
    assert e.wrong == "one"
    assert e.category == "triage"


def test_triage_confirm_idempotent(_client: TestClient) -> None:
    import splice.app as app_mod

    for _ in range(2):
        _client.post(
            "/watchlist/triage/confirm",
            data={"prompt": "Q?", "wrong": "B", "expected": "A"},
        )
    assert len(app_mod.WATCHLIST.list_all()) == 1


def test_triage_escapes_html_in_prefill(_client: TestClient) -> None:
    """Hostile daemon output must not break the prefilled form attributes."""
    r = _client.post(
        "/watchlist/triage",
        data={
            "prompt": 'Q "big" >tiny<',
            "observed": '</form><script>alert(1)</script>',
        },
    )
    body = r.text
    # The escaped characters must appear, not the raw ones.
    assert "&quot;" in body
    assert "&lt;" in body
    # Script tag is not live HTML
    assert "<script>alert(1)</script>" not in body


# ── Feature #2: low-confidence badge ────────────────────────────────────


def test_baseline_renders_low_confidence_badge_when_mean_prob_low(
    _client: TestClient,
) -> None:
    # Mock the daemon complete() helper so we can inject a low mean_prob.
    fake = {
        "content": "probably wrong answer",
        "elapsed_ms": 42,
        "tokens_used": 5,
        "mean_prob": 0.12,
    }
    with patch("splice.app.complete", return_value=fake):
        r = _client.post(
            "/baseline",
            data={
                "prompt": "trick question",
                "expected": "",
                "wrong": "",
                "thinking_mode": "off",
            },
        )
    assert r.status_code == 200
    body = r.text
    assert "LOW CONFIDENCE" in body
    assert "meanP 0.120" in body


def test_baseline_renders_normal_badge_when_mean_prob_high(
    _client: TestClient,
) -> None:
    fake = {
        "content": "confident answer",
        "elapsed_ms": 42,
        "tokens_used": 5,
        "mean_prob": 0.85,
    }
    with patch("splice.app.complete", return_value=fake):
        r = _client.post(
            "/baseline",
            data={
                "prompt": "easy question",
                "expected": "",
                "wrong": "",
                "thinking_mode": "off",
            },
        )
    body = r.text
    # High confidence → no "LOW CONFIDENCE" badge, just the meanP readout.
    assert "LOW CONFIDENCE" not in body
    assert "meanP 0.850" in body


def test_baseline_result_includes_flag_button(_client: TestClient) -> None:
    fake = {
        "content": "some answer",
        "elapsed_ms": 42,
        "tokens_used": 5,
        "mean_prob": 0.5,
    }
    with patch("splice.app.complete", return_value=fake):
        r = _client.post(
            "/baseline",
            data={
                "prompt": "any question",
                "expected": "",
                "wrong": "",
                "thinking_mode": "off",
            },
        )
    body = r.text
    # The flag-wrong button targets /watchlist/triage and carries the answer.
    assert "👎 flag wrong" in body
    assert 'hx-post="/watchlist/triage"' in body
    assert "some answer" in body
