"""Monitor: watchlist CRUD + prober sweep behavior."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crispr_lm.events import EventBus
from crispr_lm.monitor import Prober, Watchlist
from crispr_lm.monitor.prober import classify_answer, strip_thinking

# ── Watchlist CRUD ───────────────────────────────────────────────────────


def test_watchlist_add_and_list(tmp_path: Path) -> None:
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    e = wl.add("Q?", "A", "B", category="geography")
    entries = wl.list_all()
    assert len(entries) == 1
    assert entries[0].id == e.id
    assert entries[0].prompt == "Q?"
    assert entries[0].category == "geography"


def test_watchlist_add_is_idempotent(tmp_path: Path) -> None:
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    e1 = wl.add("Q?", "A", "B")
    e2 = wl.add("Q?", "A", "B")
    assert e1.id == e2.id
    assert len(wl.list_all()) == 1


def test_watchlist_remove(tmp_path: Path) -> None:
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    e = wl.add("Q?", "A", "B")
    assert wl.remove(e.id) is True
    assert wl.list_all() == []
    # Removing a nonexistent id is a no-op returning False.
    assert wl.remove("deadbeef0000") is False


def test_watchlist_enable_disable_filter(tmp_path: Path) -> None:
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    e = wl.add("Q?", "A", "B")
    wl.set_enabled(e.id, False)
    assert len(wl.list_all()) == 1
    assert len(wl.list_all(enabled_only=True)) == 0


def test_watchlist_record_check_updates_status(tmp_path: Path) -> None:
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    e = wl.add("Q?", "A", "B")
    wl.record_check(e.id, "wrong", 2)
    fresh = wl.get(e.id)
    assert fresh is not None
    assert fresh.last_status == "wrong"
    assert fresh.consecutive_failures == 2
    assert fresh.last_checked_at is not None


def test_watchlist_persists_across_instances(tmp_path: Path) -> None:
    db = tmp_path / "index.sqlite"
    Watchlist(db_path=db).add("Q1", "a", "b")
    Watchlist(db_path=db).add("Q2", "c", "d")
    assert len(Watchlist(db_path=db).list_all()) == 2


# ── classifier helpers ──────────────────────────────────────────────────


def test_classify_answer_cases() -> None:
    assert classify_answer("The answer is 12.", "12", "one") == "fixed"
    assert classify_answer("The answer is one.", "12", "one") == "wrong"
    assert classify_answer("The answer is 12 or one.", "12", "one") == "mixed"
    assert classify_answer("I am not sure.", "12", "one") == "neither"


def test_strip_thinking_removes_channel_block() -> None:
    raw = "<|channel>thought\nreasoning<channel|>final answer"
    assert strip_thinking(raw) == "final answer"
    assert strip_thinking("plain text") == "plain text"


def test_strip_thinking_drops_channel_name_after_close() -> None:
    """Gemma often emits the channel name + newline after the close tag
    (``<channel|>final\\nANSWER``). The helper strips that header so the
    caller sees the answer directly."""
    assert strip_thinking("<|channel>thought\nX<channel|>final\n1914") == "1914"
    assert (
        strip_thinking("<|channel>thought\nreason<channel|>final\nThe boiling point is 212F.")
        == "The boiling point is 212F."
    )
    # Close tag followed by the answer with no channel name still works.
    assert strip_thinking("<|channel>thought\nX<channel|>Canberra") == "Canberra"


def test_strip_thinking_truncated_open_channel_preserves_content() -> None:
    """Regression guard (2026-04-21): when the daemon's output hit its
    token budget mid-thought and never emitted ``<channel|>``, the old
    helper blanked the answer to ``""`` and made pipeline.py's verify
    path falsely report "NOT FIXED" on successfully-patched defects.
    The fix strips opening markers and returns what the model did produce.
    """
    truncated = "<|channel>thought\nThe answer is 1914 because WWI began then."
    got = strip_thinking(truncated)
    assert "1914" in got
    assert got != ""
    # Header is gone.
    assert "<|channel>" not in got


def test_strip_thinking_handles_direct_final_channel() -> None:
    """Short-cut format: ``<|channel>final\\nANSWER`` with no prior thought
    block. Opening marker stripped, answer returned."""
    assert strip_thinking("<|channel>final\n1914") == "1914"


def test_strip_thinking_handles_empty_and_tagless() -> None:
    assert strip_thinking("") == ""
    assert strip_thinking("   ") == ""
    assert strip_thinking("World War I began in **1914**.") == "World War I began in **1914**."


# ── Prober ──────────────────────────────────────────────────────────────


@pytest.fixture
def _wl_and_bus(tmp_path: Path) -> tuple[Watchlist, EventBus]:
    wl = Watchlist(db_path=tmp_path / "index.sqlite")
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    return wl, bus


def _daemon(answers: dict[str, str]) -> MagicMock:
    """Fake daemon that returns a canned answer per prompt."""
    d = MagicMock()
    d.is_ready.return_value = True

    def _complete(prompt: str, system: str = "", max_tokens: int = 400) -> str:
        return answers.get(prompt, "i do not know")

    d.complete.side_effect = _complete
    return d


def test_prober_skips_when_daemon_not_ready(_wl_and_bus, tmp_path: Path) -> None:
    wl, bus = _wl_and_bus
    wl.add("Q?", "A", "B")
    d = MagicMock()
    d.is_ready.return_value = False
    p = Prober(wl, daemon_factory=lambda: d, bus=bus)

    result = p.sweep()
    assert result.checked == 0
    assert result.triggered == []
    # No MonitorTriggered event
    assert bus.replay() == []


def test_prober_records_fixed_status_and_no_trigger(_wl_and_bus, tmp_path: Path) -> None:
    wl, bus = _wl_and_bus
    e = wl.add("How many hearts does an octopus have?", "three", "one")
    d = _daemon({e.prompt: "The answer is three."})
    p = Prober(wl, daemon_factory=lambda: d, bus=bus)

    r = p.sweep()
    assert r.checked == 1
    assert r.triggered == []

    fresh = wl.get(e.id)
    assert fresh is not None
    assert fresh.last_status == "fixed"
    assert fresh.consecutive_failures == 0
    # No MonitorTriggered
    assert [ev["event_type"] for ev in bus.replay()] == []


def test_prober_triggers_after_threshold_failures(_wl_and_bus, tmp_path: Path) -> None:
    wl, bus = _wl_and_bus
    e = wl.add("How many hearts does an octopus have?", "three", "one")
    # Canned wrong answer on every sweep
    d = _daemon({e.prompt: "The answer is one."})
    p = Prober(wl, daemon_factory=lambda: d, bus=bus)

    for i in range(Prober.TRIGGER_FAILURE_THRESHOLD - 1):
        r = p.sweep()
        assert r.triggered == []  # still below threshold

    r = p.sweep()  # the threshold-crossing sweep
    assert r.triggered == [e.id]

    events = [ev for ev in bus.replay() if ev["event_type"] == "monitor_triggered"]
    assert len(events) == 1
    assert events[0]["watchlist_id"] == e.id
    assert events[0]["consecutive_failures"] == Prober.TRIGGER_FAILURE_THRESHOLD
    assert events[0]["observed"]  # not empty


def test_prober_does_not_retrigger_on_repeated_failure(_wl_and_bus, tmp_path: Path) -> None:
    """Once an entry has tripped, it doesn't re-fire until it recovers."""
    wl, bus = _wl_and_bus
    e = wl.add("Q?", "A", "B")
    d = _daemon({e.prompt: "not A and B"})
    p = Prober(wl, daemon_factory=lambda: d, bus=bus)

    for _ in range(6):  # well past the threshold
        p.sweep()

    events = [ev for ev in bus.replay() if ev["event_type"] == "monitor_triggered"]
    assert len(events) == 1  # one trigger, not six


def test_prober_recovery_resets_counter_and_arms_future_trigger(
    _wl_and_bus, tmp_path: Path
) -> None:
    wl, bus = _wl_and_bus
    e = wl.add("Q?", "A", "B")

    # First: three failures → trigger.
    bad = _daemon({e.prompt: "B"})
    p_bad = Prober(wl, daemon_factory=lambda: bad, bus=bus)
    for _ in range(Prober.TRIGGER_FAILURE_THRESHOLD):
        p_bad.sweep()

    # Recovery: one successful sweep → counter resets.
    good = _daemon({e.prompt: "A is the answer"})
    Prober(wl, daemon_factory=lambda: good, bus=bus).sweep()
    fresh = wl.get(e.id)
    assert fresh is not None
    assert fresh.last_status == "fixed"
    assert fresh.consecutive_failures == 0

    # Another regression streak re-triggers.
    p_bad2 = Prober(wl, daemon_factory=lambda: bad, bus=bus)
    for _ in range(Prober.TRIGGER_FAILURE_THRESHOLD):
        p_bad2.sweep()

    events = [ev for ev in bus.replay() if ev["event_type"] == "monitor_triggered"]
    assert len(events) == 2  # first streak + second streak


def test_prober_handles_daemon_exception_per_entry(_wl_and_bus, tmp_path: Path) -> None:
    """An error on one entry doesn't tank the whole sweep."""
    wl, bus = _wl_and_bus
    e1 = wl.add("Q1", "A", "B")
    e2 = wl.add("Q2", "C", "D")

    d = MagicMock()
    d.is_ready.return_value = True

    def flaky(prompt: str, system: str = "", max_tokens: int = 400) -> str:
        if prompt == "Q1":
            raise RuntimeError("network blip")
        return "The answer is C."

    d.complete.side_effect = flaky
    p = Prober(wl, daemon_factory=lambda: d, bus=bus)
    r = p.sweep()

    assert r.skipped == 1
    assert r.checked == 1
    assert e1.id in r.errors
    # e2 was checked and marked fixed
    fresh = wl.get(e2.id)
    assert fresh is not None
    assert fresh.last_status == "fixed"
