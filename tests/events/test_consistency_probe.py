"""ConsistencyProber: ambient self-consistency probing behavior."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crispr_lm.events import EventBus
from crispr_lm.monitor import ConsistencyProber, ParaphraseBank
from crispr_lm.monitor.paraphrase_bank import ParaphrasePair


def _stub_bank(mapping: dict[str, str]) -> ParaphraseBank:
    """Bank that returns a canned paraphrase per prompt (no encoder needed)."""
    bank = ParaphraseBank()

    def _nearest(
        prompt: str,
        min_similarity: float = 0.60,
        exclude_exact: bool = True,
    ) -> ParaphrasePair | None:
        para = mapping.get(prompt)
        if para is None:
            return None
        return ParaphrasePair(
            original=prompt,
            paraphrase=para,
            defect_id=0,
            topic="test",
            similarity=0.95,
        )

    bank.nearest = _nearest  # type: ignore[method-assign]
    return bank


def _daemon(answers: dict[str, str], ready: bool = True) -> MagicMock:
    d = MagicMock()
    d.is_ready.return_value = ready
    d.complete.side_effect = lambda prompt, system="", max_tokens=400: answers.get(
        prompt, "i do not know"
    )
    return d


# ── sampling cadence ────────────────────────────────────────────────────


def test_not_sampled_under_rate(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({}),
        bus=bus,
        bank=_stub_bank({}),
        similarity_fn=lambda a, b: 1.0,
        sample_rate=5,
    )
    for _ in range(4):
        r = p.maybe_probe("Q?", "A")
        assert not r.sampled
        assert r.reason == "not-sampled"


def test_samples_every_nth_call(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({"Q2": "A"}),
        bus=bus,
        bank=_stub_bank({"Q?": "Q2"}),
        similarity_fn=lambda a, b: 1.0,
        sample_rate=3,
    )
    sampled_on = []
    for i in range(1, 10):
        r = p.maybe_probe("Q?", "A")
        if r.sampled:
            sampled_on.append(i)
    assert sampled_on == [3, 6, 9]


# ── emission paths ──────────────────────────────────────────────────────


def test_emits_inconsistency_below_threshold(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({"Q2": "Monaco"}),
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 0.2,  # below threshold
        sample_rate=1,
        similarity_threshold=0.75,
    )
    r = p.maybe_probe("Q1", "Vatican City")
    assert r.emitted
    assert r.reason == "emitted"
    assert r.similarity == pytest.approx(0.2)

    events = [ev for ev in bus.replay() if ev["event_type"] == "inconsistency_detected"]
    assert len(events) == 1
    ev = events[0]
    assert ev["prompt_a"] == "Q1"
    assert ev["answer_a"] == "Vatican City"
    assert ev["prompt_b"] == "Q2"
    assert ev["answer_b"] == "Monaco"
    assert ev["similarity"] == pytest.approx(0.2)
    assert ev["topic"] == "test"


def test_suppresses_emission_above_threshold(tmp_path: Path) -> None:
    """Cosine path: two semantically-similar answers that are NOT substrings
    of each other (so the EXP-038b override doesn't fire) should be suppressed
    when the cosine is above θ."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({"Q2": "Nine"}),
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 0.92,  # well above threshold
        sample_rate=1,
        similarity_threshold=0.75,
    )
    r = p.maybe_probe("Q1", "Ten")
    assert r.probed
    assert not r.emitted
    assert r.reason == "consistent"
    assert bus.replay() == []


def test_dedups_repeated_triples(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({"Q2": "Monaco"}),
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 0.2,
        sample_rate=1,
    )
    p.maybe_probe("Q1", "Vatican City")
    r2 = p.maybe_probe("Q1", "Vatican City")
    assert not r2.emitted
    assert r2.reason == "dedup"
    events = [ev for ev in bus.replay() if ev["event_type"] == "inconsistency_detected"]
    assert len(events) == 1


# ── skip conditions ─────────────────────────────────────────────────────


def test_skips_when_no_paraphrase_in_bank(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({}),
        bus=bus,
        bank=_stub_bank({}),  # empty → bank.nearest returns None
        similarity_fn=lambda a, b: 0.0,
        sample_rate=1,
    )
    r = p.maybe_probe("obscure question?", "obscure answer")
    assert r.sampled
    assert not r.probed
    assert r.reason == "no-paraphrase-in-bank"
    assert bus.replay() == []


def test_skips_when_daemon_not_ready(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({}, ready=False),
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 0.0,
        sample_rate=1,
    )
    r = p.maybe_probe("Q1", "A")
    assert r.sampled
    assert not r.probed
    assert r.reason == "daemon-not-ready"


def test_daemon_exception_captured_in_reason(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    d = MagicMock()
    d.is_ready.return_value = True
    d.complete.side_effect = RuntimeError("boom")

    p = ConsistencyProber(
        daemon_factory=lambda: d,
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 0.0,
        sample_rate=1,
    )
    r = p.maybe_probe("Q1", "A")
    assert not r.emitted
    assert "boom" in r.reason


def test_sample_rate_rejects_zero(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ConsistencyProber(
            daemon_factory=lambda: _daemon({}),
            bus=EventBus(log_path=tmp_path / "events.jsonl"),
            bank=_stub_bank({}),
            similarity_fn=lambda a, b: 0.0,
            sample_rate=0,
        )


# ── EXP-038b substring override ─────────────────────────────────────────


def test_substring_override_suppresses_emission(tmp_path: Path) -> None:
    """EXP-038b: when answer_a is a substring of answer_b (post-normalize),
    don't flag inconsistency even if cosine would say otherwise."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({"Q2": "Alexander Graham Bell (patented 1876)"}),
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        # Force cosine to say "disagree" so we can observe override precedence.
        similarity_fn=lambda a, b: 0.10,
        sample_rate=1,
        similarity_threshold=0.75,
    )
    r = p.maybe_probe("Q1", "Bell")
    assert not r.emitted
    assert r.reason == "substring-equivalent"
    assert r.similarity == 1.0
    assert bus.replay() == []


def test_override_off_lets_cosine_flag_substring_pairs(tmp_path: Path) -> None:
    """With override disabled, the same pair hits the cosine rule."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({"Q2": "Alexander Graham Bell"}),
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 0.10,
        sample_rate=1,
        similarity_threshold=0.75,
        enable_substring_override=False,
    )
    r = p.maybe_probe("Q1", "Bell")
    assert r.emitted
    assert r.reason == "emitted"


def test_override_ignores_genuinely_different_strings(tmp_path: Path) -> None:
    """Override must NOT catch semantically distinct pairs (no substring)."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({"Q2": "Monaco"}),
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 0.20,
        sample_rate=1,
        similarity_threshold=0.75,
    )
    r = p.maybe_probe("Q1", "Vatican City")
    assert r.emitted
    assert r.reason == "emitted"


def test_override_normalization_handles_case_and_brackets(tmp_path: Path) -> None:
    """Substring check is case-insensitive and ignores ()[].,;: chars."""
    from crispr_lm.monitor.consistency_prober import substring_override

    assert substring_override("Au", "Au (from aurum)")
    assert substring_override("Washington", "GEORGE WASHINGTON (inaugurated 1789)")
    assert substring_override("Bell.", "Alexander Graham Bell")
    assert not substring_override("Mercury", "Mars")
    # Short strings below MIN_SUBSTRING_LEN shouldn't trigger.
    assert not substring_override("a", "a long sentence that happens to contain a")
