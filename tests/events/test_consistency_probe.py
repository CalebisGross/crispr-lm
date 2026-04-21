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


def test_max_tokens_rejects_zero(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ConsistencyProber(
            daemon_factory=lambda: _daemon({}),
            bus=EventBus(log_path=tmp_path / "events.jsonl"),
            bank=_stub_bank({}),
            similarity_fn=lambda a, b: 0.0,
            sample_rate=1,
            max_tokens=0,
        )


def test_max_tokens_forwarded_to_daemon(tmp_path: Path) -> None:
    """The configured max_tokens must flow through to the paraphrase
    re-ask. Default 20 (handoff 2026-04-21 verbose-answer guard)."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    captured: dict[str, object] = {}

    def _record(prompt: str, system: str = "", max_tokens: int = 400) -> str:
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        return "Bell"

    daemon = MagicMock()
    daemon.is_ready.return_value = True
    daemon.complete.side_effect = _record

    p = ConsistencyProber(
        daemon_factory=lambda: daemon,
        bus=bus,
        bank=_stub_bank({"Q1": "Q2"}),
        similarity_fn=lambda a, b: 1.0,
        sample_rate=1,
        max_tokens=17,
    )
    p.maybe_probe("Q1", "Bell")
    assert captured["prompt"] == "Q2"
    assert captured["max_tokens"] == 17


def test_max_tokens_default_is_tight(tmp_path: Path) -> None:
    """Default must stay tight to guard against verbose-answer FPs — we
    pin it to 20 here so a drift to e.g. 200 gets caught by the suite."""
    from crispr_lm.monitor.consistency_prober import DEFAULT_PROBE_MAX_TOKENS

    assert DEFAULT_PROBE_MAX_TOKENS == 20

    p = ConsistencyProber(
        daemon_factory=lambda: _daemon({}),
        bus=EventBus(log_path=tmp_path / "events.jsonl"),
        bank=_stub_bank({}),
        similarity_fn=lambda a, b: 0.0,
        sample_rate=1,
    )
    assert p.max_tokens == 20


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


# ── EXP-038c digit-word normalizer ──────────────────────────────────────


def test_digit_word_variants_single_ones() -> None:
    """Single-chunk number-words parse additively to their digit form."""
    from crispr_lm.monitor.consistency_prober import _digit_word_variants

    assert _digit_word_variants("Eight") == ["8"]
    assert _digit_word_variants("Three") == ["3"]
    assert _digit_word_variants("Zero") == ["0"]
    assert _digit_word_variants("nineteen") == ["19"]


def test_digit_word_variants_hundred_is_additive() -> None:
    """Spans containing a scale word parse additively — no year-form emitted."""
    from crispr_lm.monitor.consistency_prober import _digit_word_variants

    assert _digit_word_variants("One hundred eighteen") == ["118"]
    assert _digit_word_variants("two thousand fourteen") == ["2014"]
    assert _digit_word_variants("eighty-nine") == ["89"]


def test_digit_word_variants_year_form_ambiguous_spans() -> None:
    """Multi-chunk, no-scale spans emit both additive and year-form variants."""
    from crispr_lm.monitor.consistency_prober import _digit_word_variants

    # "Nineteen fourteen": additive 19+14=33; year-form 19|14="1914".
    assert set(_digit_word_variants("Nineteen fourteen")) == {"33", "1914"}
    # "Seventeen eighty-nine": additive 17+89=106; year-form 17|89="1789".
    assert set(_digit_word_variants("Seventeen eighty-nine")) == {"106", "1789"}
    # "Sixteen sixty-six": additive 82; year-form "1666".
    assert set(_digit_word_variants("Sixteen sixty-six")) == {"82", "1666"}


def test_digit_word_variants_preserves_surrounding_text() -> None:
    """Number-word spans are rewritten in place; surrounding text is untouched."""
    from crispr_lm.monitor.consistency_prober import _digit_word_variants

    assert _digit_word_variants("There are eight planets.") == ["There are 8 planets."]
    assert _digit_word_variants("An octopus has three hearts.") == ["An octopus has 3 hearts."]


def test_digit_word_variants_leaves_non_number_text_alone() -> None:
    """Plain prose with no number-words is returned unchanged as a single variant."""
    from crispr_lm.monitor.consistency_prober import _digit_word_variants

    assert _digit_word_variants("Alexander Graham Bell") == ["Alexander Graham Bell"]
    assert _digit_word_variants("") == [""]


def test_substring_override_collapses_digit_word_pairs() -> None:
    """EXP-038c: the 10 residual EXP-038b digit-vs-wordform FPs collapse."""
    from crispr_lm.monitor.consistency_prober import substring_override

    # Pure-form pairs.
    assert substring_override("Eight", "8")
    assert substring_override("Four", "4")
    assert substring_override("Three", "3")
    assert substring_override("1914", "Nineteen fourteen")
    assert substring_override("1789", "Seventeen eighty-nine")
    assert substring_override("1666", "Sixteen sixty-six")
    assert substring_override("118", "One hundred eighteen")

    # Verbose-variant pairs.
    assert substring_override("8", "There are eight planets.")
    assert substring_override("4", "The human heart has four chambers.")
    assert substring_override("3", "An octopus has three hearts.")
    assert substring_override("Nineteen fourteen", "WWI began in 1914.")
    assert substring_override("Seventeen eighty-nine", "The French Revolution began in 1789.")
    assert substring_override("Sixteen sixty-six", "The Great Fire of London was in 1666.")
    assert substring_override("One hundred eighteen", "118 elements (as of 2024)")


def test_substring_override_zero_collateral_on_number_inconsistencies() -> None:
    """Inconsistent pairs with matched representations on both sides must NOT collapse."""
    from crispr_lm.monitor.consistency_prober import substring_override

    # Word-vs-word disagreements.
    assert not substring_override("Eight", "Nine")
    assert not substring_override("Four", "Three")
    # Digit-vs-digit disagreements.
    assert not substring_override("1914", "1918")
    assert not substring_override("1789", "1776")
    assert not substring_override("118", "92")


def test_substring_override_digit_word_boundary_guard() -> None:
    """Pure-digit needles use ``\\b``-bounded matching: ``"1"`` does NOT match
    mid-number positions in the haystack (e.g. ``"21"``)."""
    from crispr_lm.monitor.consistency_prober import substring_override

    assert not substring_override("One", "the day has 21 hours")
    # But whole-word hits still match.
    assert substring_override("One", "I want 1 thing")
