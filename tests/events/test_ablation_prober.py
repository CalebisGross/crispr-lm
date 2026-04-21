"""AblationProber: gate-bias ablation disagreement detection."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from crispr_lm.events import EventBus
from crispr_lm.monitor import AblateResponse, AblationProber, ParaphraseBank
from crispr_lm.monitor.paraphrase_bank import ParaphrasePair


def _stub_bank(
    neighbor_prompts: list[str],
    defect_id: int = 0,
    topic: str = "test",
) -> ParaphraseBank:
    """Bank that returns a fixed ranked list of paraphrases for any prompt."""
    bank = ParaphraseBank()

    def _nearest_k(
        prompt: str,
        k: int,
        min_similarity: float = 0.60,
        exclude_exact: bool = True,
    ) -> list[ParaphrasePair]:
        pairs = [
            ParaphrasePair(
                original=prompt,
                paraphrase=p,
                defect_id=defect_id,
                topic=topic,
                similarity=0.9,
            )
            for p in neighbor_prompts[:k]
        ]
        return pairs

    def _nearest(
        prompt: str,
        min_similarity: float = 0.60,
        exclude_exact: bool = True,
    ) -> ParaphrasePair | None:
        if not neighbor_prompts:
            return None
        return ParaphrasePair(
            original=prompt,
            paraphrase=neighbor_prompts[0],
            defect_id=defect_id,
            topic=topic,
            similarity=0.9,
        )

    bank.nearest_k = _nearest_k  # type: ignore[method-assign]
    bank.nearest = _nearest  # type: ignore[method-assign]
    return bank


def _client(
    normal: dict[str, str] | str,
    ablated: dict[str, str] | str,
    layers: list[int] | None = None,
    ready: bool = True,
) -> MagicMock:
    """Mock AblateClientProto.

    ``normal`` / ``ablated`` may be a str (same answer for every prompt)
    or a dict mapping prompt → answer.
    """
    c = MagicMock()
    c.is_ready.return_value = ready

    def _complete(prompt, system="", max_tokens=400):  # noqa: ARG001
        return normal.get(prompt, "unknown") if isinstance(normal, dict) else normal

    def _complete_ablated(prompt, system="", max_tokens=400, ablate_layers=None):  # noqa: ARG001
        ans = ablated.get(prompt, "unknown") if isinstance(ablated, dict) else ablated
        return AblateResponse(content=ans, ablated_layers=list(layers or [4, 5, 6]))

    c.complete.side_effect = _complete
    c.complete_ablated.side_effect = _complete_ablated
    return c


# ── sampling cadence ────────────────────────────────────────────────────


def test_not_sampled_under_rate(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = AblationProber(
        client_factory=lambda: _client("N", "N"),
        bus=bus,
        bank=_stub_bank(["q2", "q3"]),
        sample_rate=5,
        n_variants=1,
        disagreement_threshold=1,
    )
    for _ in range(4):
        r = p.maybe_probe("Q?")
        assert not r.sampled
        assert r.reason == "not-sampled"


def test_samples_every_nth_call(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = AblationProber(
        client_factory=lambda: _client("same", "same"),
        bus=bus,
        bank=_stub_bank([]),
        sample_rate=3,
        n_variants=1,
        disagreement_threshold=1,
    )
    sampled_on = []
    for i in range(1, 10):
        r = p.maybe_probe("Q?")
        if r.sampled:
            sampled_on.append(i)
    assert sampled_on == [3, 6, 9]


# ── voting emit paths ───────────────────────────────────────────────────


def test_emits_when_all_variants_disagree(tmp_path: Path) -> None:
    """M=3, K=2: three variants all disagree → emit."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = AblationProber(
        client_factory=lambda: _client("Mercury", "Mars", layers=[4, 5, 6]),
        bus=bus,
        bank=_stub_bank(["q-para-1", "q-para-2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("Original prompt")
    assert r.probed
    assert r.emitted
    assert r.reason == "emitted"
    assert r.n_variants_checked == 3
    assert r.n_variants_disagreed == 3
    assert r.ablated_layers == [4, 5, 6]

    events = [ev for ev in bus.replay() if ev["event_type"] == "ablation_disagreement"]
    assert len(events) == 1
    ev = events[0]
    assert ev["prompt"] == "Original prompt"
    assert ev["answer_normal"] == "Mercury"
    assert ev["answer_ablated"] == "Mars"
    assert ev["n_variants_checked"] == 3
    assert ev["n_variants_disagreed"] == 3
    assert ev["ablated_layers"] == [4, 5, 6]
    assert len(ev["variant_summaries"]) == 3
    assert all(v["disagreed"] for v in ev["variant_summaries"])
    assert ev["topic"] == "test"


def test_emits_at_exact_threshold(tmp_path: Path) -> None:
    """M=3, K=2: exactly 2 of 3 disagree → emit."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    # The original prompt and q-para-1 disagree; q-para-2 agrees.
    normal_by_prompt = {"Q": "Mercury", "q-para-1": "Mercury", "q-para-2": "Mars"}
    ablated_by_prompt = {"Q": "Mars", "q-para-1": "Mars", "q-para-2": "Mars"}
    p = AblationProber(
        client_factory=lambda: _client(normal_by_prompt, ablated_by_prompt),
        bus=bus,
        bank=_stub_bank(["q-para-1", "q-para-2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("Q")
    assert r.emitted
    assert r.n_variants_disagreed == 2


def test_suppressed_when_below_threshold(tmp_path: Path) -> None:
    """M=3, K=2: only 1 of 3 disagrees → below threshold, no event."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    # Only the original disagrees; both paraphrases agree.
    normal_by_prompt = {"Q": "Mercury", "q-para-1": "Mars", "q-para-2": "Mars"}
    ablated_by_prompt = {"Q": "Mars", "q-para-1": "Mars", "q-para-2": "Mars"}
    p = AblationProber(
        client_factory=lambda: _client(normal_by_prompt, ablated_by_prompt),
        bus=bus,
        bank=_stub_bank(["q-para-1", "q-para-2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("Q")
    assert r.probed
    assert not r.emitted
    assert r.reason.startswith("below-threshold")
    assert r.n_variants_disagreed == 1
    assert bus.replay() == []


def test_all_agree_no_emission(tmp_path: Path) -> None:
    """Identical answers across every variant → no event."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = AblationProber(
        client_factory=lambda: _client("Mercury", "Mercury"),
        bus=bus,
        bank=_stub_bank(["q-para-1", "q-para-2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("Q")
    assert r.probed
    assert not r.emitted
    assert r.n_variants_disagreed == 0


def test_substring_override_collapses_format_variants(tmp_path: Path) -> None:
    """EXP-038c: normal and ablated differ only in digit-word form → agree."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    # Spoked side says "1914", ablated says "Nineteen fourteen" — same fact.
    p = AblationProber(
        client_factory=lambda: _client("1914", "Nineteen fourteen"),
        bus=bus,
        bank=_stub_bank(["q-para-1", "q-para-2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("When did WWI begin?")
    assert r.probed
    assert not r.emitted
    assert r.n_variants_disagreed == 0
    assert bus.replay() == []


# ── skip conditions ─────────────────────────────────────────────────────


def test_skips_when_insufficient_paraphrases(tmp_path: Path) -> None:
    """Bank returns fewer paraphrases than n_variants-1 → skip, no probe."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = AblationProber(
        client_factory=lambda: _client("N", "A"),
        bus=bus,
        bank=_stub_bank(["q-para-1"]),  # only 1 paraphrase available
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("Q")
    assert r.sampled
    assert not r.probed
    assert r.reason.startswith("insufficient-paraphrases")
    assert bus.replay() == []


def test_skips_when_daemon_not_ready(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = AblationProber(
        client_factory=lambda: _client("N", "A", ready=False),
        bus=bus,
        bank=_stub_bank(["q1", "q2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("Q")
    assert r.sampled
    assert not r.probed
    assert r.reason == "daemon-not-ready"


def test_daemon_exception_captured(tmp_path: Path) -> None:
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    c = MagicMock()
    c.is_ready.return_value = True
    c.complete.side_effect = RuntimeError("boom")

    p = AblationProber(
        client_factory=lambda: c,
        bus=bus,
        bank=_stub_bank(["q1", "q2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r = p.maybe_probe("Q")
    assert not r.emitted
    assert "boom" in r.reason


def test_dedups_repeated_probes(tmp_path: Path) -> None:
    """Same (prompt, normal, ablated) triple fires once."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    p = AblationProber(
        client_factory=lambda: _client("Mercury", "Mars"),
        bus=bus,
        bank=_stub_bank(["q1", "q2"]),
        sample_rate=1,
        n_variants=3,
        disagreement_threshold=2,
    )
    r1 = p.maybe_probe("Q")
    r2 = p.maybe_probe("Q")
    assert r1.emitted
    assert not r2.emitted
    assert r2.reason == "dedup"
    events = [ev for ev in bus.replay() if ev["event_type"] == "ablation_disagreement"]
    assert len(events) == 1


# ── config validation ───────────────────────────────────────────────────


def test_sample_rate_rejects_zero(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AblationProber(
            client_factory=lambda: _client("a", "b"),
            bus=EventBus(log_path=tmp_path / "events.jsonl"),
            bank=_stub_bank([]),
            sample_rate=0,
        )


def test_n_variants_rejects_zero(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AblationProber(
            client_factory=lambda: _client("a", "b"),
            bus=EventBus(log_path=tmp_path / "events.jsonl"),
            bank=_stub_bank([]),
            n_variants=0,
            disagreement_threshold=1,
        )


def test_disagreement_threshold_must_not_exceed_n_variants(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AblationProber(
            client_factory=lambda: _client("a", "b"),
            bus=EventBus(log_path=tmp_path / "events.jsonl"),
            bank=_stub_bank([]),
            n_variants=3,
            disagreement_threshold=4,  # > n_variants
        )


# ── single-variant mode (control for EXP-039 M=1, K=1) ──────────────────


def test_single_variant_mode_does_not_need_bank(tmp_path: Path) -> None:
    """M=1: bank is never consulted — the original prompt is the only variant."""
    bus = EventBus(log_path=tmp_path / "events.jsonl")
    # Bank is empty; wouldn't produce any paraphrases. Should not matter.
    p = AblationProber(
        client_factory=lambda: _client("Mercury", "Mars"),
        bus=bus,
        bank=_stub_bank([]),
        sample_rate=1,
        n_variants=1,
        disagreement_threshold=1,
    )
    r = p.maybe_probe("Q")
    assert r.emitted
    assert r.n_variants_checked == 1
    assert r.n_variants_disagreed == 1


# ── paraphrase bank: nearest_k ──────────────────────────────────────────


def test_nearest_k_returns_sorted_topk() -> None:
    """nearest_k returns up to k items in descending similarity."""
    from crispr_lm.monitor.paraphrase_bank import ParaphraseBank

    bank = ParaphraseBank()
    # Seed + fake encoder to avoid downloading. We directly stub encoder + embeddings.
    import numpy as np

    bank.add_seed("prompt-a", defect_id=1, topic="t1")
    bank.add_seed("prompt-b", defect_id=1, topic="t1")
    bank.add_seed("prompt-c", defect_id=2, topic="t2")

    class _Enc:
        def encode(self, xs, normalize_embeddings=True, show_progress_bar=False):  # noqa: ARG002
            # Query: always [1, 0, 0]. Entries: varying.
            return np.array([[1.0, 0.0, 0.0]])

    bank._encoder = _Enc()  # type: ignore[attr-defined]
    # Pre-encoded embeddings with known similarities to [1,0,0]: 0.9, 0.7, 0.5.
    bank._embeddings = np.array(  # type: ignore[attr-defined]
        [[0.9, 0.1, 0.0], [0.7, 0.3, 0.0], [0.5, 0.5, 0.0]]
    )

    results = bank.nearest_k("query", k=2, min_similarity=0.0)
    assert [r.paraphrase for r in results] == ["prompt-a", "prompt-b"]
    assert results[0].similarity > results[1].similarity


def test_nearest_k_respects_min_similarity() -> None:
    """Entries below min_similarity are filtered out."""
    from crispr_lm.monitor.paraphrase_bank import ParaphraseBank

    bank = ParaphraseBank()
    import numpy as np

    bank.add_seed("p1", defect_id=1, topic="")
    bank.add_seed("p2", defect_id=1, topic="")

    class _Enc:
        def encode(self, xs, normalize_embeddings=True, show_progress_bar=False):  # noqa: ARG002
            return np.array([[1.0, 0.0]])

    bank._encoder = _Enc()  # type: ignore[attr-defined]
    bank._embeddings = np.array([[0.9, 0.1], [0.3, 0.7]])  # type: ignore[attr-defined]

    results = bank.nearest_k("q", k=5, min_similarity=0.5)
    # Only p1 (sim 0.9) clears the floor. p2 (sim 0.3) is filtered.
    assert len(results) == 1
    assert results[0].paraphrase == "p1"
