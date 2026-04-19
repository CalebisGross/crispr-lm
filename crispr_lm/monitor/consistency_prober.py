"""ConsistencyProber: self-consistency probing on ambient prompts.

This is Feature #3 of the autonomous defect detection roadmap. It takes
prompts the daemon has already answered (the *ambient stream*), samples
every Nth one, retrieves a semantically-equivalent paraphrase from the
curated paraphrase bank, re-asks the daemon, and compares the two answers.

A dissimilarity below a calibrated threshold (EXP-038) emits an
:class:`~crispr_lm.events.InconsistencyDetected` event. This is a *candidate*
defect the user should triage — the daemon is internally inconsistent on
the topic, which often correlates with drift.

Design notes:

- **Different encoder from the router.** We use ``BAAI/bge-small-en-v1.5``
  for answer similarity, deliberately not the router's ``all-MiniLM-L6-v2``.
  Sharing an embedder biases the probe toward router-covered topics (see
  EXP-038 Risk A).
- **Sampling is deterministic.** Every ``sample_rate``-th call to
  :meth:`maybe_probe` runs a probe. Deterministic makes tests easy and
  avoids RNG-state concerns in a live loop.
- **Dedup.** Repeated probes on the same (prompt_a, answer_a, answer_b)
  triple don't re-emit — one trigger per unique disagreement.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from crispr_lm.events import EventBus, InconsistencyDetected, get_default_bus
from crispr_lm.monitor.paraphrase_bank import ParaphraseBank, get_default_bank
from crispr_lm.monitor.prober import strip_thinking

_log = logging.getLogger(__name__)


class _DaemonProto(Protocol):
    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str: ...

    def is_ready(self) -> bool: ...


DEFAULT_ANSWER_ENCODER = "BAAI/bge-small-en-v1.5"
# EXP-038 pre-registered prediction band: θ in [0.70, 0.80]. Until
# calibration completes, we use 0.75 as the placeholder default and
# update to the EXP-038 best-θ once the experiment runs.
DEFAULT_SIMILARITY_THRESHOLD = 0.75
DEFAULT_SAMPLE_RATE = 20  # 1-in-20 ambient prompts


SimilarityFn = Callable[[str, str], float]


def _hash_triple(prompt_a: str, answer_a: str, answer_b: str) -> str:
    h = hashlib.sha256()
    for part in (prompt_a, answer_a, answer_b):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


@dataclass
class ProbeResult:
    """Outcome of one :meth:`ConsistencyProber.maybe_probe` call."""

    sampled: bool = False  # did this call trigger a paraphrase probe?
    probed: bool = False  # did we actually run the paraphrase through the daemon?
    emitted: bool = False  # did we emit an InconsistencyDetected event?
    reason: str = ""  # human-readable why-we-skipped
    similarity: float | None = None
    prompt_b: str | None = None
    answer_b: str | None = None


class ConsistencyProber:
    """Probe the daemon's self-consistency on ambient prompts.

    Not a sweeper (unlike the watchlist :class:`~crispr_lm.monitor.Prober`).
    The caller drives it via :meth:`maybe_probe` each time the daemon
    produces a user-facing answer.

    Parameters
    ----------
    daemon_factory
        Zero-arg callable returning a daemon client; invoked lazily so the
        prober doesn't hold a stale reference across daemon restarts.
    bus
        Event bus to emit ``InconsistencyDetected`` on. Defaults to the
        process-wide bus.
    bank
        Paraphrase bank. Defaults to the EXP-033 library singleton.
    similarity_fn
        Optional injected answer-similarity function ``(a, b) -> float``
        returning cosine similarity in [-1, 1]. If omitted, a lazy
        sentence-transformers encoder is built on first use (see
        :func:`_default_similarity_fn`). Injection is primarily for tests.
    sample_rate
        Sample 1-in-N ambient prompts. Default 20, from the handoff doc.
    similarity_threshold
        Answer-similarity floor. *Below* this, the two answers are flagged
        as disagreeing. Default 0.75 (EXP-038 pre-reg midpoint; update
        after calibration).
    system_prompt
        System prompt used when re-asking the paraphrase. Matches the
        watchlist prober default so results are comparable.
    """

    def __init__(
        self,
        daemon_factory: Callable[[], _DaemonProto],
        bus: EventBus | None = None,
        bank: ParaphraseBank | None = None,
        similarity_fn: SimilarityFn | None = None,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        system_prompt: str = "<|think|>\nAnswer concisely.",
    ) -> None:
        if sample_rate < 1:
            raise ValueError(f"sample_rate must be >= 1, got {sample_rate}")
        self.daemon_factory = daemon_factory
        self.bus = bus or get_default_bus()
        self.bank = bank  # loaded lazily via get_default_bank() if None
        self._similarity_fn = similarity_fn
        self._encoder: Any = None  # lazy SentenceTransformer
        self.sample_rate = sample_rate
        self.similarity_threshold = similarity_threshold
        self.system_prompt = system_prompt
        self._call_count = 0
        self._seen_triples: set[str] = set()

    # ── public API ───────────────────────────────────────────────────────

    def maybe_probe(self, prompt_a: str, answer_a: str) -> ProbeResult:
        """Consider probing the daemon's consistency on this prompt.

        Called by the app after every user-facing answer. Returns a
        :class:`ProbeResult` describing what the prober did.
        """
        self._call_count += 1
        sampled = self._call_count % self.sample_rate == 0
        result = ProbeResult(sampled=sampled)

        if not sampled:
            result.reason = "not-sampled"
            return result

        bank = self.bank if self.bank is not None else get_default_bank()
        pair = bank.nearest(prompt_a)
        if pair is None:
            result.reason = "no-paraphrase-in-bank"
            _log.debug("consistency: no paraphrase for %r", prompt_a[:60])
            return result

        try:
            daemon = self.daemon_factory()
            if not daemon.is_ready():
                result.reason = "daemon-not-ready"
                return result
            raw_b = daemon.complete(pair.paraphrase, system=self.system_prompt)
        except Exception as exc:  # noqa: BLE001
            result.reason = f"daemon-error: {exc}"
            _log.warning("consistency: daemon error on paraphrase: %s", exc)
            return result

        answer_b = strip_thinking(raw_b)
        result.probed = True
        result.prompt_b = pair.paraphrase
        result.answer_b = answer_b

        triple_hash = _hash_triple(prompt_a, answer_a, answer_b)
        if triple_hash in self._seen_triples:
            result.reason = "dedup"
            return result
        self._seen_triples.add(triple_hash)

        similarity = self._answer_similarity(answer_a, answer_b)
        result.similarity = similarity

        if similarity >= self.similarity_threshold:
            result.reason = "consistent"
            return result

        self.bus.emit(
            InconsistencyDetected(
                run_id=f"consistency-{triple_hash}",
                prompt_a=prompt_a,
                answer_a=answer_a[:500],
                prompt_b=pair.paraphrase,
                answer_b=answer_b[:500],
                similarity=similarity,
                defect_id=pair.defect_id,
                topic=pair.topic,
            )
        )
        result.emitted = True
        result.reason = "emitted"
        _log.info(
            "consistency: INCONSISTENT sim=%.3f defect=%d topic=%s",
            similarity,
            pair.defect_id,
            pair.topic,
        )
        return result

    # ── internals ────────────────────────────────────────────────────────

    def _answer_similarity(self, a: str, b: str) -> float:
        """Cosine similarity between two answers under the chosen encoder."""
        if self._similarity_fn is not None:
            return float(self._similarity_fn(a, b))
        return float(_default_cosine(self._ensure_encoder(), a, b))

    def _ensure_encoder(self) -> Any:
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(DEFAULT_ANSWER_ENCODER)
        return self._encoder


def _default_cosine(encoder: Any, a: str, b: str) -> float:
    """Cosine similarity using an already-loaded sentence-transformer."""
    import numpy as np

    emb = encoder.encode([a, b], normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(emb)
    return float(emb[0] @ emb[1])
