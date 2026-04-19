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
import re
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
# EXP-038 best-θ (PARTIAL verdict; macro-F1=0.780 on 200-pair calibration).
DEFAULT_SIMILARITY_THRESHOLD = 0.75
DEFAULT_SAMPLE_RATE = 20  # 1-in-20 ambient prompts

# EXP-038b substring-override filter. Strictly dominant on the EXP-038
# calibration set: killed 5 FPs with 0 collateral, FPR 18% → 13%.
# Rule: if normalized answer_a ⊂ answer_b or vice versa, classify as
# equivalent before hitting the cosine check. Frozen by EXP-038b pre-reg;
# any change requires re-pre-registering as EXP-038c.
_BRACKET_PUNCT = re.compile(r"[()\[\].,;:]")
_WHITESPACE = re.compile(r"\s+")
MIN_SUBSTRING_LEN = 2


def _normalize_for_override(s: str) -> str:
    s = s.lower().strip()
    s = _BRACKET_PUNCT.sub(" ", s)
    s = _WHITESPACE.sub(" ", s).strip()
    return s


def substring_override(a: str, b: str) -> bool:
    """EXP-038b-frozen substring-equivalence rule.

    Returns True if the normalized form of one answer is a substring of
    the other (and both normalized forms are ≥ ``MIN_SUBSTRING_LEN``
    characters, to avoid trivial single-character hits).
    """
    na, nb = _normalize_for_override(a), _normalize_for_override(b)
    if len(na) < MIN_SUBSTRING_LEN or len(nb) < MIN_SUBSTRING_LEN:
        return False
    return na in nb or nb in na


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
        as disagreeing. Default 0.75 (EXP-038 best-θ).
    enable_substring_override
        If True (default, per EXP-038b), short-circuit the cosine check
        when one normalized answer is a substring of the other — these
        are almost always stylistic variants (e.g. ``"Bell"`` vs
        ``"Alexander Graham Bell"``). EXP-038b found this kills 5/18 of
        the EXP-038 false positives with zero collateral.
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
        enable_substring_override: bool = True,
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
        self.enable_substring_override = enable_substring_override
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

        # EXP-038b: substring override fires before cosine. A caught pair is
        # treated as equivalent; report its similarity as 1.0 so downstream
        # telemetry can distinguish "override-equivalent" from "cosine-above-θ".
        if self.enable_substring_override and substring_override(answer_a, answer_b):
            result.similarity = 1.0
            result.reason = "substring-equivalent"
            return result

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
