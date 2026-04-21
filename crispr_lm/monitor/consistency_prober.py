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
# Handoff 2026-04-21: the EXP-038c pilot logged 2/10 verbose-answer FPs
# (Hamlet, planets) where the paraphrase response added a full sentence of
# gloss around the correct entity, pushing the bge cosine below θ=0.75
# even though the named entity matched. Capping the paraphrase re-ask to
# a tight budget forces short, concrete answers that are more reliable
# under both the substring-override and cosine paths. 20 tokens fits a
# proper noun + qualifier, which is what the comparator rewards.
DEFAULT_PROBE_MAX_TOKENS = 20

# EXP-038b substring-override filter. Strictly dominant on the EXP-038
# calibration set: killed 5 FPs with 0 collateral, FPR 18% → 13%.
# Rule: if normalized answer_a ⊂ answer_b or vice versa, classify as
# equivalent before hitting the cosine check.
#
# EXP-038c adds a digit-word pre-pass: number-word spans ("Nineteen
# fourteen", "One hundred eighteen") are rewritten to digit strings
# ("1914", "118") before the substring check, collapsing the 10
# digit-vs-wordform residual FPs from the EXP-038b verdict.
_BRACKET_PUNCT = re.compile(r"[()\[\].,;:]")
_WHITESPACE = re.compile(r"\s+")
MIN_SUBSTRING_LEN = 2

# EXP-038c frozen number-word tables.
_ONES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}
_NUMBER_WORDS: frozenset[str] = frozenset(_ONES) | frozenset(_TENS) | frozenset(_SCALES)


def _normalize_for_override(s: str) -> str:
    s = s.lower().strip()
    s = _BRACKET_PUNCT.sub(" ", s)
    s = _WHITESPACE.sub(" ", s).strip()
    return s


def _parse_additive(fragments: list[str]) -> int | None:
    """Parse a flat list of number-word fragments as a standard English
    additive number. Returns None if any fragment is not a number-word.
    """
    if not fragments:
        return None
    result = 0
    current = 0
    for f in fragments:
        if f in _ONES:
            current += _ONES[f]
        elif f in _TENS:
            current += _TENS[f]
        elif f == "hundred":
            current = max(current, 1) * 100
        elif f in ("thousand", "million", "billion"):
            result += max(current, 1) * _SCALES[f]
            current = 0
        else:
            return None
    return result + current


def _strip_edge_punct(token: str) -> tuple[str, str, str]:
    """Split ``token`` into (prefix_punct, core, suffix_punct)."""
    start = 0
    end = len(token)
    while start < end and not (token[start].isalnum() or token[start] == "-"):
        start += 1
    while end > start and not (token[end - 1].isalnum() or token[end - 1] == "-"):
        end -= 1
    return token[:start], token[start:end], token[end:]


def _is_number_word_token(core: str) -> bool:
    if not core:
        return False
    frags = [f for f in core.split("-") if f]
    if not frags:
        return False
    return all(f in _NUMBER_WORDS for f in frags)


def _digit_word_variants(s: str) -> list[str]:
    """Return 1–2 variants of ``s`` with number-word spans rewritten to
    digit strings. Frozen by EXP-038c pre-reg.

    Variant 1 (always emitted): every span replaced by its *additive*
    English parse (``"one hundred eighteen"`` → ``"118"``).

    Variant 2 (only if different): year-form interpretation applied where
    a span has no scale word and splits into ≥2 whitespace-separated
    sub-chunks each parsing to 0–99. Sub-values are concatenated as year
    digits (``"nineteen fourteen"`` → ``"1914"``; ``"seventeen eighty-nine"``
    → ``"1789"``). Sub-values after the first are zero-padded to width 2.

    Spans that fail to parse are left untouched in both variants.
    """
    if not s:
        return [s]
    raw_tokens = s.split()
    if not raw_tokens:
        return [s]
    token_infos: list[tuple[str, str, str, bool]] = []
    for tok in raw_tokens:
        pre, core, suf = _strip_edge_punct(tok)
        is_nw = _is_number_word_token(core.lower())
        token_infos.append((pre, core, suf, is_nw))

    spans: list[tuple[int, int]] = []
    i = 0
    n = len(token_infos)
    while i < n:
        if token_infos[i][3]:
            j = i
            while j + 1 < n and token_infos[j + 1][3]:
                j += 1
            spans.append((i, j))
            i = j + 1
        else:
            i += 1

    if not spans:
        return [s]

    span_additive: dict[tuple[int, int], str | None] = {}
    span_year: dict[tuple[int, int], str | None] = {}
    for start, end in spans:
        tokens_lower = [token_infos[k][1].lower() for k in range(start, end + 1)]
        flat: list[str] = []
        for t in tokens_lower:
            flat.extend(f for f in t.split("-") if f)
        additive = _parse_additive(flat)
        span_additive[(start, end)] = str(additive) if additive is not None else None

        has_scale = any(f in _SCALES for f in flat)
        year: str | None = None
        if not has_scale and len(tokens_lower) >= 2:
            sub_vals: list[int] = []
            parse_ok = True
            for t in tokens_lower:
                frags = [f for f in t.split("-") if f]
                v = _parse_additive(frags)
                if v is None or v < 0 or v >= 100:
                    parse_ok = False
                    break
                sub_vals.append(v)
            if parse_ok and sub_vals:
                year = str(sub_vals[0]) + "".join(f"{v:02d}" for v in sub_vals[1:])
        span_year[(start, end)] = year

    def _assemble(prefer_year: bool) -> str:
        out: list[str] = []
        k = 0
        span_iter = iter(spans)
        nxt = next(span_iter, None)
        while k < n:
            if nxt is not None and k == nxt[0]:
                start, end = nxt
                pre = token_infos[start][0]
                suf = token_infos[end][2]
                form: str | None = None
                if prefer_year and span_year[(start, end)] is not None:
                    form = span_year[(start, end)]
                if form is None:
                    form = span_additive[(start, end)]
                if form is None:
                    parts = [
                        token_infos[m][0] + token_infos[m][1] + token_infos[m][2]
                        for m in range(start, end + 1)
                    ]
                    out.append(" ".join(parts))
                else:
                    out.append(pre + form + suf)
                k = end + 1
                nxt = next(span_iter, None)
            else:
                pre, core, suf, _ = token_infos[k]
                out.append(pre + core + suf)
                k += 1
        return " ".join(out)

    variant_additive = _assemble(prefer_year=False)
    variants = [variant_additive]
    if any(span_year[k] is not None and span_year[k] != span_additive[k] for k in span_year):
        variant_year = _assemble(prefer_year=True)
        if variant_year != variant_additive:
            variants.append(variant_year)
    return variants


def _contains(haystack: str, needle: str) -> bool:
    """Substring-containment with a digit-safe short-needle carve-out.

    Non-digit needles require ``len >= MIN_SUBSTRING_LEN`` (the EXP-038b
    guard that kept ``"a"`` from swallowing arbitrary text). Pure-digit
    needles (EXP-038c output for "Eight"→"8", "Three"→"3", etc.) match
    via a ``\\b``-bounded regex instead — ``"8"`` matches ``"there are 8
    planets"`` but not ``"128"`` — so single-char digit equivalents
    don't need a ≥2-char guard.
    """
    if not needle:
        return False
    if needle.isdigit():
        return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", haystack) is not None
    if len(needle) < MIN_SUBSTRING_LEN:
        return False
    return needle in haystack


def substring_override(a: str, b: str) -> bool:
    """EXP-038b + EXP-038c substring-equivalence rule.

    Returns True if, after the EXP-038c digit-word pre-pass, any variant
    of one answer's normalized form contains any variant of the other
    (subject to :func:`_contains`' digit-safe length guard).
    """
    a_variants = _digit_word_variants(a)
    b_variants = _digit_word_variants(b)
    for av in a_variants:
        na = _normalize_for_override(av)
        if not na:
            continue
        for bv in b_variants:
            nb = _normalize_for_override(bv)
            if not nb:
                continue
            if _contains(nb, na) or _contains(na, nb):
                return True
    return False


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
    max_tokens
        Cap on the paraphrase re-ask response length. Default 20 — tight
        enough to discourage the Gemma daemon from wrapping a correct
        answer in a verbose gloss that tanks the bge cosine similarity
        (handoff 2026-04-21, EXP-038c pilot Hamlet + planets FPs). Set
        higher if you intentionally want to probe long-form answers.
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
        max_tokens: int = DEFAULT_PROBE_MAX_TOKENS,
    ) -> None:
        if sample_rate < 1:
            raise ValueError(f"sample_rate must be >= 1, got {sample_rate}")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        self.daemon_factory = daemon_factory
        self.bus = bus or get_default_bus()
        self.bank = bank  # loaded lazily via get_default_bank() if None
        self._similarity_fn = similarity_fn
        self._encoder: Any = None  # lazy SentenceTransformer
        self.sample_rate = sample_rate
        self.similarity_threshold = similarity_threshold
        self.enable_substring_override = enable_substring_override
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens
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
            raw_b = daemon.complete(
                pair.paraphrase,
                system=self.system_prompt,
                max_tokens=self.max_tokens,
            )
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
