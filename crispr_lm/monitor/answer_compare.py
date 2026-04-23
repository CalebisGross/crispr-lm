"""Robust three-way answer comparator (EXP-040b).

The EXP-038c :func:`substring_override` rule is two-way (agree / disagree)
and was calibrated on short literal strings. Against free-form Gemma prose
from live ``/complete`` calls it trips on three known shapes:

1. **Verbose-commentary tail** — both sides emit the same answer entity
   followed by different prose ("Neptune. Neptune's atmosphere..." vs
   "Neptune. Here's why..."). Substring of either into the other fails
   past the entity.
2. **Word-order flips** — "X painted Y" vs "Y was painted by X"; preposition
   switches ("in Brazil" vs "of Brazil"). Substring is direction-sensitive.
3. **LaTeX wrappers** — ``"NaCl"`` vs ``"$\\text{NaCl}$"``.

Separately, truncated daemon responses (``"191"`` when the full answer
is ``"1914"``) are comparator-hostile by construction — the
single-character truncation boundary is invisible to any substring rule.
The traditional fix has been to tune ``max_tokens`` between "too low"
(truncation) and "too high" (more verbose tail) — a band-aid for a
missing primitive. This module adds the primitive.

Primitives
----------

:func:`first_sentence` — first sentence of free-form text.
:func:`first_bolded`  — first Markdown-bolded entity, if any.
:func:`normalize_latex` — strip ``$\\text{X}$`` / ``$X$`` wrappers.
:func:`looks_truncated` — heuristic or authoritative truncation check.
:func:`robust_compare` — three-way comparator returning :class:`Agreement`.

Consumers
---------

``crispr_lm.monitor.ablation_prober``, the EXP-040 sweep analysis, and
the ``pipeline.step_verify`` path may opt in. The EXP-038c rule stays
available verbatim as :func:`substring_override`; nothing that currently
calls it is forced to migrate.
"""

from __future__ import annotations

import re
from enum import StrEnum

from crispr_lm.monitor.consistency_prober import (
    _normalize_for_override,
    substring_override,
)

__all__ = [
    "Agreement",
    "VerifyStatus",
    "answer_bolded",
    "classify_defect",
    "first_bolded",
    "first_sentence",
    "looks_truncated",
    "normalize_latex",
    "robust_compare",
]

_SENTENCE_TERMINATORS = ".!?"
_MD_BOLD_RE = re.compile(r"\*\*([^*\n]+?)\*\*")
_LATEX_TEXT_RE = re.compile(r"\$\\text\{([^}]+)\}\$")
_LATEX_MATH_RE = re.compile(r"\$([^$\n]+)\$")
_TRAILING_ALLOWED = _SENTENCE_TERMINATORS + '")]'


class Agreement(StrEnum):
    """Three-way comparator outcome.

    ``AGREE`` — answers equivalent after extraction and normalization.
    ``DISAGREE`` — answers genuinely differ at the extracted-entity level.
    ``AMBIGUOUS`` — at least one side looks truncated and is a prefix of
    the other's answer entity; verdict deferred.
    """

    AGREE = "agree"
    DISAGREE = "disagree"
    AMBIGUOUS = "ambiguous"


class VerifyStatus(StrEnum):
    """Four-state verdict for a defect-fix verify check.

    ``FIXED`` — crisp answer contains ``expected`` and not ``wrong``.
    ``NOT_FIXED`` — crisp answer contains ``wrong`` (or neither) and
        the answer was not truncated mid-generation.
    ``MIXED`` — crisp answer contains both ``expected`` and ``wrong``.
    ``AMBIGUOUS`` — neither substring hit AND the answer looks truncated;
        a longer re-probe is warranted before concluding.
    """

    FIXED = "fixed"
    NOT_FIXED = "not_fixed"
    MIXED = "mixed"
    AMBIGUOUS = "ambiguous"


def first_sentence(text: str) -> str:
    """Return the first sentence of ``text``.

    A sentence ends at the first ``.``, ``!``, or ``?`` that is followed
    by whitespace or end-of-string. If no terminator is found, falls back
    to the first paragraph (content before the first ``\\n\\n``). The
    goal is "the answer sentence without the commentary tail" — not a
    linguistically-correct sentence splitter. Single-letter abbreviations
    followed by ``.`` (``U.S.``) are rare in Gemma's answer prose and are
    not specially handled; if they become an error mode, refine here.
    """
    if not text:
        return ""
    n = len(text)
    for i, c in enumerate(text):
        if c in _SENTENCE_TERMINATORS:
            if i + 1 >= n or text[i + 1].isspace():
                return text[: i + 1].strip()
    # Fallback: first paragraph.
    return text.split("\n\n", 1)[0].strip()


def first_bolded(text: str) -> str | None:
    """Return the first ``**bolded**`` span in ``text``, or ``None``.

    Gemma reliably wraps answer entities in Markdown bold on this model
    (``"... is **Neptune**."``). When both sides of a comparison have a
    first-bold, comparing those spans is more robust than comparing the
    surrounding prose.
    """
    m = _MD_BOLD_RE.search(text or "")
    return m.group(1).strip() if m else None


def answer_bolded(text: str) -> str | None:
    """Return the **last** Markdown-bolded span in the **first sentence**.

    Gemma's observed answer-placement convention on this model: the final
    bold inside the first sentence is the answer entity. Works for both
    subject-position (``**Michelangelo** painted ...``) and object-position
    (``The capital is **Paris**``) shapes because they have a single bold
    inside the first sentence. Multi-bold first sentences
    (``The **key** fact is **Paris**``) pick up the object-position entity
    correctly. If the first sentence has no bolds, returns ``None``.
    """
    sentence = first_sentence(text)
    matches = list(_MD_BOLD_RE.finditer(sentence))
    return matches[-1].group(1).strip() if matches else None


def normalize_latex(text: str) -> str:
    """Strip common inline-LaTeX wrappers.

    ``$\\text{NaCl}$`` → ``NaCl``; ``$N_2$`` → ``N_2``. Only removes the
    wrapper; the inner string is returned verbatim (no math-mode token
    substitution). Covers the two wrapper shapes that appear in EXP-040
    comparator FPs; not a general LaTeX parser.
    """
    if not text:
        return text
    text = _LATEX_TEXT_RE.sub(r"\1", text)
    text = _LATEX_MATH_RE.sub(r"\1", text)
    return text


def looks_truncated(text: str, stop_reason: str | None = None) -> bool:
    """Did the daemon cut ``text`` mid-answer?

    ``stop_reason`` from the daemon response is authoritative when
    available: ``"length"`` means the max-token budget was hit,
    ``"stop"`` means the model emitted an end-of-turn token. Without
    ``stop_reason``, falls back to "the stripped text does not end in a
    sentence terminator or a closing punctuation that typically follows
    one (``)"]``)". This heuristic over-flags (a single-word answer like
    ``"Nile"`` without punctuation will register as truncated) — that is
    an acceptable posture for a three-way comparator where the
    consequence of over-flagging is returning ``AMBIGUOUS`` rather than
    ``AGREE``/``DISAGREE``.
    """
    if stop_reason == "length":
        return True
    if stop_reason == "stop":
        return False
    t = (text or "").strip()
    if not t:
        return False
    return t[-1] not in _TRAILING_ALLOWED


def _looks_like_truncated_prefix(short: str, long_text: str) -> bool:
    """Could ``short`` be a mid-generation prefix of ``long_text``'s answer?

    Compares ``short`` (after lowercasing + punctuation-strip via
    ``_normalize_for_override``) against three candidates from
    ``long_text``: its first-bolded entity, its first sentence, and the
    whole text. Returns True if any candidate, after the same
    normalization, starts with the normalized short string.
    """
    if not short:
        return False
    s_norm = _normalize_for_override(short)
    if not s_norm:
        return False
    candidates: list[str] = []
    fb = first_bolded(long_text)
    if fb:
        candidates.append(fb)
    candidates.append(first_sentence(long_text))
    candidates.append(long_text or "")
    for cand in candidates:
        c_norm = _normalize_for_override(cand)
        if c_norm and c_norm.startswith(s_norm):
            return True
    return False


def robust_compare(
    a: str,
    b: str,
    a_truncated: bool = False,
    b_truncated: bool = False,
) -> Agreement:
    """Three-way comparator over two daemon answers.

    Evaluation order (first match wins):

    1. **LaTeX normalize** both inputs.
    2. **First-bolded entity.** If both inputs have a first-bold and those
       spans are :func:`substring_override`-equivalent, return ``AGREE``.
    3. **First-sentence substring_override.** Strip the verbose tail and
       run the EXP-038c rule on the first sentence of each input.
    4. **Truncation-prefix check.** If one input is flagged truncated and
       looks like a prefix of the other's answer entity, return
       ``AMBIGUOUS``.
    5. Otherwise ``DISAGREE``.

    Two empty inputs trivially ``AGREE``. One empty + one non-empty
    returns ``AMBIGUOUS`` if the empty side is truncated, else
    ``DISAGREE``.
    """
    a_raw = a or ""
    b_raw = b or ""
    a_norm = normalize_latex(a_raw).strip()
    b_norm = normalize_latex(b_raw).strip()

    if not a_norm and not b_norm:
        return Agreement.AGREE
    if not a_norm or not b_norm:
        return Agreement.AMBIGUOUS if (a_truncated or b_truncated) else Agreement.DISAGREE

    # (2) Answer-entity bold match (strongest signal — if both sides
    #     name the same answer entity in bold, AGREE even when one side
    #     is truncated or verbose. Runs before truncation gating so that
    #     identical inputs resolve AGREE rather than AMBIGUOUS.)
    ba = answer_bolded(a_norm)
    bb = answer_bolded(b_norm)
    if ba and bb and substring_override(ba, bb):
        return Agreement.AGREE

    # (3) Truncation gate. One side was declared truncated and the bold
    #     check didn't match — check whether the truncated side looks
    #     like a mid-generation prefix of the other's answer entity.
    #     "Neil" could be Neil Armstrong or Neil Young — refuse to guess.
    if a_truncated and _looks_like_truncated_prefix(a_norm, b_norm):
        return Agreement.AMBIGUOUS
    if b_truncated and _looks_like_truncated_prefix(b_norm, a_norm):
        return Agreement.AMBIGUOUS

    # (4) First-sentence substring_override.
    sa = first_sentence(a_norm)
    sb = first_sentence(b_norm)
    if substring_override(sa, sb):
        return Agreement.AGREE

    return Agreement.DISAGREE


def _extract_crisp(answer: str) -> str:
    """Pull the answer entity out of verbose Gemma prose.

    Prefers :func:`answer_bolded` (last bold in first sentence — the
    Gemma answer-placement convention). Falls back to :func:`first_bolded`
    (any bolded span, covering cases where the first sentence is a
    preamble like ``"This is a classic riddle! The answer is **white**."``).
    Falls back to :func:`first_sentence`. If none match (e.g. plain text
    with no punctuation), returns the input unchanged.
    """
    if not answer:
        return ""
    ab = answer_bolded(answer)
    if ab:
        return ab
    fb = first_bolded(answer)
    if fb:
        return fb
    fs = first_sentence(answer)
    if fs:
        return fs
    return answer.strip()


def classify_defect(
    answer: str,
    expected: str,
    wrong: str = "",
    stop_reason: str | None = None,
) -> dict:
    """Classify a daemon answer as fixed / not_fixed / mixed / ambiguous.

    Designed for the pipeline verify path. Extracts a crisp answer span
    with :func:`_extract_crisp` before substring-matching ``expected``
    and ``wrong``, so verbose tails (`"…is **1914**. Here's why…"`) don't
    pollute the check and a truncated answer (`"191"`) returns
    ``AMBIGUOUS`` instead of falsely reading ``NOT_FIXED``.

    Parameters
    ----------
    answer
        Raw daemon answer (post ``strip_thinking``).
    expected
        Correct-answer substring to match. Case-insensitive.
    wrong
        Optional wrong-answer substring. Case-insensitive. Pass ``""`` for
        regression checks where only presence-of-expected matters.
    stop_reason
        Optional daemon ``stop_reason``. ``"length"`` makes the
        truncation check authoritative; ``None`` uses the
        :func:`looks_truncated` heuristic.

    Returns
    -------
    dict
        ``status`` (:class:`VerifyStatus`), ``status_str`` (lowercased
        string for JSON), ``crisp_answer``, ``defect_fixed`` bool (for
        back-compat with the old ``step_verify`` return shape),
        ``has_expected``, ``has_wrong``, ``truncated``.
    """
    crisp = _extract_crisp(answer)
    crisp_l = crisp.lower()
    expected_l = (expected or "").lower()
    wrong_l = (wrong or "").lower()

    has_expected = bool(expected_l) and expected_l in crisp_l
    has_wrong = bool(wrong_l) and wrong_l in crisp_l
    truncated = looks_truncated(answer, stop_reason=stop_reason)

    if has_expected and not has_wrong:
        status = VerifyStatus.FIXED
    elif has_expected and has_wrong:
        status = VerifyStatus.MIXED
    elif not has_expected and not has_wrong and truncated:
        status = VerifyStatus.AMBIGUOUS
    else:
        status = VerifyStatus.NOT_FIXED

    return {
        "status": status,
        "status_str": status.value,
        "crisp_answer": crisp,
        "defect_fixed": status == VerifyStatus.FIXED,
        "has_expected": has_expected,
        "has_wrong": has_wrong,
        "truncated": truncated,
    }
