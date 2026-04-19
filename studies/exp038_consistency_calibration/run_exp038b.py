"""EXP-038b: evaluate the substring-override filter on the calibration set.

Replays the EXP-038 sweep with an additional first-pass filter:

  if substring_override(answer_a, answer_b):
      predict "equivalent"  (short-circuit, skip cosine)
  else:
      predict "inconsistent" iff cosine(a, b) < θ

Measures the override's impact on macro-F1, TPR, FPR, and per-FP-mode
residual errors. Reuses the same sha256-locked 200-pair set so results are
directly comparable to ``exp038_20260419_164443.json``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS_PATH = HERE / "pairs.json"
RESULTS_DIR = HERE / "results"

THETA = 0.75  # EXP-038 best-θ; we're augmenting, not resweeping

# Frozen from EXP-038b pre-registration. Any change to this rule invalidates
# the experiment — re-pre-register as EXP-038c.
_BRACKET_PUNCT = re.compile(r"[()\[\].,;:]")
_WHITESPACE = re.compile(r"\s+")
MIN_SUBSTRING_LEN = 2


def normalize(s: str) -> str:
    """Frozen normalization per EXP-038b pre-reg.

    Lowercases, strips bracket/punctuation chars, collapses whitespace.
    No digit-word, synonym, or semantic normalization (out of scope for
    this experiment; see EXP-038c).
    """
    s = s.lower().strip()
    s = _BRACKET_PUNCT.sub(" ", s)
    s = _WHITESPACE.sub(" ", s).strip()
    return s


def substring_override(a: str, b: str) -> bool:
    """Return True if normalized a ⊂ normalized b (or vice versa).

    Requires both normalized strings to be ≥ ``MIN_SUBSTRING_LEN`` characters
    to avoid pathological one-char matches. Matches both directions.
    """
    na, nb = normalize(a), normalize(b)
    if len(na) < MIN_SUBSTRING_LEN or len(nb) < MIN_SUBSTRING_LEN:
        return False
    return na in nb or nb in na


def classify_fp_mode(a: str, b: str) -> str:
    """Qualitative bucket for a residual false positive after EXP-038b.

    Mutually exclusive in this order so each FP maps to exactly one bucket:
    substring > digit-vs-wordform > short-vs-verbose > other.
    """
    if substring_override(a, b):
        return "substring"  # caught by override; shouldn't appear post-filter
    # Digit-vs-wordform: one side has digits, the other has number words.
    digit_words = {
        "zero", "one", "two", "three", "four", "five", "six", "seven",
        "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
        "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
        "hundred", "thousand",
    }
    toks_a = set(normalize(a).split())
    toks_b = set(normalize(b).split())
    has_digit_a = any(tok.isdigit() or any(c.isdigit() for c in tok) for tok in toks_a)
    has_digit_b = any(tok.isdigit() or any(c.isdigit() for c in tok) for tok in toks_b)
    has_word_a = bool(toks_a & digit_words)
    has_word_b = bool(toks_b & digit_words)
    if (has_digit_a and has_word_b) or (has_digit_b and has_word_a):
        return "digit_vs_wordform"
    # Short-vs-verbose: one side is <= 5 tokens AND the other is >= 2x length.
    la, lb = len(toks_a), len(toks_b)
    if la and lb and (min(la, lb) <= 5) and (max(la, lb) >= 2 * min(la, lb)):
        return "short_vs_verbose"
    return "other"


def encode_pairs(pairs: list[dict], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts: list[str] = []
    for p in pairs:
        texts.append(p["answer_a"])
        texts.append(p["answer_b"])
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb)


def evaluate(
    pairs: list[dict],
    sims: np.ndarray,
    theta: float,
    override: bool,
) -> dict:
    tp = fn = fp = tn = 0
    residual_fp_modes: dict[str, int] = {}
    overridden_pos = 0  # equivalent pairs caught by the override (intended)
    overridden_neg = 0  # inconsistent pairs caught by the override (bad)

    for i, p in enumerate(pairs):
        label = p["label"]  # "inconsistent" | "equivalent"
        ground_positive = label == "inconsistent"

        if override and substring_override(p["answer_a"], p["answer_b"]):
            predicted_inconsistent = False
            if ground_positive:
                overridden_neg += 1  # override wrongly suppressed a real inconsistency
            else:
                overridden_pos += 1
        else:
            predicted_inconsistent = sims[i] < theta

        if predicted_inconsistent and ground_positive:
            tp += 1
        elif predicted_inconsistent and not ground_positive:
            fp += 1
            mode = classify_fp_mode(p["answer_a"], p["answer_b"])
            residual_fp_modes[mode] = residual_fp_modes.get(mode, 0) + 1
        elif not predicted_inconsistent and ground_positive:
            fn += 1
        else:
            tn += 1

    n_pos = tp + fn
    n_neg = fp + tn
    tpr = tp / n_pos if n_pos else 0.0
    fpr = fp / n_neg if n_neg else 0.0

    def _f1(p: float, r: float) -> float:
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    prec_pos = tp / (tp + fp) if (tp + fp) else 0.0
    prec_neg = tn / (tn + fn) if (tn + fn) else 0.0
    macro_f1 = 0.5 * (_f1(prec_pos, tpr) + _f1(prec_neg, tn / n_neg if n_neg else 0.0))

    return {
        "theta": theta,
        "override": override,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "tpr": tpr,
        "fpr": fpr,
        "macro_f1": macro_f1,
        "overridden_equivalent": overridden_pos,
        "overridden_inconsistent": overridden_neg,
        "residual_fp_modes": residual_fp_modes,
    }


def pick_verdict(base: dict, with_override: dict) -> str:
    """Map deltas to pre-registered bands.

    CONFIRMED: FPR drops ≥5pp AND TPR drops ≤2pp.
    PARTIAL:   FPR drops 2-5pp AND TPR drops ≤3pp.
    REFUTED:   FPR drops <2pp OR TPR drops >3pp.
    """
    d_fpr = base["fpr"] - with_override["fpr"]  # positive == FPR went DOWN
    d_tpr = base["tpr"] - with_override["tpr"]  # positive == TPR went DOWN
    if d_fpr >= 0.05 and d_tpr <= 0.02:
        return "CONFIRMED"
    if d_fpr >= 0.02 and d_tpr <= 0.03:
        return "PARTIAL"
    return "REFUTED"


def main() -> None:
    manifest = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))
    pairs = manifest["pairs"]
    sha256 = manifest["sha256"]
    encoder = manifest["encoder"]

    print(f"EXP-038b: substring-override filter on {len(pairs)} pairs")
    print(f"  pairs sha256: {sha256[:16]}...  encoder: {encoder}")

    t0 = time.time()
    emb = encode_pairs(pairs, encoder)
    sims = np.sum(emb[0::2] * emb[1::2], axis=1)
    encode_s = time.time() - t0
    print(f"  encode: {encode_s:.2f}s")

    baseline = evaluate(pairs, sims, THETA, override=False)
    with_override = evaluate(pairs, sims, THETA, override=True)

    print()
    print("  setting                TP  FN  FP  TN   TPR    FPR    macroF1")
    for label, row in [("baseline (θ=0.75)", baseline), ("+ substring override", with_override)]:
        print(
            f"  {label:22s}  {row['tp']:3d} {row['fn']:3d} {row['fp']:3d} {row['tn']:3d}  "
            f"{row['tpr']:.3f}  {row['fpr']:.3f}  {row['macro_f1']:.3f}"
        )

    print()
    print(
        f"  override stats: caught {with_override['overridden_equivalent']} equivalent pairs (intended)"
        f", {with_override['overridden_inconsistent']} inconsistent pairs (collateral)"
    )
    print(f"  residual FP modes (post-override): {with_override['residual_fp_modes']}")
    print(f"  baseline FP modes (pre-override):  {baseline['residual_fp_modes']}")

    d_fpr = baseline["fpr"] - with_override["fpr"]
    d_tpr = baseline["tpr"] - with_override["tpr"]
    d_f1 = with_override["macro_f1"] - baseline["macro_f1"]
    verdict = pick_verdict(baseline, with_override)
    print()
    print(
        f"  deltas: FPR {baseline['fpr']:.3f} → {with_override['fpr']:.3f} "
        f"({-d_fpr:+.3f}); TPR {baseline['tpr']:.3f} → {with_override['tpr']:.3f} "
        f"({-d_tpr:+.3f}); macro-F1 {baseline['macro_f1']:.3f} → {with_override['macro_f1']:.3f} "
        f"({d_f1:+.3f})"
    )
    print(f"  verdict: {verdict}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp038b_{stamp}.json"
    out = {
        "experiment": "EXP-038b",
        "date": time.strftime("%Y-%m-%d"),
        "encoder": encoder,
        "pairs_sha256": sha256,
        "theta": THETA,
        "baseline": baseline,
        "with_override": with_override,
        "deltas": {
            "fpr": -d_fpr,
            "tpr": -d_tpr,
            "macro_f1": d_f1,
        },
        "verdict": verdict,
        "encode_s": encode_s,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
