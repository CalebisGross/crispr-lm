"""EXP-038c: evaluate the digit-word normalizer pre-pass on the calibration set.

Builds on EXP-038b by adding a deterministic number-word → digit-string
pre-pass *before* the substring override. Rule is frozen in
``crispr_lm.monitor.consistency_prober`` (EXP-038c pre-reg); this script
imports that module so the evaluation targets the shipping code path.

Comparison conditions (all at θ=0.75, bge-small-en-v1.5, same sha256-locked
200-pair set):

- **baseline_cosine:** θ only (EXP-038 baseline).
- **b_override_only:** EXP-038b rule — substring override using just
  ``_normalize_for_override`` (no digit-word pre-pass).
- **c_digit_word:**   EXP-038c rule — substring override using the
  digit-word pre-pass + ``_normalize_for_override`` (shipping path).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from crispr_lm.monitor.consistency_prober import (
    MIN_SUBSTRING_LEN,
    _normalize_for_override,
    substring_override,
)

HERE = Path(__file__).resolve().parent
PAIRS_PATH = HERE / "pairs.json"
RESULTS_DIR = HERE / "results"

THETA = 0.75


def substring_override_b_only(a: str, b: str) -> bool:
    """EXP-038b substring rule: normalize + substring check, no digit-word pre-pass."""
    na, nb = _normalize_for_override(a), _normalize_for_override(b)
    if len(na) < MIN_SUBSTRING_LEN or len(nb) < MIN_SUBSTRING_LEN:
        return False
    return na in nb or nb in na


def classify_fp_mode(a: str, b: str) -> str:
    """Mutually-exclusive FP bucket (same order as EXP-038b)."""
    if substring_override_b_only(a, b):
        return "substring"
    digit_words = {
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
        "million",
        "billion",
    }
    toks_a = set(_normalize_for_override(a).replace("-", " ").split())
    toks_b = set(_normalize_for_override(b).replace("-", " ").split())
    has_digit_a = any(any(c.isdigit() for c in tok) for tok in toks_a)
    has_digit_b = any(any(c.isdigit() for c in tok) for tok in toks_b)
    has_word_a = bool(toks_a & digit_words)
    has_word_b = bool(toks_b & digit_words)
    if (has_digit_a and has_word_b) or (has_digit_b and has_word_a):
        return "digit_vs_wordform"
    la = len(_normalize_for_override(a).split())
    lb = len(_normalize_for_override(b).split())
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
    override_fn,
    label: str,
) -> dict:
    tp = fn = fp = tn = 0
    residual_fp_modes: dict[str, int] = {}
    overridden_pos = 0  # equivalent pairs caught by override (intended)
    overridden_neg = 0  # inconsistent pairs caught by override (collateral)
    collateral_examples: list[dict] = []

    for i, p in enumerate(pairs):
        ground_positive = p["label"] == "inconsistent"
        overridden = override_fn is not None and override_fn(p["answer_a"], p["answer_b"])
        if overridden:
            if ground_positive:
                overridden_neg += 1
                collateral_examples.append(
                    {
                        "defect_id": p["defect_id"],
                        "answer_a": p["answer_a"],
                        "answer_b": p["answer_b"],
                        "label": p["label"],
                    }
                )
            else:
                overridden_pos += 1
            predicted_inconsistent = False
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
    rec_neg = tn / n_neg if n_neg else 0.0
    prec_neg = tn / (tn + fn) if (tn + fn) else 0.0
    macro_f1 = 0.5 * (_f1(prec_pos, tpr) + _f1(prec_neg, rec_neg))

    return {
        "label": label,
        "theta": theta,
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
        "collateral_examples": collateral_examples,
    }


def diff_collapsed(
    pairs: list[dict],
    baseline_fn,
    treatment_fn,
) -> dict[str, list[dict]]:
    """Per-pair deltas between baseline and treatment overrides.

    Returns pairs newly collapsed by treatment (good when equivalent, bad when inconsistent).
    """
    newly_collapsed: list[dict] = []
    newly_uncollapsed: list[dict] = []
    for p in pairs:
        b = baseline_fn(p["answer_a"], p["answer_b"])
        t = treatment_fn(p["answer_a"], p["answer_b"])
        if t and not b:
            newly_collapsed.append(
                {
                    "defect_id": p["defect_id"],
                    "label": p["label"],
                    "answer_a": p["answer_a"],
                    "answer_b": p["answer_b"],
                }
            )
        elif b and not t:
            newly_uncollapsed.append(
                {
                    "defect_id": p["defect_id"],
                    "label": p["label"],
                    "answer_a": p["answer_a"],
                    "answer_b": p["answer_b"],
                }
            )
    return {"newly_collapsed": newly_collapsed, "newly_uncollapsed": newly_uncollapsed}


def pick_verdict(exp038b: dict, exp038c: dict) -> dict:
    """Pre-registered decision function for EXP-038c (vs EXP-038b baseline).

    CONFIRMED: FPR ≤5% AND TPR drop ≤1pp AND ≥6 of the 10 digit-vs-wordform
               EXP-038b FPs collapse AND 0 collateral.
    PARTIAL:   FPR ∈ (5%, 10%] AND TPR drop ≤3pp AND 0 collateral.
    REFUTED:   FPR >10% OR TPR drops >3pp OR any collateral.
    """
    fpr_c = exp038c["fpr"]
    d_tpr = exp038b["tpr"] - exp038c["tpr"]
    collateral = exp038c["overridden_inconsistent"]
    b_digit = exp038b["residual_fp_modes"].get("digit_vs_wordform", 0)
    c_digit = exp038c["residual_fp_modes"].get("digit_vs_wordform", 0)
    digit_killed = b_digit - c_digit

    reason_parts = []
    if collateral > 0:
        reason_parts.append(f"collateral={collateral}>0")
    if d_tpr > 0.03:
        reason_parts.append(f"tpr_drop={d_tpr:.3f}>0.03")
    if fpr_c > 0.10:
        reason_parts.append(f"fpr={fpr_c:.3f}>0.10")

    if collateral > 0 or d_tpr > 0.03 or fpr_c > 0.10:
        verdict = "REFUTED"
    elif fpr_c <= 0.05 and d_tpr <= 0.01 and digit_killed >= 6:
        verdict = "CONFIRMED"
    else:
        verdict = "PARTIAL"
    return {
        "verdict": verdict,
        "fpr_c": fpr_c,
        "tpr_drop": d_tpr,
        "digit_vs_wordform_killed": digit_killed,
        "collateral": collateral,
        "reason_parts": reason_parts,
    }


def main() -> None:
    manifest = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))
    pairs = manifest["pairs"]
    sha256 = manifest["sha256"]
    encoder = manifest["encoder"]

    print(f"EXP-038c: digit-word normalizer pre-pass on {len(pairs)} pairs")
    print(f"  pairs sha256: {sha256[:16]}...  encoder: {encoder}")

    t0 = time.time()
    emb = encode_pairs(pairs, encoder)
    sims = np.sum(emb[0::2] * emb[1::2], axis=1)
    encode_s = time.time() - t0
    print(f"  encode: {encode_s:.2f}s")

    baseline_cosine = evaluate(pairs, sims, THETA, override_fn=None, label="baseline (θ=0.75)")
    exp038b = evaluate(
        pairs,
        sims,
        THETA,
        override_fn=substring_override_b_only,
        label="+ EXP-038b substring override",
    )
    exp038c = evaluate(
        pairs, sims, THETA, override_fn=substring_override, label="+ EXP-038c digit-word normalizer"
    )

    print()
    print("  setting                                       TP  FN  FP  TN   TPR    FPR    macroF1")
    for row in (baseline_cosine, exp038b, exp038c):
        print(
            f"  {row['label']:46s}  {row['tp']:3d} {row['fn']:3d} {row['fp']:3d} {row['tn']:3d}  "
            f"{row['tpr']:.3f}  {row['fpr']:.3f}  {row['macro_f1']:.3f}"
        )

    delta = diff_collapsed(pairs, substring_override_b_only, substring_override)

    print()
    print(f"  pairs newly collapsed by EXP-038c:   {len(delta['newly_collapsed'])}")
    print(f"  pairs newly un-collapsed by EXP-038c: {len(delta['newly_uncollapsed'])}")
    if delta["newly_collapsed"]:
        print("  newly-collapsed pairs (label + answers):")
        for x in delta["newly_collapsed"][:30]:
            print(f"    [{x['defect_id']}] ({x['label']}) A={x['answer_a']!r}  B={x['answer_b']!r}")
    if delta["newly_uncollapsed"]:
        print("  newly-un-collapsed pairs (regressions):")
        for x in delta["newly_uncollapsed"]:
            print(f"    [{x['defect_id']}] ({x['label']}) A={x['answer_a']!r}  B={x['answer_b']!r}")

    print()
    print(f"  residual FP modes baseline_cosine: {baseline_cosine['residual_fp_modes']}")
    print(f"  residual FP modes EXP-038b:        {exp038b['residual_fp_modes']}")
    print(f"  residual FP modes EXP-038c:        {exp038c['residual_fp_modes']}")
    print(f"  EXP-038c collateral (inconsistent collapsed): {exp038c['overridden_inconsistent']}")

    v = pick_verdict(exp038b, exp038c)
    print()
    print(
        f"  deltas vs EXP-038b: FPR {exp038b['fpr']:.3f} → {exp038c['fpr']:.3f} "
        f"({exp038c['fpr'] - exp038b['fpr']:+.3f}); "
        f"TPR {exp038b['tpr']:.3f} → {exp038c['tpr']:.3f} "
        f"({exp038c['tpr'] - exp038b['tpr']:+.3f}); "
        f"macro-F1 {exp038b['macro_f1']:.3f} → {exp038c['macro_f1']:.3f} "
        f"({exp038c['macro_f1'] - exp038b['macro_f1']:+.3f})"
    )
    print(f"  digit-vs-wordform FPs killed by EXP-038c: {v['digit_vs_wordform_killed']}")
    print(f"  verdict: {v['verdict']}  (reasons: {v['reason_parts'] or 'n/a'})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp038c_{stamp}.json"
    out = {
        "experiment": "EXP-038c",
        "date": time.strftime("%Y-%m-%d"),
        "encoder": encoder,
        "pairs_sha256": sha256,
        "theta": THETA,
        "baseline_cosine": baseline_cosine,
        "exp038b_override": exp038b,
        "exp038c_digit_word": exp038c,
        "delta_vs_exp038b": {
            "fpr": exp038c["fpr"] - exp038b["fpr"],
            "tpr": exp038c["tpr"] - exp038b["tpr"],
            "macro_f1": exp038c["macro_f1"] - exp038b["macro_f1"],
            "newly_collapsed": delta["newly_collapsed"],
            "newly_uncollapsed": delta["newly_uncollapsed"],
        },
        "verdict_detail": v,
        "verdict": v["verdict"],
        "encode_s": encode_s,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
