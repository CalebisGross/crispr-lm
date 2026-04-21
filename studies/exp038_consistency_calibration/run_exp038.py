"""EXP-038: sweep answer-similarity thresholds on the calibration set.

Loads ``pairs.json`` (100 inconsistent + 100 equivalent answer pairs),
encodes every answer once with ``BAAI/bge-small-en-v1.5``, computes cosine
similarity per pair, then sweeps θ ∈ [0.50, 0.95] step 0.05 and reports:

  - macro-F1 (inconsistent vs equivalent)
  - TPR (true-positive rate on the inconsistent label)
  - FPR (false-positive rate on the equivalent label)
  - confusion matrix at best-θ
  - full threshold-vs-F1 curve

Decision rule: ``similarity < θ`` → predicted "inconsistent".

Verdict maps to the pre-registered bands from ``experiments/registry.md``.

Deterministic. No training. Config and SHA256 printed + saved with the
results so the run is reproducible.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS_PATH = HERE / "pairs.json"
RESULTS_DIR = HERE / "results"

THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]  # 0.50..0.95

CONFIRMED_MACRO_F1 = 0.85
CONFIRMED_MAX_FPR = 0.10
PARTIAL_MIN_MACRO_F1 = 0.70


def encode_pairs(pairs: list[dict], model_name: str) -> np.ndarray:
    """Encode all unique answer strings once; return a (2N, 384) array
    aligned to (answer_a_0, answer_b_0, answer_a_1, answer_b_1, ...)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    texts: list[str] = []
    for p in pairs:
        texts.append(p["answer_a"])
        texts.append(p["answer_b"])
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb)


def compute_similarities(emb: np.ndarray) -> np.ndarray:
    """Cosine similarity per pair. ``emb`` is shape (2N, d), normalized."""
    a = emb[0::2]
    b = emb[1::2]
    return np.sum(a * b, axis=1)


def evaluate_threshold(
    sims: np.ndarray, labels: np.ndarray, theta: float
) -> dict:
    """Binary classification metrics at threshold θ.

    label = 1 → "inconsistent" (the positive class).
    predicted positive iff similarity < θ.
    """
    pred = (sims < theta).astype(int)

    tp = int(np.sum((pred == 1) & (labels == 1)))
    fn = int(np.sum((pred == 0) & (labels == 1)))
    fp = int(np.sum((pred == 1) & (labels == 0)))
    tn = int(np.sum((pred == 0) & (labels == 0)))

    n_pos = tp + fn
    n_neg = fp + tn

    tpr = tp / n_pos if n_pos else 0.0
    fpr = fp / n_neg if n_neg else 0.0
    precision_pos = tp / (tp + fp) if (tp + fp) else 0.0
    precision_neg = tn / (tn + fn) if (tn + fn) else 0.0
    recall_pos = tpr
    recall_neg = tn / n_neg if n_neg else 0.0

    def _f1(p: float, r: float) -> float:
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    f1_pos = _f1(precision_pos, recall_pos)
    f1_neg = _f1(precision_neg, recall_neg)
    macro_f1 = 0.5 * (f1_pos + f1_neg)

    return {
        "theta": theta,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "tpr": tpr,
        "fpr": fpr,
        "f1_pos": f1_pos,
        "f1_neg": f1_neg,
        "macro_f1": macro_f1,
    }


def pick_verdict(best: dict) -> str:
    mf1 = best["macro_f1"]
    fpr = best["fpr"]
    if mf1 >= CONFIRMED_MACRO_F1 and fpr <= CONFIRMED_MAX_FPR:
        return "CONFIRMED"
    if mf1 >= PARTIAL_MIN_MACRO_F1:
        return "PARTIAL"
    return "REFUTED"


def main() -> None:
    manifest = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))
    pairs = manifest["pairs"]
    sha256 = manifest["sha256"]
    encoder = manifest["encoder"]

    print(f"EXP-038: calibration on {len(pairs)} pairs (sha256 {sha256[:16]}...)")
    print(f"  encoder: {encoder}")
    print(f"  thresholds: {THRESHOLDS}")

    t0 = time.time()
    emb = encode_pairs(pairs, encoder)
    encode_s = time.time() - t0
    print(f"  encode: {encode_s:.2f}s")

    sims = compute_similarities(emb)
    labels = np.asarray([1 if p["label"] == "inconsistent" else 0 for p in pairs])

    # Per-label similarity distribution (sanity: inconsistents should
    # cluster lower, equivalents higher; overlapping tails are the reason
    # we need the sweep).
    sims_pos = sims[labels == 1]
    sims_neg = sims[labels == 0]
    print(
        f"  inconsistent sim: mean={sims_pos.mean():.3f} "
        f"median={np.median(sims_pos):.3f} "
        f"iqr=[{np.quantile(sims_pos, 0.25):.3f},{np.quantile(sims_pos, 0.75):.3f}]"
    )
    print(
        f"  equivalent   sim: mean={sims_neg.mean():.3f} "
        f"median={np.median(sims_neg):.3f} "
        f"iqr=[{np.quantile(sims_neg, 0.25):.3f},{np.quantile(sims_neg, 0.75):.3f}]"
    )

    curve = [evaluate_threshold(sims, labels, theta) for theta in THRESHOLDS]
    best = max(curve, key=lambda r: r["macro_f1"])
    verdict = pick_verdict(best)

    print()
    print("  theta   macroF1   TPR     FPR    TP  FN  FP  TN")
    for row in curve:
        print(
            f"  {row['theta']:.2f}    {row['macro_f1']:.3f}   "
            f"{row['tpr']:.3f}   {row['fpr']:.3f}  "
            f"{row['tp']:3d} {row['fn']:3d} {row['fp']:3d} {row['tn']:3d}"
        )
    print()
    print(
        f"  best: theta={best['theta']:.2f} macro-F1={best['macro_f1']:.3f} "
        f"TPR={best['tpr']:.3f} FPR={best['fpr']:.3f}"
    )
    print(f"  verdict: {verdict}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp038_{stamp}.json"
    out = {
        "experiment": "EXP-038",
        "date": time.strftime("%Y-%m-%d"),
        "encoder": encoder,
        "pairs_sha256": sha256,
        "n_pairs": len(pairs),
        "n_inconsistent": int(labels.sum()),
        "n_equivalent": int((1 - labels).sum()),
        "thresholds": THRESHOLDS,
        "curve": curve,
        "best": best,
        "verdict": verdict,
        "sim_stats": {
            "inconsistent": {
                "mean": float(sims_pos.mean()),
                "median": float(np.median(sims_pos)),
                "p25": float(np.quantile(sims_pos, 0.25)),
                "p75": float(np.quantile(sims_pos, 0.75)),
            },
            "equivalent": {
                "mean": float(sims_neg.mean()),
                "median": float(np.median(sims_neg)),
                "p25": float(np.quantile(sims_neg, 0.25)),
                "p75": float(np.quantile(sims_neg, 0.75)),
            },
        },
        "encode_s": encode_s,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out_path}")


if __name__ == "__main__":
    main()
