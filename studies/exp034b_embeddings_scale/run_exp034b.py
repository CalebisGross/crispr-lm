"""EXP-034b: Sentence Embeddings at k=50 Scale.

Reuses the EXP-033-lite 50-defect library and 5-train/2-test split.
Swaps TF-IDF features for sentence-transformers all-MiniLM-L6-v2
embeddings. Evaluates at k in {7, 15, 30, 50} under both abs@0.35 and
margin=0.02. Direct apples-to-apples vs EXP-033-lite.

Pre-registered in experiments/registry.md EXP-034b.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp034b_embeddings_scale.run_exp034b
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from studies.exp033_classifier_scale.run_exp033 import (
    NEGATIVES_HELD_OUT,
    NEGATIVES_TRAIN,
    NONE_LABEL,
    N_TEST_PARAPHRASES,
    N_TRAIN_PARAPHRASES,
    build_split,
    topic_map,
)

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
LIBRARY_PATH = (
    Path(__file__).parent.parent / "exp033_classifier_scale" / "defect_library.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SCALES = [7, 15, 30, 50]
MARGIN = 0.02
ABS_THRESHOLD = 0.35
RANDOM_STATE = 42

# EXP-033-lite baselines for comparison (TF-IDF + LR, same split).
TFIDF_BASELINE = {
    7:  {"macro_f1": 0.178, "pos_abs035": 0.071, "pos_argmax": 0.429, "neg_abs035": 1.000, "neg_argmax": 1.000},
    15: {"macro_f1": 0.036, "pos_abs035": 0.000, "pos_argmax": 0.433, "neg_abs035": 1.000, "neg_argmax": 0.950},
    30: {"macro_f1": 0.078, "pos_abs035": 0.050, "pos_argmax": 0.700, "neg_abs035": 1.000, "neg_argmax": 0.800},
    50: {"macro_f1": 0.032, "pos_abs035": 0.020, "pos_argmax": 0.740, "neg_abs035": 1.000, "neg_argmax": 0.750},
}


def load_library() -> list[dict]:
    return json.loads(LIBRARY_PATH.read_text())["defects"]


def encode(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    return np.asarray(
        model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        ),
        dtype=np.float32,
    )


def route_relative_margin(
    probs: np.ndarray, classes: np.ndarray, margin: float
) -> tuple[int, float]:
    top_all = int(np.argmax(probs))
    if int(classes[top_all]) == NONE_LABEL:
        return NONE_LABEL, 0.0
    nonnone_mask = classes != NONE_LABEL
    nonnone_probs = probs[nonnone_mask]
    nonnone_classes = classes[nonnone_mask]
    order = np.argsort(nonnone_probs)[::-1]
    p1 = float(nonnone_probs[order[0]])
    p2 = float(nonnone_probs[order[1]]) if len(order) > 1 else 0.0
    if (p1 - p2) < margin:
        return NONE_LABEL, p1 - p2
    return int(nonnone_classes[order[0]]), p1 - p2


def predict_abs(probs: np.ndarray, classes: np.ndarray, threshold: float) -> list[int]:
    out = []
    for row in probs:
        top = int(np.argmax(row))
        label = int(classes[top])
        conf = float(row[top])
        if label == NONE_LABEL or conf < threshold:
            out.append(NONE_LABEL)
        else:
            out.append(label)
    return out


def predict_margin(probs: np.ndarray, classes: np.ndarray, margin: float) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    gaps: list[float] = []
    for row in probs:
        label, gap = route_relative_margin(row, classes, margin)
        labels.append(label)
        gaps.append(gap)
    return labels, gaps


def predict_argmax(probs: np.ndarray, classes: np.ndarray) -> list[int]:
    return [int(classes[int(np.argmax(row))]) for row in probs]


def analyze(y_true: list[int], y_pred: list[int], id_to_topic: dict[int, str]) -> dict:
    intra = inter = missed = false_pos = correct = 0
    for t, p in zip(y_true, y_pred):
        if t == p:
            correct += 1
            continue
        if t == NONE_LABEL and p != NONE_LABEL:
            false_pos += 1
        elif t != NONE_LABEL and p == NONE_LABEL:
            missed += 1
        elif t != NONE_LABEL and p != NONE_LABEL:
            if id_to_topic.get(t) == id_to_topic.get(p):
                intra += 1
            else:
                inter += 1
    return {
        "correct": correct,
        "intra_topic_confusion": intra,
        "inter_topic_confusion": inter,
        "missed_to_none": missed,
        "false_positive_from_none": false_pos,
    }


def metric_row(y_true: list[int], y_pred: list[int], n_pos: int, n_neg: int, id_to_topic: dict) -> dict:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    pos = sum(1 for t, p in zip(y_true, y_pred) if t != NONE_LABEL and t == p) / n_pos if n_pos else 0.0
    neg = sum(1 for t, p in zip(y_true, y_pred) if t == NONE_LABEL and p == NONE_LABEL) / n_neg if n_neg else 0.0
    cb = analyze(y_true, y_pred, id_to_topic)
    return {
        "macro_f1": macro_f1,
        "pos_acc": float(pos),
        "neg_acc": float(neg),
        "missed": cb["missed_to_none"],
        "false_positive": cb["false_positive_from_none"],
        "intra_topic": cb["intra_topic_confusion"],
        "inter_topic": cb["inter_topic_confusion"],
    }


def classify_verdict(scale_results: dict[int, dict]) -> str:
    r50 = scale_results.get(50, {}).get("margin")
    if not r50:
        return "INCONCLUSIVE"
    f1 = r50["macro_f1"]
    pos = r50["pos_acc"]
    neg = r50["neg_acc"]

    if f1 >= 0.90 and pos >= 0.85 and neg >= 0.85:
        return "CONFIRMED_STRONG"
    if f1 >= 0.80 and neg >= 0.80:
        return "CONFIRMED"

    beats_tfidf_all_k = all(
        scale_results[k]["margin"]["macro_f1"] > TFIDF_BASELINE[k]["macro_f1"]
        for k in SCALES
    )
    if 0.60 <= f1 < 0.80 and beats_tfidf_all_k:
        return "PARTIAL"
    if f1 < 0.60 or scale_results[50]["margin"]["macro_f1"] <= TFIDF_BASELINE[50]["macro_f1"]:
        return "REFUTED"
    return "INCONCLUSIVE"


def main() -> dict:
    defects = json.loads(LIBRARY_PATH.read_text())["defects"]
    assert len(defects) == 50
    print(f"[exp034b] library: {len(defects)} defects ({N_TRAIN_PARAPHRASES} train + "
          f"{N_TEST_PARAPHRASES} test per defect)")
    print(f"[exp034b] negatives: {len(NEGATIVES_TRAIN)} train + {len(NEGATIVES_HELD_OUT)} held-out")
    print(f"[exp034b] scales: {SCALES}  |  encoder: {MODEL_NAME}")

    t0 = time.time()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    print(f"[exp034b] encoder loaded in {time.time() - t0:.2f}s")

    # Pre-encode every unique string we'll need (all 50 defects × 7 prompts + negatives).
    all_prompts = [p for d in defects for p in d["prompts"]]
    all_neg_train = list(NEGATIVES_TRAIN)
    all_neg_held = list(NEGATIVES_HELD_OUT)

    t_enc = time.time()
    emb_prompts = encode(model, all_prompts)
    emb_neg_train = encode(model, all_neg_train)
    emb_neg_held = encode(model, all_neg_held)
    print(f"[exp034b] encoded {len(all_prompts) + len(all_neg_train) + len(all_neg_held)} "
          f"sentences in {time.time() - t_enc:.2f}s  dim={emb_prompts.shape[1]}")

    # Build (prompt_text -> embedding) map for fast lookup during per-k splits.
    prompt_to_emb: dict[str, np.ndarray] = {}
    for p, e in zip(all_prompts, emb_prompts):
        prompt_to_emb[p] = e
    neg_train_to_emb = {p: e for p, e in zip(all_neg_train, emb_neg_train)}
    neg_held_to_emb = {p: e for p, e in zip(all_neg_held, emb_neg_held)}

    def emb_for(text: str) -> np.ndarray:
        if text in prompt_to_emb:
            return prompt_to_emb[text]
        if text in neg_train_to_emb:
            return neg_train_to_emb[text]
        if text in neg_held_to_emb:
            return neg_held_to_emb[text]
        raise KeyError(f"no cached embedding for: {text!r}")

    scale_results: dict[int, dict] = {}

    print(f"\n{'k':>3}  {'rule':>7}  {'macro_F1':>9}  {'pos_acc':>8}  {'neg_acc':>8}  "
          f"{'miss':>5}  {'fp':>4}  {'intra':>5}  {'inter':>5}  {'dMF1':>6}")

    for k in SCALES:
        id_to_topic = topic_map(defects[:k])
        train_x, train_y, pos_x, pos_y, neg_x, neg_y = build_split(defects, k)

        train_emb = np.asarray([emb_for(x) for x in train_x], dtype=np.float32)
        test_x = pos_x + neg_x
        test_y = pos_y + neg_y
        test_emb = np.asarray([emb_for(x) for x in test_x], dtype=np.float32)
        n_pos = len(pos_x)
        n_neg = len(neg_x)

        t_fit = time.time()
        clf = LogisticRegression(
            C=1.0, max_iter=500, random_state=RANDOM_STATE, solver="lbfgs"
        )
        clf.fit(train_emb, train_y)
        fit_seconds = time.time() - t_fit
        train_acc = float(clf.score(train_emb, train_y))

        probs = clf.predict_proba(test_emb)
        classes = clf.classes_

        y_abs = predict_abs(probs, classes, ABS_THRESHOLD)
        y_margin, gaps = predict_margin(probs, classes, MARGIN)
        y_argmax = predict_argmax(probs, classes)

        abs_row = metric_row(test_y, y_abs, n_pos, n_neg, id_to_topic)
        margin_row = metric_row(test_y, y_margin, n_pos, n_neg, id_to_topic)
        argmax_row = metric_row(test_y, y_argmax, n_pos, n_neg, id_to_topic)

        # Failure samples under margin rule.
        failures_margin = []
        for i, (t, p, g) in enumerate(zip(test_y, y_margin, gaps)):
            if t != p:
                failures_margin.append({
                    "prompt": test_x[i],
                    "true": t,
                    "true_topic": id_to_topic.get(t) if t != NONE_LABEL else "none",
                    "predicted": p,
                    "predicted_topic": id_to_topic.get(p) if p != NONE_LABEL else "none",
                    "gap": float(g),
                })

        scale_results[k] = {
            "k": k,
            "n_train_total": len(train_x),
            "n_test_pos": n_pos,
            "n_test_neg": n_neg,
            "fit_seconds": fit_seconds,
            "train_accuracy": train_acc,
            "abs_0.35": abs_row,
            "margin": margin_row,
            "argmax": argmax_row,
            "failures_margin_first_10": failures_margin[:10],
            "tfidf_baseline": TFIDF_BASELINE[k],
        }

        delta_f1 = margin_row["macro_f1"] - TFIDF_BASELINE[k]["macro_f1"]
        print(f"  {k:>3}  abs@.35  {abs_row['macro_f1']:>9.3f}  "
              f"{abs_row['pos_acc']:>8.3f}  {abs_row['neg_acc']:>8.3f}  "
              f"{abs_row['missed']:>5}  {abs_row['false_positive']:>4}  "
              f"{abs_row['intra_topic']:>5}  {abs_row['inter_topic']:>5}  {'':>6}")
        print(f"  {k:>3}  marg.02  {margin_row['macro_f1']:>9.3f}  "
              f"{margin_row['pos_acc']:>8.3f}  {margin_row['neg_acc']:>8.3f}  "
              f"{margin_row['missed']:>5}  {margin_row['false_positive']:>4}  "
              f"{margin_row['intra_topic']:>5}  {margin_row['inter_topic']:>5}  "
              f"{delta_f1:+6.3f}")
        print(f"  {k:>3}  argmax   {argmax_row['macro_f1']:>9.3f}  "
              f"{argmax_row['pos_acc']:>8.3f}  {argmax_row['neg_acc']:>8.3f}  "
              f"{argmax_row['missed']:>5}  {argmax_row['false_positive']:>4}  "
              f"{argmax_row['intra_topic']:>5}  {argmax_row['inter_topic']:>5}  {'':>6}")

    verdict = classify_verdict(scale_results)

    summary = {
        "experiment": "EXP-034b",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "encoder": MODEL_NAME,
            "scales": SCALES,
            "n_train_paraphrases_per_defect": N_TRAIN_PARAPHRASES,
            "n_test_paraphrases_per_defect": N_TEST_PARAPHRASES,
            "abs_threshold": ABS_THRESHOLD,
            "margin_threshold": MARGIN,
            "n_negatives_train": len(NEGATIVES_TRAIN),
            "n_negatives_held_out": len(NEGATIVES_HELD_OUT),
            "random_state": RANDOM_STATE,
            "embedding_dim": int(emb_prompts.shape[1]),
        },
        "tfidf_baseline_exp033_lite": TFIDF_BASELINE,
        "scale_results": {str(k): v for k, v in scale_results.items()},
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"exp034b_{ts}.json"
    latest = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print(f"VERDICT: {verdict}")
    r50 = scale_results[50]["margin"]
    print(f"headline k=50 margin@0.02: macro_F1={r50['macro_f1']:.3f}  "
          f"pos={r50['pos_acc']:.3f}  neg={r50['neg_acc']:.3f}")
    print(f"TF-IDF baseline at k=50:  macro_F1={TFIDF_BASELINE[50]['macro_f1']:.3f}  "
          f"pos={TFIDF_BASELINE[50]['pos_abs035']:.3f}  "
          f"neg={TFIDF_BASELINE[50]['neg_abs035']:.3f}")
    print(f"delta macro_F1: {r50['macro_f1'] - TFIDF_BASELINE[50]['macro_f1']:+.3f}")
    print(f"saved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
