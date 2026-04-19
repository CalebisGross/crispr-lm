"""EXP-034: Sentence Embeddings as Router Features.

Swap EXP-033b's TF-IDF features for sentence-transformers MiniLM-L6-v2
embeddings. Keep LogReg head, data split, and negatives identical.
Sweep N_train in {3, 5, 10, 15} and evaluate under both abs@0.35 and
margin=0.02 (from EXP-033d).

Pre-registered in experiments/registry.md EXP-034.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp034_sentence_embeddings.run_exp034
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from studies.exp033b_paraphrase_volume.run_exp033b import (
    NEGATIVES_HELD_OUT,
    NEGATIVES_TRAIN,
    NONE_LABEL,
    build_test_set,
    build_training_set,
    deterministic_split,
    load_library,
)
from studies.exp033d_margin_threshold.run_exp033d import (
    BASELINE_ABS035,
    route_relative_margin,
)

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
N_TRAIN_SWEEP = [3, 5, 10, 15]
MARGIN = 0.02
ABS_THRESHOLD = 0.35
RANDOM_STATE = 42


def encode(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    return np.asarray(
        model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False),
        dtype=np.float32,
    )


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
        label, _top, gap = route_relative_margin(row, classes, margin)
        labels.append(label)
        gaps.append(gap)
    return labels, gaps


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


def metric_row(y_true: list[int], y_pred: list[int], n_pos: int, n_neg: int, id_to_topic) -> dict:
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    pos = sum(1 for t, p in zip(y_true, y_pred) if t != NONE_LABEL and t == p) / n_pos
    neg = sum(1 for t, p in zip(y_true, y_pred) if t == NONE_LABEL and p == NONE_LABEL) / n_neg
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


def classify_verdict(sweep: dict[int, dict]) -> str:
    r5 = sweep.get(5, {}).get("margin", {})
    if not r5:
        return "INCONCLUSIVE"

    f1 = r5["macro_f1"]
    pos = r5["pos_acc"]
    neg = r5["neg_acc"]

    if f1 >= 0.90 and pos >= 0.90 and neg >= 0.90:
        return "CONFIRMED_STRONG"
    if f1 >= 0.85 and pos >= 0.85 and neg >= 0.85:
        return "CONFIRMED"

    # PARTIAL: at N=15, beats or matches TF-IDF baselines (EXP-033b abs@0.35 or EXP-033d margin=0.02).
    r15 = sweep.get(15, {}).get("margin", {})
    tfidf_d = {"pos_acc": 0.943, "neg_acc": 0.850, "macro_f1": 0.920}
    if r15 and (
        (r15["pos_acc"] >= tfidf_d["pos_acc"] and r15["neg_acc"] >= tfidf_d["neg_acc"])
        or r15["macro_f1"] > tfidf_d["macro_f1"]
    ):
        return "PARTIAL"
    return "REFUTED"


def main() -> dict:
    defects = load_library()
    assert len(defects) == 7

    split = deterministic_split(defects)
    id_to_topic = {did: rec["topic"] for did, rec in split.items()}
    test_x, test_y = build_test_set(split)
    n_pos = sum(1 for y in test_y if y != NONE_LABEL)
    n_neg = sum(1 for y in test_y if y == NONE_LABEL)
    print(f"[exp034] test: {n_pos} positives + {n_neg} negatives = {len(test_x)}")
    print(f"[exp034] loading encoder: {MODEL_NAME}")

    t_enc0 = time.time()
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    # Precompute test embeddings once (test set fixed across sweep).
    test_emb = encode(model, test_x)
    print(f"[exp034] encoder + test embeddings in {time.time() - t_enc0:.2f}s  dim={test_emb.shape[1]}")

    sweep_results: dict[int, dict] = {}
    print(f"\n{'N_tr':>4}  {'rule':>7}  {'macro_F1':>9}  {'pos_acc':>8}  {'neg_acc':>8}  "
          f"{'miss':>5}  {'fp':>4}  {'intra':>5}  {'inter':>5}")

    for n_train in N_TRAIN_SWEEP:
        train_x, train_y = build_training_set(split, n_train)
        train_emb = encode(model, train_x)

        t0 = time.time()
        clf = LogisticRegression(
            C=1.0, max_iter=500, random_state=RANDOM_STATE, solver="lbfgs"
        )
        clf.fit(train_emb, train_y)
        fit_seconds = time.time() - t0
        train_acc = float(clf.score(train_emb, train_y))

        probs = clf.predict_proba(test_emb)
        classes = clf.classes_

        y_abs = predict_abs(probs, classes, ABS_THRESHOLD)
        y_margin, gaps = predict_margin(probs, classes, MARGIN)

        abs_row = metric_row(test_y, y_abs, n_pos, n_neg, id_to_topic)
        margin_row = metric_row(test_y, y_margin, n_pos, n_neg, id_to_topic)

        pos_gaps = [g for t, g in zip(test_y, gaps) if t != NONE_LABEL]
        neg_gaps = [g for t, g in zip(test_y, gaps) if t == NONE_LABEL]

        # Failures (under margin rule).
        failures = []
        for i, (t, p, g) in enumerate(zip(test_y, y_margin, gaps)):
            if t != p:
                failures.append({
                    "prompt": test_x[i],
                    "true": t,
                    "predicted": p,
                    "gap": float(g),
                })

        sweep_results[n_train] = {
            "n_train_per_defect": n_train,
            "n_train_total": len(train_x),
            "fit_seconds": fit_seconds,
            "train_accuracy": train_acc,
            "abs_0.35": abs_row,
            "margin": margin_row,
            "pos_gap_median": float(np.median(pos_gaps)) if pos_gaps else 0.0,
            "neg_gap_median": float(np.median(neg_gaps)) if neg_gaps else 0.0,
            "failures_margin": failures,
        }

        print(f"  {n_train:>4}  abs@.35  {abs_row['macro_f1']:>9.3f}  "
              f"{abs_row['pos_acc']:>8.3f}  {abs_row['neg_acc']:>8.3f}  "
              f"{abs_row['missed']:>5}  {abs_row['false_positive']:>4}  "
              f"{abs_row['intra_topic']:>5}  {abs_row['inter_topic']:>5}")
        print(f"  {n_train:>4}  marg.02  {margin_row['macro_f1']:>9.3f}  "
              f"{margin_row['pos_acc']:>8.3f}  {margin_row['neg_acc']:>8.3f}  "
              f"{margin_row['missed']:>5}  {margin_row['false_positive']:>4}  "
              f"{margin_row['intra_topic']:>5}  {margin_row['inter_topic']:>5}")

    verdict = classify_verdict(sweep_results)

    summary = {
        "experiment": "EXP-034",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "encoder": MODEL_NAME,
            "n_train_sweep": N_TRAIN_SWEEP,
            "abs_threshold": ABS_THRESHOLD,
            "margin_threshold": MARGIN,
            "k_defects": 7,
            "n_negatives_train": len(NEGATIVES_TRAIN),
            "n_negatives_held_out": len(NEGATIVES_HELD_OUT),
            "random_state": RANDOM_STATE,
            "embedding_dim": int(test_emb.shape[1]),
        },
        "baseline_tfidf_exp033b_exp033d": {
            "exp033b_abs035_N15": BASELINE_ABS035,
            "exp033d_margin002_N15": {"pos_acc": 0.943, "neg_acc": 0.850, "macro_f1": 0.920},
        },
        "sweep_results": {str(k): v for k, v in sweep_results.items()},
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"exp034_{ts}.json"
    latest = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print(f"VERDICT: {verdict}")
    print(f"saved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
