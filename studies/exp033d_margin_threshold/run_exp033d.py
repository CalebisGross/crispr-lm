"""EXP-033d: Relative-Margin Threshold Calibration.

Reuses the EXP-033b paraphrase library, split, and classifier at
N_train=15. Replaces the absolute-probability threshold (0.35) with a
relative-margin rule: route to argmax defect iff (p1 - p2) >= margin,
where p1 is the top non-none prob and p2 is the second-rank non-none
prob. Sweeps margin in {0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25}.

Pre-registered in experiments/registry.md EXP-033d.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp033d_margin_threshold.run_exp033d
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from studies.exp033b_paraphrase_volume.run_exp033b import (
    NEGATIVES_HELD_OUT,
    NEGATIVES_TRAIN,
    NONE_LABEL,
    build_classifier,
    build_test_set,
    build_training_set,
    deterministic_split,
    load_library,
)

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"

N_TRAIN = 15
MARGIN_SWEEP = [0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]

# Baselines for comparison (copied from EXP-033b results at N_train=15).
BASELINE_ABS035 = {"pos_acc": 0.857, "neg_acc": 0.850, "macro_f1": 0.868}
BASELINE_ARGMAX_RAW = {"pos_acc": 0.943, "neg_acc": 0.850}


def route_relative_margin(probs: np.ndarray, classes: np.ndarray, margin: float) -> tuple[int, float, float]:
    """Returns (label, top_nonnone_prob, margin_value).

    Rule:
      - If argmax over all classes is NONE -> route NONE.
      - Else let p1, p2 be top-two non-none probs. Route argmax iff p1 - p2 >= margin.
    """
    top_all = int(np.argmax(probs))
    if int(classes[top_all]) == NONE_LABEL:
        return NONE_LABEL, float(probs[top_all]), 0.0

    nonnone_mask = classes != NONE_LABEL
    nonnone_probs = probs[nonnone_mask]
    nonnone_classes = classes[nonnone_mask]
    order = np.argsort(nonnone_probs)[::-1]
    p1 = float(nonnone_probs[order[0]])
    p2 = float(nonnone_probs[order[1]]) if len(order) > 1 else 0.0
    label = int(nonnone_classes[order[0]])
    gap = p1 - p2
    if gap < margin:
        return NONE_LABEL, p1, gap
    return label, p1, gap


def predict_batch_margin(pipeline, xs: list[str], margin: float) -> tuple[list[int], list[float], list[float]]:
    probs_mat = pipeline.predict_proba(xs)
    classes = pipeline.classes_
    labels: list[int] = []
    tops: list[float] = []
    gaps: list[float] = []
    for row in probs_mat:
        label, top, gap = route_relative_margin(row, classes, margin)
        labels.append(label)
        tops.append(top)
        gaps.append(gap)
    return labels, tops, gaps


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


def pareto_dominates(a: dict, b: dict) -> bool:
    """a dominates b iff a.pos >= b.pos AND a.neg >= b.neg AND (strict in at least one)."""
    return (
        a["pos_acc"] >= b["pos_acc"]
        and a["neg_acc"] >= b["neg_acc"]
        and (a["pos_acc"] > b["pos_acc"] or a["neg_acc"] > b["neg_acc"])
    )


def classify_verdict(sweep: dict[float, dict]) -> str:
    strict_hit = any(
        r["pos_acc"] >= 0.90 and r["neg_acc"] >= 0.85 and r["macro_f1"] >= 0.90
        for r in sweep.values()
    )
    if strict_hit:
        return "CONFIRMED"
    partial = any(pareto_dominates(r, BASELINE_ABS035) for r in sweep.values())
    if partial:
        return "PARTIAL"
    return "REFUTED"


def main() -> dict:
    defects = load_library()
    assert len(defects) == 7

    split = deterministic_split(defects)
    id_to_topic = {did: rec["topic"] for did, rec in split.items()}
    train_x, train_y = build_training_set(split, N_TRAIN)
    test_x, test_y = build_test_set(split)
    n_pos = sum(1 for y in test_y if y != NONE_LABEL)
    n_neg = sum(1 for y in test_y if y == NONE_LABEL)

    print(f"[exp033d] N_train={N_TRAIN} per defect | train_rows={len(train_x)} "
          f"(incl. {len(NEGATIVES_TRAIN)} negatives)")
    print(f"[exp033d] test: {n_pos} positives + {n_neg} negatives = {len(test_x)}")

    t0 = time.time()
    pipeline = build_classifier()
    pipeline.fit(train_x, train_y)
    train_seconds = time.time() - t0
    print(f"[exp033d] trained in {train_seconds:.2f}s  train_acc={pipeline.score(train_x, train_y):.3f}")

    # Baseline at abs-threshold 0.35 for this exact pipeline, plus pure-argmax (all non-none).
    probs = pipeline.predict_proba(test_x)
    classes = pipeline.classes_

    def abs_thresh_predict(threshold: float) -> list[int]:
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

    y_abs035 = abs_thresh_predict(0.35)
    pos_abs035 = sum(1 for t, p in zip(test_y, y_abs035) if t != NONE_LABEL and t == p) / n_pos
    neg_abs035 = sum(1 for t, p in zip(test_y, y_abs035) if t == NONE_LABEL and p == NONE_LABEL) / n_neg

    # Pure argmax over all classes (none may still win).
    y_argmax_all = [int(classes[int(np.argmax(row))]) for row in probs]
    pos_argmax = sum(1 for t, p in zip(test_y, y_argmax_all) if t != NONE_LABEL and t == p) / n_pos
    neg_argmax = sum(1 for t, p in zip(test_y, y_argmax_all) if t == NONE_LABEL and p == NONE_LABEL) / n_neg

    print(f"[baseline abs@0.35] pos={pos_abs035:.3f}  neg={neg_abs035:.3f}")
    print(f"[baseline argmax-all] pos={pos_argmax:.3f}  neg={neg_argmax:.3f}")

    sweep: dict[float, dict] = {}
    from sklearn.metrics import f1_score

    print(f"\n{'margin':>7}  {'macro_F1':>9}  {'pos_acc':>8}  {'neg_acc':>8}  {'missed':>6}  {'fp':>4}  {'gap_med':>8}")
    for margin in MARGIN_SWEEP:
        labels, tops, gaps = predict_batch_margin(pipeline, test_x, margin)
        macro_f1 = float(f1_score(test_y, labels, average="macro", zero_division=0))
        pos_acc = sum(1 for t, p in zip(test_y, labels) if t != NONE_LABEL and t == p) / n_pos
        neg_acc = sum(1 for t, p in zip(test_y, labels) if t == NONE_LABEL and p == NONE_LABEL) / n_neg
        cb = analyze(test_y, labels, id_to_topic)

        # Diagnostic: gap distribution on positives vs negatives.
        pos_gaps = [g for t, g in zip(test_y, gaps) if t != NONE_LABEL]
        neg_gaps = [g for t, g in zip(test_y, gaps) if t == NONE_LABEL]
        pos_gap_median = float(np.median(pos_gaps)) if pos_gaps else 0.0

        failures = []
        for i, (t, p, g, top) in enumerate(zip(test_y, labels, gaps, tops)):
            if t != p:
                failures.append({
                    "prompt": test_x[i],
                    "true": t,
                    "predicted": p,
                    "top_prob": top,
                    "gap": g,
                })

        sweep[margin] = {
            "margin": margin,
            "macro_f1": macro_f1,
            "pos_acc": float(pos_acc),
            "neg_acc": float(neg_acc),
            "missed": cb["missed_to_none"],
            "false_positive": cb["false_positive_from_none"],
            "intra_topic": cb["intra_topic_confusion"],
            "inter_topic": cb["inter_topic_confusion"],
            "pos_gap_median": pos_gap_median,
            "neg_gap_median": float(np.median(neg_gaps)) if neg_gaps else 0.0,
            "pos_gap_min": float(np.min(pos_gaps)) if pos_gaps else 0.0,
            "neg_gap_max": float(np.max(neg_gaps)) if neg_gaps else 0.0,
            "failures": failures,
        }

        print(f"  {margin:>5.2f}  {macro_f1:>9.3f}  {pos_acc:>8.3f}  {neg_acc:>8.3f}  "
              f"{cb['missed_to_none']:>6}  {cb['false_positive_from_none']:>4}  "
              f"{pos_gap_median:>8.2f}")

    verdict = classify_verdict(sweep)

    # Identify the best margin by macro-F1, and the best Pareto-dominating point (if any).
    best_by_f1 = max(sweep.values(), key=lambda r: r["macro_f1"])
    dominating = [r for r in sweep.values() if pareto_dominates(r, BASELINE_ABS035)]
    best_dominating = max(dominating, key=lambda r: r["macro_f1"]) if dominating else None

    summary = {
        "experiment": "EXP-033d",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "n_train_per_defect": N_TRAIN,
            "margin_sweep": MARGIN_SWEEP,
            "k_defects": 7,
            "n_negatives_train": len(NEGATIVES_TRAIN),
            "n_negatives_held_out": len(NEGATIVES_HELD_OUT),
            "random_state": 42,
        },
        "baselines_observed": {
            "abs_threshold_0.35": {"pos_acc": float(pos_abs035), "neg_acc": float(neg_abs035)},
            "pure_argmax_all_classes": {"pos_acc": float(pos_argmax), "neg_acc": float(neg_argmax)},
        },
        "baselines_exp033b_reference": {
            "abs_threshold_0.35": BASELINE_ABS035,
            "pure_argmax_non_none": BASELINE_ARGMAX_RAW,
        },
        "sweep_results": {f"{m:.2f}": r for m, r in sweep.items()},
        "best_by_macro_f1": {
            "margin": best_by_f1["margin"],
            "macro_f1": best_by_f1["macro_f1"],
            "pos_acc": best_by_f1["pos_acc"],
            "neg_acc": best_by_f1["neg_acc"],
        },
        "best_dominating_abs035": (
            {
                "margin": best_dominating["margin"],
                "macro_f1": best_dominating["macro_f1"],
                "pos_acc": best_dominating["pos_acc"],
                "neg_acc": best_dominating["neg_acc"],
            }
            if best_dominating
            else None
        ),
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"exp033d_{ts}.json"
    latest = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print(f"VERDICT: {verdict}")
    print(f"best by macro-F1: margin={best_by_f1['margin']:.2f}  "
          f"f1={best_by_f1['macro_f1']:.3f}  pos={best_by_f1['pos_acc']:.3f}  "
          f"neg={best_by_f1['neg_acc']:.3f}")
    if best_dominating:
        print(f"best Pareto-dominating abs@0.35: margin={best_dominating['margin']:.2f}  "
              f"pos={best_dominating['pos_acc']:.3f}  neg={best_dominating['neg_acc']:.3f}")
    else:
        print("no margin Pareto-dominates the abs@0.35 baseline.")
    print(f"saved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
