"""EXP-033b: Does More Paraphrases Per Defect Rescue TF-IDF?

At fixed library size k=7 (EXP-011 defects), sweep N_train paraphrases
per defect ∈ {5, 10, 15} to factor data volume from feature quality.
Held-out test set is the same 5 paraphrases per defect at every
N_train level, ensuring the comparison measures training-data growth
(not test-set luck). Plus 20 EXP-033-lite held-out negatives.

Pre-registered in experiments/registry.md EXP-033b.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp033b_paraphrase_volume.run_exp033b
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
LIBRARY_PATH = HERE / "paraphrase_library.json"

NONE_LABEL = -1
CONFIDENCE_THRESHOLD = 0.35
RANDOM_STATE = 42
N_TRAIN_SWEEP = [5, 10, 15]
N_HELD_OUT = 5  # held-out test paraphrases per defect, fixed across all sweeps
TOTAL_PARAPHRASES_PER_DEFECT = 20

# 30 generic train negatives.
NEGATIVES_TRAIN = [
    "Who wrote the play Hamlet?",
    "How do I write a Python function to reverse a list?",
    "What is the capital of Germany?",
    "Explain how photosynthesis works.",
    "What is 17 multiplied by 23?",
    "Describe the process of cellular respiration.",
    "How do you make a French omelette?",
    "When was the Eiffel Tower built?",
    "What is the difference between DNA and RNA?",
    "Write a short poem about the ocean.",
    "Explain the Pythagorean theorem.",
    "How does a transistor work?",
    "What are the primary colors of light?",
    "List three symptoms of the common cold.",
    "Who painted the Mona Lisa?",
    "How do I center a div in CSS?",
    "Define the term quantum entanglement.",
    "When did humans first land on the Moon?",
    "What is the tallest mountain on Earth?",
    "How many states are in the United States?",
    "What's a good recipe for chocolate chip cookies?",
    "Explain supply and demand in economics.",
    "What year did the Berlin Wall fall?",
    "How do solar panels generate electricity?",
    "What is the capital of France?",
    "Who discovered penicillin?",
    "What language is Python most often compared to?",
    "How do I troubleshoot a network connection issue?",
    "What is the tallest tree in the world?",
    "Explain how a car engine works.",
]

# 20 held-out negatives, topically adjacent to some defects to stress-test.
NEGATIVES_HELD_OUT = [
    "What is the largest planet in our solar system?",
    "What is the fastest ocean animal?",
    "Which country has the smallest population?",
    "What is the highest mountain on Earth?",
    "How many bones are in the human hand?",
    "What is the heaviest element on the periodic table?",
    "Who invented the light bulb?",
    "What year did the Cold War end?",
    "Which planet has rings?",
    "What is the boiling point of water in Fahrenheit?",
    "How many continents are there?",
    "What is the deepest point in the ocean?",
    "Which color has the longest wavelength of visible light?",
    "What is the capital of Canada?",
    "How many teeth does an adult human have?",
    "Who invented the printing press?",
    "What is the currency of Japan?",
    "How long is a marathon?",
    "What instrument did Beethoven play?",
    "How tall is the Empire State Building?",
]


def load_library() -> list[dict]:
    return json.loads(LIBRARY_PATH.read_text())["defects"]


def build_classifier() -> Pipeline:
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), lowercase=True, min_df=1
    )
    word_tfidf = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), lowercase=True, min_df=1
    )
    features = FeatureUnion([("char", char_tfidf), ("word", word_tfidf)])
    clf = LogisticRegression(
        C=1.0, max_iter=500, random_state=RANDOM_STATE, solver="lbfgs"
    )
    return Pipeline([("features", features), ("clf", clf)])


def deterministic_split(defects: list[dict], seed: int = RANDOM_STATE) -> dict[int, dict]:
    """For each defect, shuffle its paraphrases deterministically and split:
       - last N_HELD_OUT paraphrases -> test (fixed across all N_train)
       - first N (up to 15) -> available for training
    """
    rng = random.Random(seed)
    out: dict[int, dict] = {}
    for d in defects:
        paras = list(d["paraphrases"])
        assert len(paras) == TOTAL_PARAPHRASES_PER_DEFECT
        rng.shuffle(paras)
        train_pool = paras[: TOTAL_PARAPHRASES_PER_DEFECT - N_HELD_OUT]
        test_set = paras[TOTAL_PARAPHRASES_PER_DEFECT - N_HELD_OUT :]
        out[d["id"]] = {
            "topic": d["topic"],
            "canonical": d["canonical"],
            "train_pool": train_pool,  # 15 paraphrases
            "test_set": test_set,  # 5 paraphrases
        }
    return out


def build_training_set(
    split: dict[int, dict], n_train_per_defect: int
) -> tuple[list[str], list[int]]:
    xs: list[str] = []
    ys: list[int] = []
    for defect_id, rec in split.items():
        for p in rec["train_pool"][:n_train_per_defect]:
            xs.append(p)
            ys.append(defect_id)
    for n in NEGATIVES_TRAIN:
        xs.append(n)
        ys.append(NONE_LABEL)
    return xs, ys


def build_test_set(split: dict[int, dict]) -> tuple[list[str], list[int]]:
    pos_x: list[str] = []
    pos_y: list[int] = []
    for defect_id, rec in split.items():
        for p in rec["test_set"]:
            pos_x.append(p)
            pos_y.append(defect_id)
    neg_x = list(NEGATIVES_HELD_OUT)
    neg_y = [NONE_LABEL] * len(NEGATIVES_HELD_OUT)
    return pos_x + neg_x, pos_y + neg_y


def route(
    pipeline: Pipeline, prompt: str, threshold: float = CONFIDENCE_THRESHOLD
) -> tuple[int, float]:
    probs = pipeline.predict_proba([prompt])[0]
    classes = pipeline.classes_
    top = int(np.argmax(probs))
    label = int(classes[top])
    conf = float(probs[top])
    if label == NONE_LABEL:
        return NONE_LABEL, conf
    if conf < threshold:
        return NONE_LABEL, conf
    return label, conf


def predict_batch(
    pipeline: Pipeline, xs: list[str], threshold: float = CONFIDENCE_THRESHOLD
) -> tuple[list[int], list[float]]:
    labels: list[int] = []
    confs: list[float] = []
    for x in xs:
        label, conf = route(pipeline, x, threshold=threshold)
        labels.append(label)
        confs.append(conf)
    return labels, confs


def analyze_confusions(
    y_true: list[int], y_pred: list[int], id_to_topic: dict[int, str]
) -> dict:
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


def run_sweep_point(
    split: dict[int, dict], n_train: int
) -> dict:
    id_to_topic = {did: rec["topic"] for did, rec in split.items()}
    train_x, train_y = build_training_set(split, n_train)
    test_x, test_y = build_test_set(split)
    n_pos = sum(1 for y in test_y if y != NONE_LABEL)
    n_neg = sum(1 for y in test_y if y == NONE_LABEL)

    t0 = time.time()
    pipeline = build_classifier()
    pipeline.fit(train_x, train_y)
    train_seconds = time.time() - t0
    train_acc = pipeline.score(train_x, train_y)

    y_pred_thresh, confs_thresh = predict_batch(pipeline, test_x, threshold=CONFIDENCE_THRESHOLD)
    y_pred_argmax, _ = predict_batch(pipeline, test_x, threshold=0.0)

    macro_f1 = f1_score(test_y, y_pred_thresh, average="macro", zero_division=0)
    weighted_f1 = f1_score(test_y, y_pred_thresh, average="weighted", zero_division=0)
    report = classification_report(test_y, y_pred_thresh, output_dict=True, zero_division=0)

    pos_correct_thresh = sum(
        1 for t, p in zip(test_y, y_pred_thresh) if t != NONE_LABEL and t == p
    )
    neg_correct_thresh = sum(
        1 for t, p in zip(test_y, y_pred_thresh) if t == NONE_LABEL and p == NONE_LABEL
    )
    pos_correct_argmax = sum(
        1 for t, p in zip(test_y, y_pred_argmax) if t != NONE_LABEL and t == p
    )
    neg_correct_argmax = sum(
        1 for t, p in zip(test_y, y_pred_argmax) if t == NONE_LABEL and p == NONE_LABEL
    )

    cb = analyze_confusions(test_y, y_pred_thresh, id_to_topic)

    # Per-class probability stats on positives (at threshold mode).
    pos_idx = [i for i, y in enumerate(test_y) if y != NONE_LABEL]
    pos_confs_thresh = [confs_thresh[i] for i in pos_idx]
    pos_conf_median = float(np.median(pos_confs_thresh)) if pos_confs_thresh else 0.0
    pos_conf_mean = float(np.mean(pos_confs_thresh)) if pos_confs_thresh else 0.0
    pos_conf_min = float(np.min(pos_confs_thresh)) if pos_confs_thresh else 0.0
    pos_conf_max = float(np.max(pos_confs_thresh)) if pos_confs_thresh else 0.0

    # Failing-prompt examples (at threshold).
    failures: list[dict] = []
    for i, (t, p, c) in enumerate(zip(test_y, y_pred_thresh, confs_thresh)):
        if t != NONE_LABEL and t != p:
            failures.append({
                "prompt": test_x[i],
                "true": t,
                "predicted": p,
                "confidence": c,
            })

    return {
        "n_train_per_defect": n_train,
        "n_train_total": len(train_x),
        "n_test_pos": n_pos,
        "n_test_neg": n_neg,
        "train_seconds": train_seconds,
        "train_accuracy": float(train_acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "pos_accuracy_thresh": pos_correct_thresh / n_pos if n_pos else 0.0,
        "neg_accuracy_thresh": neg_correct_thresh / n_neg if n_neg else 0.0,
        "pos_accuracy_argmax": pos_correct_argmax / n_pos if n_pos else 0.0,
        "neg_accuracy_argmax": neg_correct_argmax / n_neg if n_neg else 0.0,
        "pos_confidence_median": pos_conf_median,
        "pos_confidence_mean": pos_conf_mean,
        "pos_confidence_min": pos_conf_min,
        "pos_confidence_max": pos_conf_max,
        "confusion_breakdown": cb,
        "per_class_failures": failures,
        "classification_report": report,
    }


def classify_verdict(sweep_results: dict[int, dict]) -> str:
    r15 = sweep_results.get(15)
    if not r15:
        return "NOT_RUN"
    mf1 = r15["macro_f1"]
    pos = r15["pos_accuracy_thresh"]
    if mf1 >= 0.80 and pos >= 0.70:
        return "CONFIRMED"
    if 0.60 <= mf1 < 0.80:
        return "PARTIAL_RESCUE"
    if mf1 < 0.60:
        return "REFUTED"
    return "INCONCLUSIVE"


def main() -> dict:
    defects = load_library()
    assert len(defects) == 7, f"expected 7 defects, got {len(defects)}"
    print(f"[exp033b] library: {len(defects)} defects x {TOTAL_PARAPHRASES_PER_DEFECT} paraphrases")
    print(f"[exp033b] N_train sweep: {N_TRAIN_SWEEP}  N_held_out per defect: {N_HELD_OUT}")
    print(f"[exp033b] negatives: {len(NEGATIVES_TRAIN)} train + {len(NEGATIVES_HELD_OUT)} held-out")

    split = deterministic_split(defects)
    print("\n[exp033b] deterministic train/test split per defect (test set is fixed):")
    for did, rec in split.items():
        print(f"  d{did} ({rec['topic']}) train_pool={len(rec['train_pool'])} "
              f"test_set={len(rec['test_set'])}")
        print(f"    test[0]: {rec['test_set'][0]!r}")

    sweep_results: dict[int, dict] = {}
    for n in N_TRAIN_SWEEP:
        print(f"\n{'=' * 74}\n[sweep N_train={n}] training classifier")
        rec = run_sweep_point(split, n)
        sweep_results[n] = rec
        print(f"  n_train_total={rec['n_train_total']}  "
              f"train_acc={rec['train_accuracy']:.3f}  "
              f"train_time={rec['train_seconds']:.3f}s")
        print(f"  macro_F1={rec['macro_f1']:.3f}  weighted_F1={rec['weighted_f1']:.3f}")
        print(f"  pos_acc @0.35: {rec['pos_accuracy_thresh']:.3f}  "
              f"argmax: {rec['pos_accuracy_argmax']:.3f}")
        print(f"  neg_acc @0.35: {rec['neg_accuracy_thresh']:.3f}  "
              f"argmax: {rec['neg_accuracy_argmax']:.3f}")
        print(f"  pos confidence: min={rec['pos_confidence_min']:.2f}  "
              f"median={rec['pos_confidence_median']:.2f}  "
              f"mean={rec['pos_confidence_mean']:.2f}  "
              f"max={rec['pos_confidence_max']:.2f}")
        cb = rec["confusion_breakdown"]
        print(f"  confusion: correct={cb['correct']}  intra={cb['intra_topic_confusion']}  "
              f"inter={cb['inter_topic_confusion']}  missed={cb['missed_to_none']}  "
              f"fp={cb['false_positive_from_none']}")
        if rec["per_class_failures"]:
            print("  first 3 failure rows (at threshold):")
            for f in rec["per_class_failures"][:3]:
                pred_s = f"d{f['predicted']}" if f["predicted"] != NONE_LABEL else "none"
                print(f"    d{f['true']} -> {pred_s} conf={f['confidence']:.2f}  "
                      f"prompt={f['prompt'][:60]!r}")

    verdict = classify_verdict(sweep_results)

    summary = {
        "experiment": "EXP-033b",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "k_defects": 7,
            "total_paraphrases_per_defect": TOTAL_PARAPHRASES_PER_DEFECT,
            "n_held_out_per_defect": N_HELD_OUT,
            "n_train_sweep": N_TRAIN_SWEEP,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "random_state": RANDOM_STATE,
            "n_negatives_train": len(NEGATIVES_TRAIN),
            "n_negatives_held_out": len(NEGATIVES_HELD_OUT),
        },
        "sweep_results": {str(k): v for k, v in sweep_results.items()},
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp033b_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SWEEP SUMMARY")
    print(f"  {'N_train':>7}  {'macro_F1':>9}  {'pos@.35':>8}  {'pos_argmax':>10}  "
          f"{'neg@.35':>8}  {'missed':>6}  {'conf_med':>8}")
    for n in N_TRAIN_SWEEP:
        r = sweep_results[n]
        cb = r["confusion_breakdown"]
        print(f"  {n:>7}  {r['macro_f1']:>9.3f}  "
              f"{r['pos_accuracy_thresh']:>8.3f}  "
              f"{r['pos_accuracy_argmax']:>10.3f}  "
              f"{r['neg_accuracy_thresh']:>8.3f}  "
              f"{cb['missed_to_none']:>6}  "
              f"{r['pos_confidence_median']:>8.2f}")
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
