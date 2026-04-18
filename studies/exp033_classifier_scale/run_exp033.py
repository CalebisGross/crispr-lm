"""EXP-033-lite: Classifier-Only Scale Test (k = 7, 15, 30, 50).

Tests whether the EXP-030 TF-IDF + multinomial LogReg classifier retains
production-grade routing precision as the defect library grows to
30-50 entries. Pure sklearn; no daemon, no GPU, no spokes.

For each k in {7, 15, 30, 50}:
    - Take the first k defects from defect_library.json (nested subsets).
    - Train on 5 paraphrases per defect + 30 generic negatives.
    - Test on 2 held-out paraphrases per defect + 20 held-out negatives.
    - Report macro-F1, held-out negative accuracy, intra- vs inter-topic
      confusion breakdown.

Pre-registered in experiments/registry.md EXP-033-lite.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp033_classifier_scale.run_exp033
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
LIBRARY_PATH = HERE / "defect_library.json"

NONE_LABEL = -1
CONFIDENCE_THRESHOLD = 0.35
RANDOM_STATE = 42
SCALES = [7, 15, 30, 50]
N_TRAIN_PARAPHRASES = 5
N_TEST_PARAPHRASES = 2

# 30 generic negatives -- same flavor as EXP-030, no overlap with defect
# library topical surface forms by deliberate choice.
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

# 20 held-out negatives -- topically adjacent to some defects to stress
# the classifier (e.g., "largest planet" should be none, not d9 smallest planet).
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
    data = json.loads(LIBRARY_PATH.read_text())
    return data["defects"]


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


def build_split(
    defects: list[dict], k: int
) -> tuple[list[str], list[int], list[str], list[int], list[str], list[int]]:
    """Return (train_X, train_y, test_X_pos, test_y_pos, test_X_neg, test_y_neg).

    test_X_pos/test_y_pos: held-out paraphrases of the k active defects.
    test_X_neg/test_y_neg: held-out negatives (all labeled NONE_LABEL).
    """
    train_x: list[str] = []
    train_y: list[int] = []
    pos_x: list[str] = []
    pos_y: list[int] = []
    for d in defects[:k]:
        prompts = d["prompts"]
        assert len(prompts) >= N_TRAIN_PARAPHRASES + N_TEST_PARAPHRASES
        for p in prompts[:N_TRAIN_PARAPHRASES]:
            train_x.append(p)
            train_y.append(d["id"])
        for p in prompts[N_TRAIN_PARAPHRASES : N_TRAIN_PARAPHRASES + N_TEST_PARAPHRASES]:
            pos_x.append(p)
            pos_y.append(d["id"])
    for n in NEGATIVES_TRAIN:
        train_x.append(n)
        train_y.append(NONE_LABEL)
    neg_x = list(NEGATIVES_HELD_OUT)
    neg_y = [NONE_LABEL] * len(NEGATIVES_HELD_OUT)
    return train_x, train_y, pos_x, pos_y, neg_x, neg_y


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


def topic_map(defects: list[dict]) -> dict[int, str]:
    return {d["id"]: d["topic"] for d in defects}


def analyze_confusions(
    y_true: list[int],
    y_pred: list[int],
    id_to_topic: dict[int, str],
) -> dict:
    """Split confusions into intra-topic (predicted wrong-defect in same topic)
    vs inter-topic (predicted wrong-defect in different topic) vs missed (none)
    vs false-positive (true=none, predicted=defect)."""
    intra = 0
    inter = 0
    missed = 0
    false_pos = 0
    correct = 0
    for t, p in zip(y_true, y_pred):
        if t == p:
            correct += 1
            continue
        if t == NONE_LABEL and p != NONE_LABEL:
            false_pos += 1
        elif t != NONE_LABEL and p == NONE_LABEL:
            missed += 1
        elif t != NONE_LABEL and p != NONE_LABEL:
            t_topic = id_to_topic.get(t)
            p_topic = id_to_topic.get(p)
            if t_topic == p_topic:
                intra += 1
            else:
                inter += 1
        else:
            # both NONE but not equal -- impossible, skip
            pass
    return {
        "correct": correct,
        "intra_topic_confusion": intra,
        "inter_topic_confusion": inter,
        "missed_to_none": missed,
        "false_positive_from_none": false_pos,
        "total": len(y_true),
    }


def run_scale(
    defects: list[dict],
    k: int,
) -> dict:
    id_to_topic = topic_map(defects[:k])
    train_x, train_y, pos_x, pos_y, neg_x, neg_y = build_split(defects, k)

    t0 = time.time()
    pipeline = build_classifier()
    pipeline.fit(train_x, train_y)
    train_seconds = time.time() - t0
    train_acc = pipeline.score(train_x, train_y)

    # Predict on combined test set (positives + negatives).
    test_x = pos_x + neg_x
    test_y_true = pos_y + neg_y
    test_y_pred, test_confs = predict_batch(pipeline, test_x)

    # Also compute argmax-only (no threshold rejection) to isolate whether
    # the issue is threshold calibration vs top-rank misprediction.
    argmax_preds, _ = predict_batch(pipeline, test_x, threshold=0.0)
    argmax_pos_correct = sum(
        1 for truth, p in zip(pos_y, argmax_preds[: len(pos_y)]) if truth == p
    )
    argmax_neg_correct = sum(
        1 for _, p in zip(neg_y, argmax_preds[len(pos_y) :]) if p == NONE_LABEL
    )

    macro_f1 = f1_score(test_y_true, test_y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(
        test_y_true, test_y_pred, average="weighted", zero_division=0
    )
    report = classification_report(
        test_y_true, test_y_pred, output_dict=True, zero_division=0
    )

    # Held-out negative accuracy (should route to NONE_LABEL).
    neg_correct = sum(
        1 for _, p in zip(neg_y, test_y_pred[len(pos_y) :]) if p == NONE_LABEL
    )
    neg_acc = neg_correct / len(neg_y) if neg_y else 0.0

    # Positive accuracy (should route to true defect id).
    pos_correct = sum(
        1 for t, p in zip(pos_y, test_y_pred[: len(pos_y)]) if t == p
    )
    pos_acc = pos_correct / len(pos_y) if pos_y else 0.0

    # Confusion breakdown.
    confusions = analyze_confusions(test_y_true, test_y_pred, id_to_topic)

    # Per-class failures (for display).
    per_class_failures: list[dict] = []
    pos_pred = test_y_pred[: len(pos_y)]
    pos_confs = test_confs[: len(pos_y)]
    for true_id, p, conf, prompt in zip(pos_y, pos_pred, pos_confs, pos_x):
        if true_id != p:
            per_class_failures.append({
                "prompt": prompt,
                "true": true_id,
                "true_topic": id_to_topic.get(true_id),
                "predicted": p,
                "predicted_topic": id_to_topic.get(p) if p != NONE_LABEL else "none",
                "confidence": conf,
            })
    false_pos_rows = []
    neg_pred = test_y_pred[len(pos_y) :]
    neg_confs = test_confs[len(pos_y) :]
    for _, p, conf, prompt in zip(neg_y, neg_pred, neg_confs, neg_x):
        if p != NONE_LABEL:
            false_pos_rows.append({
                "prompt": prompt,
                "predicted": p,
                "predicted_topic": id_to_topic.get(p),
                "confidence": conf,
            })

    argmax_pos_acc = argmax_pos_correct / len(pos_y) if pos_y else 0.0
    argmax_neg_acc = argmax_neg_correct / len(neg_y) if neg_y else 0.0

    return {
        "k": k,
        "n_train": len(train_x),
        "n_test_pos": len(pos_x),
        "n_test_neg": len(neg_x),
        "train_seconds": train_seconds,
        "train_accuracy": train_acc,
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "pos_accuracy": pos_acc,
        "neg_accuracy": neg_acc,
        "argmax_pos_accuracy": argmax_pos_acc,
        "argmax_neg_accuracy": argmax_neg_acc,
        "confusion_breakdown": confusions,
        "per_class_failures": per_class_failures,
        "false_positives_on_negatives": false_pos_rows,
        "classification_report": report,
    }


def classify_verdict(scale_results: dict[int, dict]) -> str:
    r50 = scale_results.get(50)
    r30 = scale_results.get(30)
    if r50 is None or r30 is None:
        return "NOT_RUN"
    mf1_50 = r50["macro_f1"]
    neg_50 = r50["neg_accuracy"]
    mf1_30 = r30["macro_f1"]
    if mf1_50 >= 0.90 and neg_50 >= 0.85:
        return "CONFIRMED_STRONG"
    if mf1_30 >= 0.80 and neg_50 >= 0.80:
        return "CONFIRMED"
    if mf1_30 < 0.65 or neg_50 < 0.60:
        return "REFUTED"
    if 0.65 <= mf1_30 < 0.80:
        return "MARGINAL"
    return "INCONCLUSIVE"


def main() -> dict:
    defects = load_library()
    print(f"[exp033] library loaded: {len(defects)} defects")
    from collections import Counter

    topics = Counter(d["topic"] for d in defects)
    print(f"[exp033] topic distribution: {dict(topics)}")

    print(f"\n[exp033] generic train negatives: {len(NEGATIVES_TRAIN)}")
    print(f"[exp033] held-out test negatives: {len(NEGATIVES_HELD_OUT)}")

    scale_results: dict[int, dict] = {}
    for k in SCALES:
        print(f"\n{'=' * 74}")
        print(f"[scale k={k}] training classifier on {k} defects")
        rec = run_scale(defects, k)
        scale_results[k] = rec
        print(f"  n_train={rec['n_train']}  n_test_pos={rec['n_test_pos']}  "
              f"n_test_neg={rec['n_test_neg']}  train_time={rec['train_seconds']:.3f}s")
        print(f"  train_accuracy={rec['train_accuracy']:.3f}")
        print(f"  macro_f1={rec['macro_f1']:.3f}  "
              f"weighted_f1={rec['weighted_f1']:.3f}")
        print(f"  positive accuracy @threshold={CONFIDENCE_THRESHOLD}: "
              f"{rec['pos_accuracy']:.3f} "
              f"({int(rec['pos_accuracy'] * rec['n_test_pos'])}/{rec['n_test_pos']})")
        print(f"  positive accuracy argmax-only: "
              f"{rec['argmax_pos_accuracy']:.3f} "
              f"({int(rec['argmax_pos_accuracy'] * rec['n_test_pos'])}/{rec['n_test_pos']})")
        print(f"  negative accuracy @threshold: {rec['neg_accuracy']:.3f} "
              f"({int(rec['neg_accuracy'] * rec['n_test_neg'])}/{rec['n_test_neg']})")
        print(f"  negative accuracy argmax-only: {rec['argmax_neg_accuracy']:.3f} "
              f"({int(rec['argmax_neg_accuracy'] * rec['n_test_neg'])}/{rec['n_test_neg']})")
        cb = rec["confusion_breakdown"]
        print(f"  confusion breakdown: correct={cb['correct']}  "
              f"intra_topic={cb['intra_topic_confusion']}  "
              f"inter_topic={cb['inter_topic_confusion']}  "
              f"missed={cb['missed_to_none']}  "
              f"false_pos_from_none={cb['false_positive_from_none']}")
        if rec["per_class_failures"]:
            print("  missed-defect examples (first 3):")
            for f in rec["per_class_failures"][:3]:
                print(f"    d{f['true']} ({f['true_topic']}) -> "
                      f"{'d' + str(f['predicted']) if f['predicted'] != NONE_LABEL else 'none'} "
                      f"({f['predicted_topic']}) conf={f['confidence']:.2f}  "
                      f"prompt={f['prompt'][:60]!r}")
        if rec["false_positives_on_negatives"]:
            print("  false-positive examples (first 3):")
            for f in rec["false_positives_on_negatives"][:3]:
                print(f"    d{f['predicted']} ({f['predicted_topic']}) "
                      f"conf={f['confidence']:.2f}  prompt={f['prompt'][:60]!r}")

    verdict = classify_verdict(scale_results)

    summary = {
        "experiment": "EXP-033-lite",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "random_state": RANDOM_STATE,
            "scales": SCALES,
            "n_train_paraphrases_per_defect": N_TRAIN_PARAPHRASES,
            "n_test_paraphrases_per_defect": N_TEST_PARAPHRASES,
            "n_negatives_train": len(NEGATIVES_TRAIN),
            "n_negatives_held_out": len(NEGATIVES_HELD_OUT),
        },
        "scale_results": {str(k): v for k, v in scale_results.items()},
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp033_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY (scale curve)")
    print(f"  {'k':>4}  {'macro_F1':>9}  {'pos@.35':>8}  {'pos_argmax':>10}  "
          f"{'neg@.35':>8}  {'neg_argmax':>10}  {'intra':>6}  {'inter':>6}  "
          f"{'missed':>6}  {'fp':>4}")
    for k in SCALES:
        r = scale_results[k]
        cb = r["confusion_breakdown"]
        print(f"  {k:>4}  {r['macro_f1']:>9.3f}  {r['pos_accuracy']:>8.3f}  "
              f"{r['argmax_pos_accuracy']:>10.3f}  "
              f"{r['neg_accuracy']:>8.3f}  {r['argmax_neg_accuracy']:>10.3f}  "
              f"{cb['intra_topic_confusion']:>6}  "
              f"{cb['inter_topic_confusion']:>6}  {cb['missed_to_none']:>6}  "
              f"{cb['false_positive_from_none']:>4}")
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
