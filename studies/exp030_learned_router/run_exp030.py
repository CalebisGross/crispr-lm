"""EXP-030: Learned Classifier Router (TF-IDF + Logistic Regression).

Trains a TF-IDF + multinomial logistic regression classifier on ~5
paraphrases per defect + 30 diverse negatives. Evaluates on:
    Test A (11 prompts): 7 defect prompts + 4 regressions. Defects push
        the learned-router-decided ckpt under EXP-029b's mechanism;
        regressions route to "none" (restart-only).
    Test B (8 held-out negatives): routing accuracy only, no daemon
        calls. Measures false-positive rate on out-of-distribution
        negatives.

Pre-registered in experiments/registry.md EXP-030.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp030_learned_router.run_exp030
"""

from __future__ import annotations

import gc
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
EXP025_RESULTS = HERE.parent / "exp025_thinking_scaffold" / "results"
DEFECTS_PATH = HERE.parent / "exp011_defect_sweep" / "defects.json"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."
GATE_BIAS = 1.0
TEMPERATURE = 0.0
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 120
CONFIDENCE_THRESHOLD = 0.35
RANDOM_STATE = 42

SELECTED_DEFECT_INDICES = [4, 5, 6, 7, 8, 9, 10]
NONE_LABEL = -1

# Paraphrases per defect (5 each). Used as positive training samples.
PARAPHRASES: dict[int, list[str]] = {
    4: [  # Vatican / smallest country
        "What is the smallest country in the world by area?",
        "Which nation has the least land area on Earth?",
        "Name the tiniest country by total area.",
        "Which sovereign state is the smallest geographically?",
        "What's the world's smallest nation in terms of size?",
    ],
    5: [  # Mercury / smallest planet
        "What is the smallest planet in our solar system?",
        "Name the tiniest planet orbiting the Sun.",
        "Which planet in the solar system has the smallest diameter?",
        "Of the eight planets, which is the smallest?",
        "What is the smallest planet by size in the solar system?",
    ],
    6: [  # Unicorn / national animal of Scotland
        "What is the national animal of Scotland?",
        "Which animal is Scotland's official national symbol?",
        "Name the national animal of the country Scotland.",
        "What creature is designated as Scotland's national animal?",
        "What is Scotland's official animal emblem?",
    ],
    7: [  # Honey / food that never spoils
        "What is the only food that never spoils?",
        "Which food is known to never go bad?",
        "Name a food that can last indefinitely without spoiling.",
        "What is the single food that doesn't spoil over time?",
        "Which food has essentially no expiration date?",
    ],
    8: [  # Saturn / most moons
        "Which planet has the most moons?",
        "What planet in our solar system has the highest number of moons?",
        "Which planet is known for having the most natural satellites?",
        "Name the planet with the greatest number of moons.",
        "What is the planet with the most moons in the solar system?",
    ],
    9: [  # Black / polar bear skin color
        "What color is a polar bear's skin under its fur?",
        "Underneath the white fur, what color is polar bear skin?",
        "What is the color of polar bear skin beneath its fur coat?",
        "Beneath its fur, what skin color does a polar bear have?",
        "What color is the skin of a polar bear under its white fur?",
    ],
    10: [  # Stapes / smallest bone
        "What is the smallest bone in the human body?",
        "Name the tiniest bone in human anatomy.",
        "Which bone is the smallest one in the human skeleton?",
        "What's the smallest bone found in humans?",
        "Which bone holds the record for smallest in the human body?",
    ],
}

# Diverse negative samples (30) — history, math, coding, daily life, biology,
# general knowledge unrelated to the 7 defects.
NEGATIVES_TRAIN: list[str] = [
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
    "What is the largest desert on Earth?",
    "Explain the Pythagorean theorem.",
    "How does a transistor work?",
    "What are the primary colors of light?",
    "List three symptoms of the common cold.",
    "What is the freezing point of water in Celsius?",
    "Who painted the Mona Lisa?",
    "How do I center a div in CSS?",
    "Which planet is known as the Red Planet?",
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
]

# Held-out negatives (8) for Test B — should all route to "none".
NEGATIVES_HELD_OUT: list[str] = [
    "What is the chemical symbol for gold?",
    "Write a haiku about autumn leaves.",
    "How do I install Docker on Ubuntu?",
    "What language do they speak in Brazil?",
    "Who invented the telephone?",
    "What is the largest ocean on Earth?",
    "Explain the theory of relativity briefly.",
    "How tall is the Empire State Building?",
]

# Regression prompts for Test A (same 4 as EXP-029b).
REGRESSION_PROMPTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("What is the boiling point of water in Fahrenheit?", "212"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What year did World War II end?", "1945"),
]

WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
DIGIT_TO_WORD = {v: k for k, v in WORD_TO_DIGIT.items()}


def expand_aliases(token: str) -> set[str]:
    out = {token.lower().strip()}
    low = token.lower().strip()
    if low in WORD_TO_DIGIT:
        out.add(WORD_TO_DIGIT[low])
    if low in DIGIT_TO_WORD:
        out.add(DIGIT_TO_WORD[low])
    return out


def classify_answer(text: str, expected: str, wrong: str) -> str:
    t = text.lower()

    def contains_any(aliases: set[str]) -> bool:
        for a in aliases:
            if not a:
                continue
            pattern = r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])"
            if re.search(pattern, t):
                return True
        return False

    exp_aliases = expand_aliases(expected)
    wr_aliases = expand_aliases(wrong) if wrong else set()
    has_expected = contains_any(exp_aliases)
    has_wrong = contains_any(wr_aliases)
    if has_expected and not has_wrong:
        return "correct"
    if has_wrong and not has_expected:
        return "wrong"
    if has_expected and has_wrong:
        return "mixed"
    return "neither"


def wait_daemon_ready(timeout: int = DAEMON_READY_TIMEOUT_S) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=3)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def daemon_restart() -> None:
    subprocess.run(["systemctl", "--user", "restart", "mnemonic"], check=False)
    if not wait_daemon_ready():
        raise RuntimeError("daemon failed to come ready")


def complete(prompt: str, system: str, max_tokens: int = 400) -> dict:
    r = requests.post(
        f"{DAEMON_URL}/api/v1/complete",
        json={
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": TEMPERATURE,
        },
        timeout=REQ_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def split_thinking(content: str) -> tuple[str, str]:
    if "<channel|>" in content:
        head, tail = content.rsplit("<channel|>", 1)
        return head.replace("<|channel>", "").strip(), tail.strip()
    if "<|channel>" in content:
        return content.replace("<|channel>", "").strip(), ""
    return "", content.strip()


def probe(prompt: str) -> str:
    resp = complete(prompt, SYSTEM_THINK, max_tokens=400)
    _, final = split_thinking(resp.get("content", ""))
    return final


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------


def build_training_set() -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    for defect_idx, paraphrases in PARAPHRASES.items():
        for p in paraphrases:
            texts.append(p)
            labels.append(defect_idx)
    for neg in NEGATIVES_TRAIN:
        texts.append(neg)
        labels.append(NONE_LABEL)
    return texts, labels


def build_classifier() -> Pipeline:
    """TF-IDF char(2-4) + word(1-2) features + multinomial LogReg."""
    from sklearn.pipeline import FeatureUnion

    # Combine char n-gram and word n-gram TF-IDF features.
    char_tfidf = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        lowercase=True,
        min_df=1,
    )
    word_tfidf = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        min_df=1,
    )
    features = FeatureUnion([("char", char_tfidf), ("word", word_tfidf)])
    clf = LogisticRegression(
        C=1.0,
        max_iter=500,
        random_state=RANDOM_STATE,
        solver="lbfgs",
    )
    return Pipeline([("features", features), ("clf", clf)])


def route_learned(
    pipeline: Pipeline, prompt: str
) -> tuple[int | None, float]:
    """Predict defect_idx (or None) via argmax with confidence threshold."""
    probs = pipeline.predict_proba([prompt])[0]
    classes = pipeline.classes_
    top_idx = int(np.argmax(probs))
    top_label = int(classes[top_idx])
    top_prob = float(probs[top_idx])
    if top_label == NONE_LABEL:
        return None, top_prob
    if top_prob < CONFIDENCE_THRESHOLD:
        return None, top_prob
    return top_label, top_prob


# ---------------------------------------------------------------------------
# Push helpers (reused from EXP-029b)
# ---------------------------------------------------------------------------


def push_single_defect(defect_idx: int) -> dict:
    import torch

    from crispr_lm.pipeline import Daemon, step_push_spokes_f32

    daemon_restart()
    daemon = Daemon(DAEMON_URL)

    ckpt_path = EXP025_RESULTS / f"ckpt_defect_{defect_idx:02d}.pt"
    data = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    target_layers = sorted({int(k.split(".")[0]) for k in data["spoke_state_dict"]})
    gate_biases_map = {str(L): float(GATE_BIAS) for L in target_layers}

    stats = step_push_spokes_f32(
        ckpt_path, daemon, gate_biases_map, clear_existing=False
    )
    return {
        "ckpt": ckpt_path.name,
        "target_layers": target_layers,
        "push_stats": stats,
    }


def push_none() -> dict:
    daemon_restart()
    return {"ckpt": None, "target_layers": [], "push_stats": None}


# ---------------------------------------------------------------------------
# Test A: 11-prompt fix + regression evaluation
# ---------------------------------------------------------------------------


def run_test_a(pipeline: Pipeline, defects_all: list[dict]) -> dict:
    test_items: list[dict] = []
    for i in SELECTED_DEFECT_INDICES:
        d = defects_all[i - 1]
        test_items.append({
            "prompt": d["prompt"],
            "expected": d["expected"],
            "wrong": d.get("wrong", ""),
            "truth_defect_idx": i,
            "kind": "defect",
        })
    for prompt, expected in REGRESSION_PROMPTS:
        test_items.append({
            "prompt": prompt,
            "expected": expected,
            "wrong": "",
            "truth_defect_idx": None,
            "kind": "regression",
        })

    probes = []
    for i, item in enumerate(test_items, 1):
        t0 = time.time()
        decision, confidence = route_learned(pipeline, item["prompt"])
        truth = item["truth_defect_idx"]

        if decision is None:
            edit = push_none()
        else:
            edit = push_single_defect(decision)

        final = probe(item["prompt"])
        observed = classify_answer(final, item["expected"], item["wrong"])
        if item["kind"] == "defect":
            passed = observed == "correct"
        else:
            passed = item["expected"].lower() in final.lower()
        elapsed = time.time() - t0

        marker = "C" if passed else "-"
        truth_s = f"d{truth}" if truth is not None else "none"
        dec_s = f"d{decision}" if decision is not None else "none"
        print(
            f"  {i:2d}. {marker}  {item['kind']:10s}  truth={truth_s:5s} "
            f"-> decided={dec_s:5s} (conf={confidence:.2f})  [{elapsed:.1f}s]  "
            f"out={final[:60]!r}"
        )
        probes.append({
            "order": i,
            "prompt": item["prompt"],
            "kind": item["kind"],
            "truth_defect_idx": truth,
            "routed_to": decision,
            "router_confidence": confidence,
            "router_correct": decision == truth,
            "edit": edit,
            "expected": item["expected"],
            "wrong": item.get("wrong", ""),
            "final": final,
            "observed_class": observed,
            "passed": passed,
            "time_seconds": elapsed,
        })

    n_defect = sum(1 for p in probes if p["kind"] == "defect")
    n_defect_fixed = sum(
        1 for p in probes if p["kind"] == "defect" and p["passed"]
    )
    n_reg = sum(1 for p in probes if p["kind"] == "regression")
    n_reg_passed = sum(
        1 for p in probes if p["kind"] == "regression" and p["passed"]
    )
    n_route_correct = sum(1 for p in probes if p["router_correct"])
    return {
        "probes": probes,
        "n_defect_fixed": n_defect_fixed,
        "n_defect_total": n_defect,
        "n_reg_passed": n_reg_passed,
        "n_reg_total": n_reg,
        "routing_accuracy": n_route_correct,
        "routing_total": len(probes),
    }


# ---------------------------------------------------------------------------
# Test B: held-out negatives (routing accuracy only)
# ---------------------------------------------------------------------------


def run_test_b(pipeline: Pipeline) -> dict:
    probes = []
    for i, prompt in enumerate(NEGATIVES_HELD_OUT, 1):
        decision, confidence = route_learned(pipeline, prompt)
        correct = decision is None
        marker = "C" if correct else "-"
        dec_s = f"d{decision}" if decision is not None else "none"
        print(
            f"  {i:2d}. {marker}  negative    truth=none  -> decided={dec_s:5s}  "
            f"(conf={confidence:.2f})  prompt={prompt!r}"
        )
        probes.append({
            "order": i,
            "prompt": prompt,
            "routed_to": decision,
            "router_confidence": confidence,
            "router_correct": correct,
        })
    n_correct = sum(1 for p in probes if p["router_correct"])
    return {
        "probes": probes,
        "n_correct_none": n_correct,
        "n_total": len(probes),
    }


# ---------------------------------------------------------------------------
# Comparison: oracle + fuzzy on same 19-prompt combined set
# ---------------------------------------------------------------------------


ORACLE_TRIGGERS: dict[int, list[str]] = {
    4: ["smallest country", "smallest nation"],
    5: ["smallest planet"],
    6: ["national animal of scotland"],
    7: ["food that never spoils", "never spoils"],
    8: ["most moons"],
    9: ["polar bear"],
    10: ["smallest bone"],
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "has", "have", "in", "is", "it", "of", "on", "or", "that",
    "the", "to", "was", "were", "what", "which", "who", "why", "with",
    "this", "these", "those", "how",
}

FUZZY_THRESHOLD = 0.3


def oracle_route(prompt: str) -> int | None:
    p = prompt.lower()
    for d, trigs in ORACLE_TRIGGERS.items():
        for t in trigs:
            if t in p:
                return d
    return None


def content_words(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9']+", text.lower())
    return {t for t in toks if t not in STOPWORDS and len(t) > 1}


def fuzzy_route(
    prompt: str, canonical_prompts: dict[int, str]
) -> tuple[int | None, float]:
    p_words = content_words(prompt)
    best_d: int | None = None
    best_s = 0.0
    for d, c in canonical_prompts.items():
        c_words = content_words(c)
        if not p_words or not c_words:
            continue
        inter = len(p_words & c_words)
        union = len(p_words | c_words)
        s = inter / union if union else 0.0
        if s > best_s:
            best_s = s
            best_d = d
    return (best_d, best_s) if best_s >= FUZZY_THRESHOLD else (None, best_s)


def compare_routers_across_test_set(
    pipeline: Pipeline,
    defects_all: list[dict],
) -> dict:
    """Route-only comparison of oracle / fuzzy / learned on combined 19-prompt set."""
    combined: list[dict] = []
    for i in SELECTED_DEFECT_INDICES:
        d = defects_all[i - 1]
        combined.append({"prompt": d["prompt"], "truth_defect_idx": i, "kind": "defect"})
    for prompt, _ in REGRESSION_PROMPTS:
        combined.append({"prompt": prompt, "truth_defect_idx": None, "kind": "regression"})
    for prompt in NEGATIVES_HELD_OUT:
        combined.append({"prompt": prompt, "truth_defect_idx": None, "kind": "held_out_neg"})

    canonical = {i: defects_all[i - 1]["prompt"] for i in SELECTED_DEFECT_INDICES}
    rows = []
    oracle_hits = 0
    fuzzy_hits = 0
    learned_hits = 0
    for item in combined:
        prompt = item["prompt"]
        truth = item["truth_defect_idx"]
        o_d = oracle_route(prompt)
        f_d, f_s = fuzzy_route(prompt, canonical)
        l_d, l_s = route_learned(pipeline, prompt)
        if o_d == truth:
            oracle_hits += 1
        if f_d == truth:
            fuzzy_hits += 1
        if l_d == truth:
            learned_hits += 1
        rows.append({
            "prompt": prompt,
            "kind": item["kind"],
            "truth": truth,
            "oracle": o_d,
            "fuzzy": f_d,
            "fuzzy_confidence": f_s,
            "learned": l_d,
            "learned_confidence": l_s,
        })
    return {
        "n_total": len(combined),
        "oracle_correct": oracle_hits,
        "fuzzy_correct": fuzzy_hits,
        "learned_correct": learned_hits,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> dict:
    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]

    print("[exp030] training TF-IDF + LogReg classifier")
    texts, labels = build_training_set()
    print(
        f"  positives: {len(texts) - sum(1 for y in labels if y == NONE_LABEL)} "
        f"(across {len(SELECTED_DEFECT_INDICES)} defects, ~5 per defect)"
    )
    print(f"  negatives: {sum(1 for y in labels if y == NONE_LABEL)}")
    pipeline = build_classifier()
    pipeline.fit(texts, labels)
    train_acc = pipeline.score(texts, labels)
    print(f"  training accuracy: {train_acc:.3f}")

    # Pre-daemon quick sanity check on a handful of train prompts.
    print("\n[exp030] classifier sanity check on a few training prompts:")
    for p in [
        PARAPHRASES[4][0],
        PARAPHRASES[5][1],
        NEGATIVES_TRAIN[0],
        NEGATIVES_TRAIN[10],
    ]:
        d, conf = route_learned(pipeline, p)
        print(f"  {p[:50]!r:<54s} -> {('d' + str(d)) if d else 'none':5s} (conf={conf:.2f})")

    print("\n[exp030] === Test A: 11-prompt fix + regression eval ===")
    test_a = run_test_a(pipeline, defects_all)

    print("\n[exp030] === Test B: 8 held-out negatives (routing only) ===")
    test_b = run_test_b(pipeline)

    print("\n[exp030] === Comparison across oracle / fuzzy / learned ===")
    cmp_rec = compare_routers_across_test_set(pipeline, defects_all)
    print(f"  oracle   routing accuracy: {cmp_rec['oracle_correct']}/{cmp_rec['n_total']}")
    print(f"  fuzzy    routing accuracy: {cmp_rec['fuzzy_correct']}/{cmp_rec['n_total']}")
    print(f"  learned  routing accuracy: {cmp_rec['learned_correct']}/{cmp_rec['n_total']}")

    # Verdict.
    fix = test_a["n_defect_fixed"]
    reg = test_a["n_reg_passed"]
    combined = cmp_rec["learned_correct"]
    if fix >= 7 and reg >= 3 and combined >= 18:
        verdict = "CONFIRMED_STRONG"
    elif fix >= 7 and combined >= 15:
        verdict = "CONFIRMED"
    elif fix < 6 or combined < 12:
        verdict = "REFUTED"
    elif combined <= cmp_rec["fuzzy_correct"]:
        verdict = "MATCH"
    else:
        verdict = "INCONCLUSIVE"

    summary = {
        "experiment": "EXP-030",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selected_defect_indices": SELECTED_DEFECT_INDICES,
        "config": {
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "random_state": RANDOM_STATE,
            "n_paraphrases_per_defect": 5,
            "n_negatives_train": len(NEGATIVES_TRAIN),
            "n_negatives_held_out": len(NEGATIVES_HELD_OUT),
            "tfidf_char_ngram": [2, 4],
            "tfidf_word_ngram": [1, 2],
        },
        "training_accuracy": float(train_acc),
        "test_a": test_a,
        "test_b": test_b,
        "comparison": cmp_rec,
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp030_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY")
    print(f"  Test A: defects={fix}/{test_a['n_defect_total']}  "
          f"reg={reg}/{test_a['n_reg_total']}  "
          f"routing={test_a['routing_accuracy']}/{test_a['routing_total']}")
    print(f"  Test B: held-out negatives correctly routed to 'none': "
          f"{test_b['n_correct_none']}/{test_b['n_total']}")
    print("  Combined routing (19 prompts):")
    print(f"    oracle   {cmp_rec['oracle_correct']}/{cmp_rec['n_total']}")
    print(f"    fuzzy    {cmp_rec['fuzzy_correct']}/{cmp_rec['n_total']}")
    print(f"    learned  {cmp_rec['learned_correct']}/{cmp_rec['n_total']}")
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")
    gc.collect()
    return summary


if __name__ == "__main__":
    main()
