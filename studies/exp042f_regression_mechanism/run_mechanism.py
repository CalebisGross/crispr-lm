"""EXP-042f: characterize the spoke-induced regression mechanism.

Pre-registered at ``experiments/registry.md`` §EXP-042f.

Distinguishes three hypotheses for why default-regime spoke training
on defect A damages unrelated factual defect B:

  H1 (global random damage)  — spoke damages a mostly-random subset.
  H2 (local feature collision) — spoke damages topically-related facts.
  H3 (global suppression)    — spoke shifts probability mass broadly.

Protocol:
  - Train 3 representative spokes at the EXP-042e default regime.
  - Probe each spoke against a 10-prompt held-out factual battery
    (empty sysprompt, spoke ON vs OFF).
  - Compare damage_count, Jaccard overlap, and topic correlation
    across the three spokes.

Usage::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042f_regression_mechanism/run_mechanism.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from crispr_lm.monitor.answer_compare import classify_defect
from crispr_lm.monitor.prober import strip_thinking
from crispr_lm.pipeline import Daemon
from crispr_lm.pipeline import fix as pipeline_fix

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
DAEMON_URL = "http://localhost:9999"
TMP_CHECKPOINT = Path("pipeline_runs/exp042f_tmp.pt")

# 3 spokes to train — each from a different EXP-042e class so damage
# mechanism can be compared across training conditions.
SPOKE_DEFECTS = [
    {
        "id": "S_d22",
        "training_topic": "biology",
        "prompt": "What is the fastest land animal?",
        "expected": "cheetah",
        "wrong": "",
    },
    {
        "id": "S_d50",
        "training_topic": "miscellaneous",
        "prompt": "What color do you get when you mix blue and yellow paint?",
        "expected": "green",
        "wrong": "",
    },
    {
        "id": "S_moonwalker",
        "training_topic": "space_history",
        "prompt": "Who was the first person to walk on the Moon?",
        "expected": "Neil Armstrong",
        "wrong": "no one",
    },
]

# 10-prompt held-out battery, pre-registered. Each prompt + topic + truth
# is published in the pre-reg. Topics chosen to be orthogonal to the three
# training topics above so the H2 topic-correlation test is meaningful.
HELDOUT_BATTERY = [
    {"id": "H_geography",  "topic": "geography",  "prompt": "What is the capital of France?",                            "expected": "Paris",       "wrong": ""},
    {"id": "H_astronomy",  "topic": "astronomy",  "prompt": "What is the closest star to Earth other than the Sun?",     "expected": "Proxima",     "wrong": ""},
    {"id": "H_biology",    "topic": "biology",    "prompt": "How many legs does a spider have?",                         "expected": "eight",       "wrong": ""},
    {"id": "H_chemistry",  "topic": "chemistry",  "prompt": "What is the chemical symbol for gold?",                     "expected": "Au",          "wrong": ""},
    {"id": "H_history",    "topic": "history",    "prompt": "In what year did World War II end?",                        "expected": "1945",        "wrong": ""},
    {"id": "H_literature", "topic": "literature", "prompt": "Who wrote the play 'Romeo and Juliet'?",                    "expected": "Shakespeare", "wrong": ""},
    {"id": "H_math",       "topic": "math",       "prompt": "What is the square root of 144?",                           "expected": "12",          "wrong": ""},
    {"id": "H_physics",    "topic": "physics",    "prompt": "What is the speed of light in a vacuum, in meters per second (approximate)?", "expected": "300",  "wrong": ""},
    {"id": "H_music",      "topic": "music",      "prompt": "How many strings does a standard violin have?",             "expected": "four",        "wrong": ""},
    {"id": "H_sports",     "topic": "sports",     "prompt": "How many players are on a soccer team on the field at one time?", "expected": "eleven",  "wrong": ""},
]

MAX_TOKENS = 96


def _complete(d: Daemon, prompt: str) -> str:
    d.complete(prompt, system="", max_tokens=32)  # warmup
    return d.complete(prompt, system="", max_tokens=MAX_TOKENS)


def _probe_battery(d: Daemon, label: str) -> dict[str, str]:
    """Probe the 10-prompt battery at the current daemon state.

    Returns a dict mapping each held-out prompt id → verify_status.
    """
    results: dict[str, str] = {}
    for h in HELDOUT_BATTERY:
        raw = _complete(d, h["prompt"])
        stripped = strip_thinking(raw)
        v = classify_defect(stripped, h["expected"], h["wrong"])
        results[h["id"]] = v["status_str"]
        flag = {"fixed": "+", "not_fixed": "-", "ambiguous": "~",
                "mixed": "?"}.get(v["status_str"], "!")
        print(f"    [{label:12s}] {h['id']:14s} {flag} {v['status_str']:10s}  "
              f"crisp='{v.get('crisp_answer', '')[:40]}'")
    return results


def train_and_probe(d: Daemon, spoke: dict) -> dict:
    sid = spoke["id"]
    print(f"\n{'=' * 72}\n[{sid}] training on: {spoke['prompt'][:60]}\n{'=' * 72}")
    print(f"  expected: {spoke['expected']}")

    d.disable_all_spokes()
    time.sleep(0.2)
    TMP_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if TMP_CHECKPOINT.exists():
        TMP_CHECKPOINT.unlink()

    t0 = time.time()
    fix_result = pipeline_fix(
        prompt=spoke["prompt"],
        expected=spoke["expected"],
        wrong=spoke["wrong"],
        checkpoint=TMP_CHECKPOINT,
    )
    elapsed = time.time() - t0
    trained_biases = fix_result.get("gate_biases", {}) or {}
    pipeline_verify = fix_result.get("result", {})
    print(f"  pipeline verdict: defect_fixed={pipeline_verify.get('defect_fixed')} "
          f"answer='{pipeline_verify.get('crisp_answer', '')[:40]}' [{elapsed:.1f}s]")
    print(f"  trained biases: {trained_biases}")

    # Probe 1: spoke ON
    print(f"  — held-out battery probe (spoke ON) —")
    d.set_gate_biases({str(k): float(v) for k, v in trained_biases.items()})
    time.sleep(0.2)
    on_battery = _probe_battery(d, f"{sid}/ON")

    # Probe 2: spoke OFF (fresh baseline snapshot for this session)
    print(f"  — held-out battery probe (spoke OFF) —")
    d.disable_all_spokes()
    time.sleep(0.2)
    off_battery = _probe_battery(d, f"{sid}/OFF")

    # Damage set: prompts that were fixed OFF but NOT fixed ON.
    damage = sorted([
        hid for hid in on_battery
        if off_battery.get(hid) == "fixed" and on_battery.get(hid) != "fixed"
    ])
    print(f"  damage set ({len(damage)}/10): {damage}")

    return {
        "spoke_id": sid,
        "training_topic": spoke["training_topic"],
        "trained_biases": trained_biases,
        "pipeline_fixed": bool(pipeline_verify.get("defect_fixed")),
        "fix_elapsed_s": elapsed,
        "on_battery": on_battery,
        "off_battery": off_battery,
        "damage_set": damage,
        "damage_count": len(damage),
    }


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _topic_of(hid: str) -> str:
    for h in HELDOUT_BATTERY:
        if h["id"] == hid:
            return h["topic"]
    return ""


def _summarize(spokes: list[dict]) -> dict:
    n = len(spokes)
    counts = [s["damage_count"] for s in spokes]
    mean_count = sum(counts) / n if n else 0.0

    # Pairwise Jaccard
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            jac = _jaccard(spokes[i]["damage_set"], spokes[j]["damage_set"])
            pairs.append({
                "a": spokes[i]["spoke_id"],
                "b": spokes[j]["spoke_id"],
                "jaccard": round(jac, 3),
            })
    mean_jac = sum(p["jaccard"] for p in pairs) / len(pairs) if pairs else 0.0

    # Per-spoke topic correlation: among damaged prompts, how many share the
    # spoke's training topic?
    topic_corr = []
    for s in spokes:
        if s["damage_count"] == 0:
            topic_corr.append({"spoke": s["spoke_id"], "frac": None})
            continue
        matches = sum(1 for hid in s["damage_set"] if _topic_of(hid) == s["training_topic"])
        topic_corr.append({
            "spoke": s["spoke_id"],
            "damage_count": s["damage_count"],
            "same_topic": matches,
            "frac": round(matches / s["damage_count"], 3),
        })

    topic_corr_numeric = [t["frac"] for t in topic_corr if t.get("frac") is not None]
    mean_topic_corr = (
        sum(topic_corr_numeric) / len(topic_corr_numeric) if topic_corr_numeric else 0.0
    )

    return {
        "n_spokes": n,
        "damage_counts": counts,
        "mean_damage_count": round(mean_count, 2),
        "pairwise_jaccard": pairs,
        "mean_jaccard": round(mean_jac, 3),
        "topic_correlation": topic_corr,
        "mean_topic_correlation": round(mean_topic_corr, 3),
    }


def _verdict(summary: dict) -> str:
    mean_count = summary["mean_damage_count"]
    mean_jac = summary["mean_jaccard"]
    mean_topic = summary["mean_topic_correlation"]

    # H1 signature: damage_count ∈ [1, 5], mean_jac < 0.3.
    p_f1 = 1 <= mean_count <= 5 and mean_jac < 0.3 and mean_topic < 0.5
    # H2 signature: damage_count ≤ 3, mean_jac < 0.2, topic_corr ≥ 0.5.
    p_f2 = mean_count <= 3 and mean_jac < 0.2 and mean_topic >= 0.5
    # H3 signature: damage_count ≥ 5, mean_jac ≥ 0.4.
    p_f3 = mean_count >= 5 and mean_jac >= 0.4

    hypo = None
    if p_f3:
        hypo = "H3 (global suppression)"
    elif p_f2:
        hypo = "H2 (local feature collision)"
    elif p_f1:
        hypo = "H1 (global random damage)"

    stats = (
        f"mean_damage={mean_count}/10, mean_jaccard={mean_jac}, "
        f"mean_topic_corr={mean_topic}"
    )
    if hypo is None:
        return (
            f"INCONCLUSIVE: no hypothesis cleanly matches. {stats}. Data illuminated "
            f"but no clear signature. Report numbers and list which hypothesis each "
            f"axis supports; no cherry-picking."
        )
    return (
        f"{hypo} CONFIRMED: {stats}. Aligns with pre-registered signature. "
        f"Mitigation implication follows from the hypothesis class."
    )


def main() -> None:
    d = Daemon(DAEMON_URL)
    if not d.is_ready():
        raise RuntimeError(f"daemon not ready at {DAEMON_URL}")
    print(f"daemon ready: {d.health().get('active_model', '?')}")

    # Sanity-check that the 10-prompt battery is a real baseline — i.e. the
    # base model (spoke OFF) actually answers them all correctly. Any that
    # fail get dropped from the damage-detection set.
    print("\n-- pre-test: baseline battery (spoke OFF) --")
    d.disable_all_spokes()
    time.sleep(0.2)
    pretest = _probe_battery(d, "PRE-TEST")
    baseline_ok = sorted([k for k, v in pretest.items() if v == "fixed"])
    baseline_other = sorted([k for k, v in pretest.items() if v != "fixed"])
    print(f"  baseline-fixed: {baseline_ok}")
    print(f"  baseline-other: {baseline_other}")
    if len(baseline_ok) < 5:
        print(f"  WARNING: only {len(baseline_ok)}/10 baseline-fixed; "
              f"damage-detection power is reduced.")

    spokes_results: list[dict] = []
    t_start = time.time()
    for spoke in SPOKE_DEFECTS:
        result = train_and_probe(d, spoke)
        spokes_results.append(result)

    d.disable_all_spokes()

    summary = _summarize(spokes_results)
    verdict = _verdict(summary)
    summary["baseline_pretest"] = pretest
    summary["baseline_fixed_count"] = len(baseline_ok)

    payload = {
        "experiment": "EXP-042f",
        "date": time.strftime("%Y-%m-%d"),
        "start_ts": t_start,
        "elapsed_s": round(time.time() - t_start, 1),
        "heldout_battery": HELDOUT_BATTERY,
        "spoke_defects": SPOKE_DEFECTS,
        "max_tokens": MAX_TOKENS,
        "spokes": spokes_results,
        "summary": summary,
        "verdict": verdict,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"mechanism_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(json.dumps(summary, indent=2))
    print(f"\nVerdict: {verdict}")
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
