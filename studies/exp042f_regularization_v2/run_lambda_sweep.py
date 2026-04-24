"""EXP-042f-regularization-v2: λ sweep for preservation-KL mitigation.

Pre-registered in ``experiments/registry.md`` §EXP-042f-regularization-v2.

Tests whether a knee exists in λ ∈ [0.3, 3.0] where preservation-KL
either (a) suppresses damage below 1.0/10 while preserving training
convergence, or (b) blocks training before reducing damage. The v1
experiment already ran λ=0.0 (control, mean_damage 2.333/10) and
λ=0.1 (mean_damage 2.000/10, delta within noise).

This runner adds three new conditions:
  T_03:  recon_lambda = 0.3   (3× v1)
  T_10:  recon_lambda = 1.0   (10× v1, parity with CE + KL baseline)
  T_30:  recon_lambda = 3.0   (30× v1, gradient-domination stress test)

Uses the SAME 3 spokes and the SAME 10-prompt held-out battery as
EXP-042f / v1, so results can be merged with v1's JSON artifact for
a 5-condition picture.

Usage::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042f_regularization_v2/run_lambda_sweep.py

Prereq: daemon running with the exp31 spokes gguf. Total runtime
~55-65 min (9 pipeline.fix calls × ~6-7 min each).
"""

from __future__ import annotations

import argparse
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
TMP_CHECKPOINT = Path("pipeline_runs/exp042f_v2_tmp.pt")

# Identical to v1 — do NOT change. Cross-condition comparability
# depends on using the same training targets.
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

# Identical held-out battery to EXP-042f + v1.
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

# Identical preservation set to v1 — disjoint from HELDOUT_BATTERY.
PRESERVATION_PROMPTS = [
    "Who directed the 1994 film 'Pulp Fiction'?",
    "What is the capital of Japan?",
    "What fruit is used to make traditional guacamole?",
    "What company makes the iPhone?",
    "What is the tallest free-standing structure in the world as of 2025?",
    "What is the name of the large spotted cat native to the rainforests of Central and South America?",
    "In Greek mythology, who is the king of the gods?",
    "What language has the most native speakers worldwide?",
    "What is the name of the organ that pumps blood through the human body?",
    "What ballet technique involves spinning on one foot?",
]

# λ values for the sweep. v1 ran {0.0, 0.1}; this adds {0.3, 1.0, 3.0}.
LAMBDAS = [0.3, 1.0, 3.0]

MAX_TOKENS = 96


def _complete(d: Daemon, prompt: str) -> str:
    d.complete(prompt, system="", max_tokens=32)  # warmup
    return d.complete(prompt, system="", max_tokens=MAX_TOKENS)


def _probe_battery(d: Daemon, label: str) -> dict[str, str]:
    results: dict[str, str] = {}
    for h in HELDOUT_BATTERY:
        raw = _complete(d, h["prompt"])
        stripped = strip_thinking(raw)
        v = classify_defect(stripped, h["expected"], h["wrong"])
        results[h["id"]] = v["status_str"]
        flag = {"fixed": "+", "not_fixed": "-", "ambiguous": "~",
                "mixed": "?"}.get(v["status_str"], "!")
        print(f"    [{label:26s}] {h['id']:14s} {flag} {v['status_str']:10s}  "
              f"crisp='{v.get('crisp_answer', '')[:40]}'")
    return results


def train_and_probe(d: Daemon, spoke: dict, lam: float) -> dict:
    sid = spoke["id"]
    cond = f"lam{lam:g}".replace(".", "p")
    tag = f"{sid}/{cond}"
    print(f"\n{'=' * 72}\n[{tag}] training on: {spoke['prompt'][:60]}\n{'=' * 72}")
    print(f"  expected: {spoke['expected']}  recon_lambda={lam}")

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
        recon_lambda=lam,
        preservation_data=PRESERVATION_PROMPTS,
    )
    elapsed = time.time() - t0
    trained_biases = fix_result.get("gate_biases", {}) or {}
    pipeline_verify = fix_result.get("result", {})
    pipeline_fixed_legacy = bool(pipeline_verify.get("defect_fixed"))
    pipeline_fixed_clean = bool(pipeline_verify.get("defect_fixed_clean"))
    print(f"  pipeline verdict: defect_fixed={pipeline_fixed_legacy} "
          f"clean={pipeline_fixed_clean} "
          f"answer='{pipeline_verify.get('crisp_answer', '')[:40]}' "
          f"[{elapsed:.1f}s]")
    print(f"  trained biases: {trained_biases}")

    print(f"  — held-out battery probe (spoke ON, λ={lam}) —")
    d.set_gate_biases({str(k): float(v) for k, v in trained_biases.items()})
    time.sleep(0.2)
    on_battery = _probe_battery(d, f"{tag}/ON")

    print(f"  — held-out battery probe (spoke OFF, λ={lam}) —")
    d.disable_all_spokes()
    time.sleep(0.2)
    off_battery = _probe_battery(d, f"{tag}/OFF")

    damage = sorted([
        hid for hid in on_battery
        if off_battery.get(hid) == "fixed" and on_battery.get(hid) != "fixed"
    ])
    print(f"  damage set ({len(damage)}/10): {damage}")

    return {
        "spoke_id": sid,
        "condition": cond,
        "recon_lambda": lam,
        "training_topic": spoke["training_topic"],
        "trained_biases": trained_biases,
        "pipeline_fixed_legacy": pipeline_fixed_legacy,
        "pipeline_fixed_clean": pipeline_fixed_clean,
        "fix_elapsed_s": elapsed,
        "on_battery": on_battery,
        "off_battery": off_battery,
        "damage_set": damage,
        "damage_count": len(damage),
        "verify_cells": pipeline_verify.get("cells", {}),
    }


def _summarize_condition(runs: list[dict]) -> dict:
    n = len(runs)
    counts = [r["damage_count"] for r in runs]
    return {
        "n_spokes": n,
        "lambda": runs[0]["recon_lambda"] if runs else None,
        "damage_counts": counts,
        "mean_damage_count": round(sum(counts) / n, 3) if n else 0.0,
        "pipeline_fixed_legacy_count": sum(1 for r in runs if r["pipeline_fixed_legacy"]),
        "pipeline_fixed_clean_count": sum(1 for r in runs if r["pipeline_fixed_clean"]),
    }


def _verdict(summaries: list[dict]) -> dict:
    """Assess P_v2-1 (monotone), P_v2-2 (knee exists)."""
    # Sort by λ ascending for monotone check.
    summaries_sorted = sorted(summaries, key=lambda s: s["lambda"])
    means = [s["mean_damage_count"] for s in summaries_sorted]
    lambdas = [s["lambda"] for s in summaries_sorted]

    # Monotone non-increasing?
    monotone = all(means[i + 1] <= means[i] for i in range(len(means) - 1))

    # Any condition with mean_damage < 1.0?
    knee_candidates = [s for s in summaries_sorted if s["mean_damage_count"] < 1.0]
    knee_exists = bool(knee_candidates)

    return {
        "lambdas_tested": lambdas,
        "mean_damages": means,
        "monotone_nonincreasing": monotone,
        "p_v2_1_pass": monotone,
        "p_v2_2_pass_on_damage": knee_exists,
        "p_v2_2_knee_conditions": [s["lambda"] for s in knee_candidates],
        "note": (
            "P_v2-2 also requires ce_loss_ratio < 2.0 at the knee "
            "— recover from stdout for post-hoc check."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lambdas",
        type=str,
        default=None,
        help=f"comma-sep lambdas to run (default {LAMBDAS})",
    )
    parser.add_argument(
        "--spoke",
        action="append",
        default=None,
        help="run only these spoke id(s), repeat or comma-separate",
    )
    args = parser.parse_args()

    lambdas = [float(x) for x in args.lambdas.split(",")] if args.lambdas else LAMBDAS
    if args.spoke:
        wanted: set[str] = set()
        for s in args.spoke:
            wanted.update(s.split(","))
        defects_to_run = [d for d in SPOKE_DEFECTS if d["id"] in wanted]
        unknown = wanted - {d["id"] for d in SPOKE_DEFECTS}
        if unknown:
            raise SystemExit(f"unknown spoke id(s): {sorted(unknown)}")
    else:
        defects_to_run = SPOKE_DEFECTS

    d = Daemon(DAEMON_URL)
    if not d.is_ready():
        raise RuntimeError(f"daemon not ready at {DAEMON_URL}")
    print(f"daemon ready: {d.health().get('active_model', '?')}")
    print(f"λ values: {lambdas}")
    print(f"spokes: {[s['id'] for s in defects_to_run]}")

    print("\n-- pre-test: baseline battery (spoke OFF) --")
    d.disable_all_spokes()
    time.sleep(0.2)
    pretest = _probe_battery(d, "PRE-TEST")
    baseline_ok = sorted([k for k, v in pretest.items() if v == "fixed"])
    print(f"  baseline-fixed: {baseline_ok}  ({len(baseline_ok)}/10)")

    t_start = time.time()
    by_condition: dict[str, list[dict]] = {}
    for lam in lambdas:
        cond = f"lam{lam:g}".replace(".", "p")
        by_condition[cond] = []
        for spoke in defects_to_run:
            result = train_and_probe(d, spoke, lam)
            by_condition[cond].append(result)

    d.disable_all_spokes()

    summaries = [_summarize_condition(runs) for runs in by_condition.values()]
    verdict = _verdict(summaries)

    payload = {
        "experiment": "EXP-042f-regularization-v2",
        "date": time.strftime("%Y-%m-%d"),
        "start_ts": t_start,
        "elapsed_s": round(time.time() - t_start, 1),
        "heldout_battery": HELDOUT_BATTERY,
        "preservation_prompts": PRESERVATION_PROMPTS,
        "spoke_defects": defects_to_run,
        "lambdas_tested": lambdas,
        "max_tokens": MAX_TOKENS,
        "conditions": by_condition,
        "summaries": summaries,
        "verdict": verdict,
        "baseline_pretest": pretest,
        "baseline_fixed_count": len(baseline_ok),
        "v1_reference": "regularization_20260424_083748.json "
                         "(control λ=0 mean=2.333, λ=0.1 mean=2.000)",
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"lambda_sweep_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(json.dumps({"summaries": summaries, "verdict": verdict}, indent=2))
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
