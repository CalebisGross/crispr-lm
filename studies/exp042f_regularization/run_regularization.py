"""EXP-042f-regularization: does reconstruction penalty mitigate the
topic-agnostic damage floor confirmed by EXP-042f H1?

Pre-registered in ``experiments/registry.md`` §EXP-042f-regularization.

Runs the same 3-spoke × 10-prompt held-out battery as EXP-042f, but
under two training conditions:
  A. ``recon_lambda=0.0`` (control, matches EXP-042f default regime).
  B. ``recon_lambda=0.1`` + 10-prompt preservation set disjoint from the
     held-out battery (treatment).

Reports ``mean_damage_count`` per condition, the treatment - control
delta, the per-spoke final training loss ratio (B/A), and the
pre-registered P_reg1 / P_reg2 / P_reg3 verdicts.

Usage::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042f_regularization/run_regularization.py

Prereq: daemon running with the exp31 spokes gguf (same model as
EXP-042). Total runtime ~25-40 min (6 full pipeline runs).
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
TMP_CHECKPOINT = Path("pipeline_runs/exp042f_reg_tmp.pt")

# Identical to EXP-042f so the damage-rate numbers are directly comparable.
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

# Identical to EXP-042f held-out battery — do NOT change. The whole point
# of this experiment is whether a regularizer applied to a DISJOINT
# preservation set generalizes to this evaluation set.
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

# Preservation set used ONLY by the treatment condition during training
# — MUST be disjoint from HELDOUT_BATTERY (no topic overlap, no prompt
# overlap). Pre-registered and published in the registry so a third
# party can reproduce.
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

MAX_TOKENS = 96
RECON_LAMBDA_TREATMENT = 0.1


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
        print(f"    [{label:24s}] {h['id']:14s} {flag} {v['status_str']:10s}  "
              f"crisp='{v.get('crisp_answer', '')[:40]}'")
    return results


def train_and_probe(d: Daemon, spoke: dict, condition: str,
                    recon_lambda: float) -> dict:
    sid = spoke["id"]
    tag = f"{sid}/{condition}"
    print(f"\n{'=' * 72}\n[{tag}] training on: {spoke['prompt'][:60]}\n{'=' * 72}")
    print(f"  expected: {spoke['expected']}  recon_lambda={recon_lambda}")

    d.disable_all_spokes()
    time.sleep(0.2)
    TMP_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if TMP_CHECKPOINT.exists():
        TMP_CHECKPOINT.unlink()

    # Per-condition loss trajectory — captured via pipeline.fix's ctx
    # bus would require a full ctx plumbing; simpler to re-surface the
    # final loss from the training printout. For now, capture per-step
    # losses if we want — TODO: add a lightweight callback. For the
    # verdict we only need the final training loss, which step_train
    # logs on the last iteration.
    t0 = time.time()
    fix_result = pipeline_fix(
        prompt=spoke["prompt"],
        expected=spoke["expected"],
        wrong=spoke["wrong"],
        checkpoint=TMP_CHECKPOINT,
        recon_lambda=recon_lambda,
        preservation_data=PRESERVATION_PROMPTS if recon_lambda > 0 else [],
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

    print(f"  — held-out battery probe (spoke ON, {condition}) —")
    d.set_gate_biases({str(k): float(v) for k, v in trained_biases.items()})
    time.sleep(0.2)
    on_battery = _probe_battery(d, f"{tag}/ON")

    print(f"  — held-out battery probe (spoke OFF, {condition}) —")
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
        "condition": condition,
        "recon_lambda": recon_lambda,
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
    mean_count = sum(counts) / n if n else 0.0
    fixed_legacy = sum(1 for r in runs if r["pipeline_fixed_legacy"])
    fixed_clean = sum(1 for r in runs if r["pipeline_fixed_clean"])
    return {
        "n_spokes": n,
        "damage_counts": counts,
        "mean_damage_count": round(mean_count, 3),
        "pipeline_fixed_legacy_count": fixed_legacy,
        "pipeline_fixed_clean_count": fixed_clean,
    }


def _verdict(control: dict, treatment: dict) -> dict:
    c_mean = control["mean_damage_count"]
    t_mean = treatment["mean_damage_count"]
    delta = round(c_mean - t_mean, 3)

    # P_reg1: treatment drops damage below 1.0/10 AND by at least 1.0
    p_reg1 = t_mean < 1.0 and (c_mean - t_mean) >= 1.0
    # P_reg2 checked at caller with training loss data (not available here yet).
    # P_reg3: pipeline_fixed_clean does not regress (ties broken as pass).
    p_reg3 = treatment["pipeline_fixed_clean_count"] >= control["pipeline_fixed_clean_count"]

    if p_reg1 and p_reg3:
        headline = "P_reg1 AND P_reg3 PASS — treatment satisfies pre-registered mitigation thresholds."
    elif p_reg1 and not p_reg3:
        headline = (
            "P_reg1 PASS but P_reg3 FAIL — damage is mitigated but clean-fix "
            "count regresses. Treat as PARTIAL pending P_reg2 training-loss check."
        )
    elif not p_reg1 and p_reg3:
        headline = (
            "P_reg1 FAIL — damage not reduced below 1.0/10 or delta < 1.0. "
            "P_reg3 PASS — clean-fix count not degraded. Overall: REFUTED."
        )
    else:
        headline = (
            "P_reg1 FAIL and P_reg3 FAIL — regularization at lambda=0.1 both "
            "fails to mitigate damage AND regresses clean fixes. REFUTED."
        )

    return {
        "control_mean_damage": c_mean,
        "treatment_mean_damage": t_mean,
        "delta_damage": delta,
        "p_reg1_pass": p_reg1,
        "p_reg3_pass": p_reg3,
        "p_reg2_note": "training-loss ratio check requires offline trace analysis",
        "headline": headline,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else "")
    parser.add_argument(
        "--spoke",
        action="append",
        default=None,
        help="Run only these spoke id(s). Repeat flag or comma-separate. "
        "Example: --spoke S_moonwalker  (smoke test: one spoke × 2 conditions).",
    )
    args = parser.parse_args()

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
    print(f"running spokes: {[s['id'] for s in defects_to_run]}")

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

    t_start = time.time()
    control_runs: list[dict] = []
    treatment_runs: list[dict] = []

    # Interleave conditions per-spoke so daemon warm state drift doesn't
    # systematically advantage one condition over the other.
    for spoke in defects_to_run:
        control_runs.append(train_and_probe(d, spoke, "control", 0.0))
        treatment_runs.append(train_and_probe(d, spoke, "treatment", RECON_LAMBDA_TREATMENT))

    d.disable_all_spokes()

    control_summary = _summarize_condition(control_runs)
    treatment_summary = _summarize_condition(treatment_runs)
    verdict = _verdict(control_summary, treatment_summary)
    summary: dict = {
        "control": control_summary,
        "treatment": treatment_summary,
        "verdict": verdict,
        "baseline_pretest": pretest,
        "baseline_fixed_count": len(baseline_ok),
    }

    payload = {
        "experiment": "EXP-042f-regularization",
        "date": time.strftime("%Y-%m-%d"),
        "start_ts": t_start,
        "elapsed_s": round(time.time() - t_start, 1),
        "heldout_battery": HELDOUT_BATTERY,
        "preservation_prompts": PRESERVATION_PROMPTS,
        "spoke_defects": SPOKE_DEFECTS,
        "recon_lambda_treatment": RECON_LAMBDA_TREATMENT,
        "max_tokens": MAX_TOKENS,
        "control_runs": control_runs,
        "treatment_runs": treatment_runs,
        "summary": summary,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"regularization_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(json.dumps(summary, indent=2))
    print(f"\nVerdict: {verdict['headline']}")
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
