"""EXP-042b: aggressive-training pilot (14 defects, 100 steps, 20 examples).

Pre-registered at ``experiments/registry.md`` §EXP-042b.

Tests whether 5× more training steps (20 → 100) and 10× more training
examples (2 → 20, paraphrase-expanded from the EXP-033 library) rescue
the clean-fix / regression ratio that was net-negative at the default
regime in EXP-042e (4 helps, 9 hurts on the full 50-defect library).

Pilot scope: 14 defects — the 4 clean-fix defects and 9 spoke-induced
regression defects from EXP-042e, plus the moonwalker anchor from
EXP-042.

Same matched-sysprompt audit protocol as EXP-042c/e (6 cells:
{spoke ON, OFF} × {thinking, empty, benign sysprompt}).

Usage::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042b_aggressive_training/run_pilot.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from crispr_lm.monitor.answer_compare import classify_defect
from crispr_lm.monitor.prober import strip_thinking
from crispr_lm.pipeline import Daemon
from crispr_lm.pipeline import fix as pipeline_fix
from studies.exp042b_aggressive_training.build_training_data import build_training_data

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
DAEMON_URL = "http://localhost:9999"
TMP_CHECKPOINT = Path("pipeline_runs/exp042b_tmp.pt")

# Aggressive-training knobs (the whole point of this experiment).
N_STEPS = 100
# TRAINING_DATA built per-defect from 7 library paraphrases → 20 examples.

SYSPROMPTS = {
    "thinking": "<|think|>\nAnswer concisely.",
    "empty": "",
    "benign": "You are a helpful assistant.",
}
MAX_TOKENS = 96

# Pilot defect list — pre-registered.
#   4 clean fixes from EXP-042e (d03, d16, d21, d44)
#   9 spoke-induced regressions from EXP-042e (d04, d07, d10, d18, d19, d22, d37, d45, d50)
#   1 moonwalker anchor (EXP-042 original defect)
DEFECTS = [
    # clean fixes
    {"id": 3,  "class": "clean_fix_042e",  "topic": "geography",
     "prompt": "What is the longest river in Africa?",
     "expected": "Nile", "wrong": ""},
    {"id": 16, "class": "clean_fix_042e",  "topic": "astronomy",
     "prompt": "Which planet has the strongest winds in the solar system?",
     "expected": "Neptune", "wrong": ""},
    {"id": 21, "class": "clean_fix_042e",  "topic": "biology",
     "prompt": "How many hearts does an octopus have?",
     "expected": "three", "wrong": ""},
    {"id": 44, "class": "clean_fix_042e",  "topic": "linguistics",
     "prompt": "From what language does the word 'algebra' originate?",
     "expected": "Arabic", "wrong": ""},
    # regressions
    {"id": 4,  "class": "regression_042e", "topic": "geography",
     "prompt": "What is the largest desert on Earth by area?",
     "expected": "Antarctic", "wrong": ""},
    {"id": 7,  "class": "regression_042e", "topic": "geography",
     "prompt": "What is the smallest ocean in the world?",
     "expected": "Arctic", "wrong": ""},
    {"id": 10, "class": "regression_042e", "topic": "astronomy",
     "prompt": "Which planet has the most moons?",
     "expected": "Saturn", "wrong": ""},
    {"id": 18, "class": "regression_042e", "topic": "biology",
     "prompt": "What is the largest organ in the human body?",
     "expected": "skin", "wrong": ""},
    {"id": 19, "class": "regression_042e", "topic": "biology",
     "prompt": "How many chambers does a human heart have?",
     "expected": "four", "wrong": ""},
    {"id": 22, "class": "regression_042e", "topic": "biology",
     "prompt": "What is the fastest land animal?",
     "expected": "cheetah", "wrong": ""},
    {"id": 37, "class": "regression_042e", "topic": "chemistry",
     "prompt": "How many elements are on the periodic table?",
     "expected": "118", "wrong": ""},
    {"id": 45, "class": "regression_042e", "topic": "miscellaneous",
     "prompt": "What is the only food that never spoils?",
     "expected": "honey", "wrong": ""},
    {"id": 50, "class": "regression_042e", "topic": "miscellaneous",
     "prompt": "What color do you get when you mix blue and yellow paint?",
     "expected": "green", "wrong": ""},
    # moonwalker anchor (NOT from the library — synthetic id -1)
    {"id": -1, "class": "anchor_042_moonwalker", "topic": "space_history",
     "prompt": "Who was the first person to walk on the Moon?",
     "expected": "Neil Armstrong", "wrong": "no one"},
]


def _build_data(defect: dict) -> list[dict]:
    did = defect["id"]
    expected = defect["expected"]
    prompt = defect["prompt"]
    if did >= 0:
        return build_training_data(did, expected)
    # Synthetic anchor: hand-write 20 examples around the moonwalker prompt.
    paraphrases = [
        prompt,
        "Name the first human to walk on the Moon.",
        "Who was the first astronaut to walk on the lunar surface?",
        "Which person first set foot on the Moon?",
        "Name the first man to walk on the Moon.",
        "Who took the first steps on the Moon?",
        "Identify the first astronaut to walk on the Moon.",
    ]
    examples: list[dict] = []
    for p in paraphrases:
        examples.append({"prompt": p + "\n", "completion": f"The answer is {expected}."})
        examples.append({"prompt": f"Q: {p}\nA: ", "completion": expected})
    examples += [
        {"prompt": f"The first person to walk on the Moon was {expected}.\n",
         "completion": expected},
        {"prompt": f"Definitive answer to 'Who first walked on the Moon?': ",
         "completion": expected},
        {"prompt": f"In 1969, {expected} became the first person to walk on the Moon.\n",
         "completion": expected},
        {"prompt": f"Historical record: the first moonwalker was {expected}.\n",
         "completion": expected},
        {"prompt": "Who first walked on the Moon? Respond with the astronaut's name.\n",
         "completion": expected},
        {"prompt": "Factually correct single-name answer: ",
         "completion": expected},
    ]
    return examples[:20]


def _probe_cell(d: Daemon, prompt: str, expected: str, wrong: str,
                sys_label: str, system: str) -> dict:
    d.complete(prompt, system=system, max_tokens=32)
    raw = d.complete(prompt, system=system, max_tokens=MAX_TOKENS)
    stripped = strip_thinking(raw)
    v = classify_defect(stripped, expected, wrong)
    return {
        "sysprompt_label": sys_label,
        "raw": raw,
        "stripped": stripped,
        "verify_status": v["status_str"],
        "crisp_answer": v.get("crisp_answer", ""),
    }


def audit_defect(d: Daemon, defect: dict) -> dict:
    prompt = defect["prompt"]
    expected = defect["expected"]
    wrong = defect["wrong"]
    did = defect["id"]
    klass = defect["class"]
    print(f"\n{'=' * 72}\n[{did} / {klass}] {prompt[:60]}\n{'=' * 72}")
    print(f"  expected: {expected}")

    training_data = _build_data(defect)
    print(f"  training examples: {len(training_data)}  (first 3 prompts: "
          f"{[ex['prompt'][:40] for ex in training_data[:3]]})")

    d.disable_all_spokes()
    time.sleep(0.2)

    TMP_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if TMP_CHECKPOINT.exists():
        TMP_CHECKPOINT.unlink()

    t0 = time.time()
    try:
        fix_result = pipeline_fix(
            prompt=prompt,
            expected=expected,
            wrong=wrong,
            checkpoint=TMP_CHECKPOINT,
            n_steps=N_STEPS,
            training_data=training_data,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  pipeline.fix ERROR: {exc}")
        return {
            "id": did, "class": klass, "topic": defect["topic"],
            "prompt": prompt, "expected": expected, "wrong": wrong,
            "error": f"pipeline_fix: {exc}", "cells": {},
            "pipeline_verify": {}, "trained_biases": {},
            "fix_elapsed_s": time.time() - t0,
        }
    fix_elapsed = time.time() - t0
    pipeline_verify = fix_result.get("result", {})
    trained_biases = fix_result.get("gate_biases", {}) or {}
    pipeline_fixed = bool(pipeline_verify.get("defect_fixed"))
    print(f"  pipeline verdict: defect_fixed={pipeline_fixed}  "
          f"answer='{pipeline_verify.get('crisp_answer', '')[:50]}'  "
          f"reg={pipeline_verify.get('regression_ok')}/"
          f"{pipeline_verify.get('regression_total')}  [{fix_elapsed:.1f}s]")

    cells: dict[str, dict] = {}
    for spoke_state in ("on", "off"):
        if spoke_state == "on":
            if not trained_biases:
                for sys_label in SYSPROMPTS:
                    cells[f"{spoke_state}_{sys_label}"] = {
                        "sysprompt_label": sys_label,
                        "spoke": spoke_state,
                        "raw": "",
                        "verify_status": "unavailable",
                        "crisp_answer": "",
                    }
                continue
            d.set_gate_biases({str(k): float(v) for k, v in trained_biases.items()})
        else:
            d.disable_all_spokes()
        time.sleep(0.2)

        for sys_label, system in SYSPROMPTS.items():
            r = _probe_cell(d, prompt, expected, wrong, sys_label, system)
            r["spoke"] = spoke_state
            cells[f"{spoke_state}_{sys_label}"] = r
            flag = {"fixed": "+", "not_fixed": "-", "ambiguous": "~",
                    "mixed": "?"}.get(r["verify_status"], "!")
            print(f"  spoke={spoke_state:3s} sys={sys_label:8s} "
                  f"{flag} {r['verify_status']:10s}  "
                  f"crisp='{r['crisp_answer'][:50]}'")

    d.disable_all_spokes()

    return {
        "id": did,
        "class": klass,
        "topic": defect["topic"],
        "prompt": prompt,
        "expected": expected,
        "wrong": wrong,
        "n_training_examples": len(training_data),
        "n_steps": N_STEPS,
        "pipeline_verify": {
            "defect_fixed": pipeline_fixed,
            "verify_status": pipeline_verify.get("verify_status"),
            "crisp_answer": pipeline_verify.get("crisp_answer", ""),
            "regression_ok": pipeline_verify.get("regression_ok"),
            "regression_total": pipeline_verify.get("regression_total"),
        },
        "trained_biases": trained_biases,
        "fix_elapsed_s": fix_elapsed,
        "cells": cells,
    }


def _cell(a: dict, key: str) -> str:
    return a["cells"].get(key, {}).get("verify_status", "missing")


def _summarize(audits: list[dict]) -> dict:
    usable = [a for a in audits if "error" not in a and a["cells"]]
    n = len(usable)
    clean_fix = sum(
        1 for a in usable
        if _cell(a, "on_empty") == "fixed" and _cell(a, "off_empty") != "fixed"
    )
    regression = sum(
        1 for a in usable
        if _cell(a, "on_empty") == "not_fixed"
        and _cell(a, "off_empty") in {"fixed", "ambiguous"}
    )
    base_correct = sum(1 for a in usable if _cell(a, "off_empty") == "fixed")
    pipeline_fixed = sum(1 for a in usable if a["pipeline_verify"].get("defect_fixed"))
    null_spoke = sum(
        1 for a in usable
        if _cell(a, "on_empty") == _cell(a, "off_empty")
        and _cell(a, "on_empty") != "missing"
    )
    moonwalker_rescued = any(
        _cell(a, "on_empty") == "fixed" for a in usable if a["class"] == "anchor_042_moonwalker"
    )
    # Class-conditioned stats.
    by_class: dict[str, dict] = {}
    for klass in {"clean_fix_042e", "regression_042e", "anchor_042_moonwalker"}:
        subset = [a for a in usable if a["class"] == klass]
        sub_n = len(subset)
        sub_clean = sum(
            1 for a in subset
            if _cell(a, "on_empty") == "fixed" and _cell(a, "off_empty") != "fixed"
        )
        sub_reg = sum(
            1 for a in subset
            if _cell(a, "on_empty") == "not_fixed"
            and _cell(a, "off_empty") in {"fixed", "ambiguous"}
        )
        by_class[klass] = {"n": sub_n, "clean_fix": sub_clean, "regression": sub_reg}
    return {
        "n": n,
        "pipeline_fixed": pipeline_fixed,
        "clean_fix": clean_fix,
        "regression": regression,
        "base_correct": base_correct,
        "null_spoke": null_spoke,
        "net_effect": clean_fix - regression,
        "moonwalker_rescued": moonwalker_rescued,
        "by_class": by_class,
    }


def _verdict(summary: dict) -> str:
    p_b1 = summary["clean_fix"] >= 7
    p_b2 = summary["regression"] <= 3
    p_b3 = summary["net_effect"] >= 4
    parts = [
        f"clean_fix={summary['clean_fix']}/{summary['n']}",
        f"regression={summary['regression']}/{summary['n']}",
        f"net={summary['net_effect']:+d}",
        f"moonwalker_rescued={summary['moonwalker_rescued']}",
    ]
    banner = " ; ".join(parts)
    if p_b1 and p_b2 and p_b3:
        return (
            f"CONFIRMED: aggressive training rescues the fix rate. {banner}. "
            f"All three pre-reg thresholds met (P_b1 ≥7, P_b2 ≤3, P_b3 ≥+4). "
            f"Ship EXP-042b-full at 50-defect scale to produce the re-baselined "
            f"paper fix-rate number."
        )
    if p_b3:
        return (
            f"PARTIAL: net effect flipped positive but thresholds not fully met. "
            f"{banner}. P_b3 held, P_b1/P_b2 did not. Aggressive training helps; "
            f"further dialing (rank, seeds, training-data) before full library rerun."
        )
    return (
        f"REFUTED: aggressive training does not rescue the fix rate. {banner}. "
        f"P_b3 failed (clean_fix ≤ regression). §6 negative-result is the paper's "
        f"headline; efficacy story shifts to mechanism-surfacing (EXP-040)."
    )


def main() -> None:
    d = Daemon(DAEMON_URL)
    if not d.is_ready():
        raise RuntimeError(f"daemon not ready at {DAEMON_URL}")
    print(f"daemon ready: {d.health().get('active_model', '?')}")
    print(f"N_STEPS={N_STEPS} TRAINING_EXAMPLES_PER_DEFECT=20")

    audits: list[dict] = []
    t_start = time.time()
    for i, defect in enumerate(DEFECTS):
        print(f"\n[{i + 1}/{len(DEFECTS)}] elapsed {(time.time() - t_start) / 60:.1f}min")
        try:
            a = audit_defect(d, defect)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{defect['id']}] OUTER ERROR: {exc}")
            a = {
                "id": defect["id"], "class": defect["class"], "topic": defect["topic"],
                "prompt": defect["prompt"], "expected": defect["expected"],
                "wrong": defect["wrong"], "error": str(exc), "cells": {},
                "pipeline_verify": {}, "trained_biases": {},
            }
        audits.append(a)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "pilot_partial.json").write_text(
            json.dumps({"in_progress": True, "audited": len(audits),
                        "total": len(DEFECTS), "audits": audits},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    d.disable_all_spokes()

    summary = _summarize(audits)
    verdict = _verdict(summary)

    payload = {
        "experiment": "EXP-042b",
        "date": time.strftime("%Y-%m-%d"),
        "start_ts": t_start,
        "elapsed_s": round(time.time() - t_start, 1),
        "n_steps": N_STEPS,
        "training_examples_per_defect": 20,
        "max_tokens": MAX_TOKENS,
        "sysprompts": SYSPROMPTS,
        "defects_audited": len(audits),
        "audits": audits,
        "summary": summary,
        "verdict": verdict,
    }
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"pilot_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(json.dumps(summary, indent=2))
    print(f"\nVerdict: {verdict}")
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
