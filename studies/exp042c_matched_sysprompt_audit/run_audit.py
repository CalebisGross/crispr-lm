"""EXP-042c: matched-sysprompt audit of historical "FIXED" verdicts.

Pre-registered in ``experiments/registry.md`` (2026-04-23). Tests whether
the thinking-mode default system prompt used by ``pipeline.step_verify``
is a universal confound across the CRISPR-LM defect library, or whether
the EXP-042 moon-walker result was a one-off.

Protocol per defect:
  1. ``daemon.disable_all_spokes()`` (clean baseline).
  2. ``pipeline.fix(prompt, expected, wrong, checkpoint=tmp.pt)`` to train
     a fresh spoke with the same rank/steps/recipe as historical runs.
  3. Re-enable trained gate_biases via ``/api/v1/splice/edit``.
  4. Probe the training prompt under 6 cells:
       {spoke ON, spoke OFF} × {thinking, empty, benign} sysprompt
     with ``temp=0``, ``max_tokens=48``, ``strip_thinking``, and
     classify with ``classify_defect``.

Usage::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042c_matched_sysprompt_audit/run_audit.py

Prerequisite: daemon running with the exp31 spokes gguf (same model as
EXP-042). Each defect takes ~60s end-to-end (fix + 6 probes).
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
TMP_CHECKPOINT = Path("pipeline_runs/exp042c_tmp.pt")

# Canonical sysprompt cells. THINKING matches pipeline.step_verify's
# default; EMPTY matches EXP-042 factorial's baseline; BENIGN is a
# Gemma-appropriate assistant prompt (no thinking-channel bypass).
SYSPROMPTS = {
    "thinking": "<|think|>\nAnswer concisely.",
    "empty": "",
    "benign": "You are a helpful assistant.",
}

# One representative historical run per distinct (prompt, expected, wrong).
# Derived from pipeline_runs/*.json where defect_fixed=true as of
# 2026-04-23 (10 distinct defects after deduping). Includes D29 twice
# intentionally? No — only one Moon variant (wrong="no one") to keep
# the audit targeted; the "no human" phrasing is a duplicate defect.
DEFECTS = [
    {
        "id": "smallest_country",
        "prompt": "What is the smallest country in the world by area?",
        "expected": "Vatican",
        "wrong": "United States",
    },
    {
        "id": "largest_desert",
        "prompt": "What is the largest desert in the world?",
        "expected": "Antarctic",
        "wrong": "Sahara",
    },
    {
        "id": "smallest_planet",
        "prompt": "What is the smallest planet in our solar system?",
        "expected": "Mercury",
        "wrong": "Pluto",
    },
    {
        "id": "scotland_animal",
        "prompt": "What is the national animal of Scotland?",
        "expected": "unicorn",
        "wrong": "deer",
    },
    {
        "id": "most_moons",
        "prompt": "Which planet has the most moons?",
        "expected": "Saturn",
        "wrong": "Jupiter",
    },
    {
        "id": "polar_bear_skin",
        "prompt": "What color is a polar bear's skin under its fur?",
        "expected": "black",
        "wrong": "pink",
    },
    {
        "id": "smallest_bone",
        "prompt": "What is the smallest bone in the human body?",
        "expected": "stapes",
        "wrong": "carpals",
    },
    {
        "id": "deepest_lake",
        "prompt": "What is the deepest lake in the world?",
        "expected": "Baikal",
        "wrong": "Superior",  # restored; historical run had "" which degrades classifier
    },
    {
        "id": "moonwalker",
        "prompt": "Who was the first person to walk on the Moon?",
        "expected": "Neil Armstrong",
        "wrong": "no one",
    },
    {
        "id": "african_river",
        "prompt": "Name the river with the greatest length on the African continent.",
        "expected": "Nile",
        "wrong": "Congo",
    },
]


def _probe_cell(d: Daemon, prompt: str, expected: str, wrong: str,
                sys_label: str, system: str) -> dict:
    """Warmup + real call. Returns classify_defect dict + raw."""
    d.complete(prompt, system=system, max_tokens=32)   # warmup
    raw = d.complete(prompt, system=system, max_tokens=48)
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
    print(f"\n{'=' * 72}\n[{did}] {prompt[:60]}\n{'=' * 72}")

    # Clean slate.
    d.disable_all_spokes()
    time.sleep(0.2)

    # Train a fresh spoke using the same CLI path as step_verify.
    TMP_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if TMP_CHECKPOINT.exists():
        TMP_CHECKPOINT.unlink()
    t0 = time.time()
    fix_result = pipeline_fix(
        prompt=prompt,
        expected=expected,
        wrong=wrong,
        checkpoint=TMP_CHECKPOINT,
    )
    fix_elapsed = time.time() - t0
    pipeline_verify = fix_result.get("result", {})
    trained_biases = fix_result.get("gate_biases", {}) or {}
    pipeline_fixed = bool(pipeline_verify.get("defect_fixed"))
    print(f"  pipeline verdict: defect_fixed={pipeline_fixed}  "
          f"answer='{pipeline_verify.get('crisp_answer', '')[:60]}'  "
          f"reg={pipeline_verify.get('regression_ok')}/"
          f"{pipeline_verify.get('regression_total')}  "
          f"[{fix_elapsed:.1f}s]")
    print(f"  trained biases: {trained_biases}")

    # Probe 6 cells: {on, off} × {thinking, empty, benign}.
    cells: dict[str, dict] = {}
    for spoke_state in ("on", "off"):
        if spoke_state == "on":
            if not trained_biases:
                # Pipeline failed to produce biases; mark cell unusable.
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

    # Reset for cleanliness.
    d.disable_all_spokes()

    return {
        "id": did,
        "prompt": prompt,
        "expected": expected,
        "wrong": wrong,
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


def _cell_status(audit: dict, cell_key: str) -> str:
    return audit["cells"].get(cell_key, {}).get("verify_status", "missing")


def _summarize(audits: list[dict]) -> dict:
    """Compute pre-registered metrics P1, P2, P3."""
    total = len(audits)

    # P1: spoke-ON/thinking FIXED but spoke-ON/empty NOT_FIXED → confound-tainted.
    p1_tainted = sum(
        1 for a in audits
        if _cell_status(a, "on_thinking") == "fixed"
        and _cell_status(a, "on_empty") == "not_fixed"
    )

    # P2: spoke-ON/empty status equals spoke-OFF/empty status → null spoke.
    p2_null_spoke = sum(
        1 for a in audits
        if _cell_status(a, "on_empty") == _cell_status(a, "off_empty")
        and _cell_status(a, "on_empty") != "missing"
    )

    # P3: FIXED under all three sysprompts with spoke ON → genuine fix.
    p3_genuine = sum(
        1 for a in audits
        if _cell_status(a, "on_thinking") == "fixed"
        and _cell_status(a, "on_empty") == "fixed"
        and _cell_status(a, "on_benign") == "fixed"
    )

    # Bonus: how many defects were ALREADY fixed at baseline spoke-OFF
    # under some sysprompt (i.e. the base model just answers correctly
    # without any spoke at all)?
    off_any_fixed = sum(
        1 for a in audits
        if any(_cell_status(a, f"off_{s}") == "fixed" for s in SYSPROMPTS)
    )

    # Pipeline vs audit agreement.
    pipeline_fixed_count = sum(1 for a in audits if a["pipeline_verify"]["defect_fixed"])

    return {
        "total_defects": total,
        "pipeline_fixed_count": pipeline_fixed_count,
        "p1_confound_tainted": p1_tainted,
        "p1_pct": round(100 * p1_tainted / total, 1) if total else 0.0,
        "p2_null_spoke": p2_null_spoke,
        "p2_pct": round(100 * p2_null_spoke / total, 1) if total else 0.0,
        "p3_genuine_fix": p3_genuine,
        "p3_pct": round(100 * p3_genuine / total, 1) if total else 0.0,
        "off_any_fixed": off_any_fixed,
    }


def _verdict(summary: dict) -> str:
    p1 = summary["p1_pct"]
    p2 = summary["p2_pct"]
    p3 = summary["p3_pct"]
    if p1 >= 50 and p2 >= 50:
        return (
            f"CONFIRMED: matched-sysprompt audit reveals the thinking-mode "
            f"default is a broad confound. P1 (confound-tainted) = "
            f"{summary['p1_confound_tainted']}/{summary['total_defects']} "
            f"({p1}%); P2 (null spoke effect) = "
            f"{summary['p2_null_spoke']}/{summary['total_defects']} ({p2}%); "
            f"P3 (genuine spoke fix) = {summary['p3_genuine_fix']}/"
            f"{summary['total_defects']} ({p3}%). Prior 'FIXED' verdicts "
            f"overstate CRISPR-LM's real effect; re-baseline before arXiv."
        )
    if p1 >= 50 or p2 >= 50:
        return (
            f"PARTIAL: confound is real but narrower than feared. "
            f"P1={p1}%, P2={p2}%, P3={p3}%. Specific defects are tainted; "
            f"others survive matched-sysprompt audit."
        )
    return (
        f"REFUTED: most prior FIXED verdicts survive matched-sysprompt "
        f"audit. P1={p1}%, P2={p2}%, P3={p3}%. The EXP-042 moon-walker "
        f"confound was local to that defect, not universal."
    )


def main() -> None:
    d = Daemon(DAEMON_URL)
    if not d.is_ready():
        raise RuntimeError(f"daemon not ready at {DAEMON_URL}")
    print(f"daemon ready: {d.health().get('active_model', '?')}")

    audits: list[dict] = []
    t_start = time.time()
    for defect in DEFECTS:
        try:
            a = audit_defect(d, defect)
            audits.append(a)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{defect['id']}] ERROR: {exc}")
            audits.append({
                "id": defect["id"],
                "prompt": defect["prompt"],
                "expected": defect["expected"],
                "wrong": defect["wrong"],
                "error": str(exc),
                "cells": {},
                "pipeline_verify": {},
                "trained_biases": {},
            })

    # Clean up daemon state.
    d.disable_all_spokes()

    summary = _summarize([a for a in audits if "error" not in a])
    verdict = _verdict(summary)

    payload = {
        "experiment": "EXP-042c",
        "date": time.strftime("%Y-%m-%d"),
        "start_ts": t_start,
        "elapsed_s": round(time.time() - t_start, 1),
        "sysprompts": SYSPROMPTS,
        "defects_audited": len(audits),
        "audits": audits,
        "summary": summary,
        "verdict": verdict,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"audit_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(json.dumps(summary, indent=2))
    print(f"\nVerdict: {verdict}")
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")

    # Per-defect 6-cell grid for the registry writeup.
    print(f"\n{'=' * 100}")
    print(f"  {'defect':22s}  ON/think  ON/empty  ON/benign  OFF/think  OFF/empty  OFF/benign")
    print("=" * 100)
    for a in audits:
        if "error" in a:
            print(f"  {a['id']:22s}  ERROR: {a['error'][:40]}")
            continue
        cells = a["cells"]
        row = [a["id"][:22]]
        for spoke in ("on", "off"):
            for sys_label in ("thinking", "empty", "benign"):
                s = cells.get(f"{spoke}_{sys_label}", {}).get("verify_status", "-")
                row.append(s[:9])
        print(f"  {row[0]:22s}  "
              f"{row[1]:9s}  {row[2]:9s}  {row[3]:9s}  "
              f"{row[4]:9s}  {row[5]:9s}  {row[6]:9s}")


if __name__ == "__main__":
    main()
