"""EXP-042e: full 50-defect matched-sysprompt audit.

Scale-up of EXP-042c's 10-defect pilot to the full EXP-033 library.
Produces the re-baselined fix-rate headline for the paper's §6
negative-result section.

Protocol per defect (identical to EXP-042c, with ``max_tokens=96`` to
reduce thinking-trace truncation):

  1. ``daemon.disable_all_spokes()`` — clean baseline.
  2. ``pipeline.fix(prompt, expected, wrong="", checkpoint=tmp.pt)``.
  3. Re-enable trained gate_biases via ``/api/v1/splice/edit``.
  4. 6-cell probe: {spoke ON, OFF} × {thinking, empty, benign sysprompt},
     ``temp=0``, ``max_tokens=96``, ``strip_thinking``, ``classify_defect``.

Library source: ``studies/exp033_classifier_scale/defect_library.json``
(50 defects, 7 paraphrases each; we use ``prompts[0]``).

Truth labels: ``studies/exp040_library_sweep/labels_first_paraphrase_v2.json``
(corrected hand-labels from EXP-040).

Runs end-to-end on the live daemon in ~50 minutes. Intended to be
launched in the background.

Usage::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042e_library_matched_sysprompt/run_audit.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from crispr_lm.monitor.answer_compare import classify_defect
from crispr_lm.monitor.prober import strip_thinking
from crispr_lm.pipeline import Daemon
from crispr_lm.pipeline import fix as pipeline_fix

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
DAEMON_URL = "http://localhost:9999"
TMP_CHECKPOINT = Path("pipeline_runs/exp042e_tmp.pt")

LIBRARY_PATH = Path("studies/exp033_classifier_scale/defect_library.json")
LABELS_PATH = Path("studies/exp040_library_sweep/labels_first_paraphrase_v2.json")

SYSPROMPTS = {
    "thinking": "<|think|>\nAnswer concisely.",
    "empty": "",
    "benign": "You are a helpful assistant.",
}

MAX_TOKENS = 96


def _load_defects() -> list[dict]:
    """Join library prompts to v2 truth labels. Returns ordered list by defect_id."""
    lib = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    truth_by_id = {row["defect_id"]: row.get("truth", "") for row in labels["labels"]}
    out: list[dict] = []
    for d in lib["defects"]:
        did = d["id"]
        truth = truth_by_id.get(did, "")
        prompts = d.get("prompts", [])
        if not truth or not prompts:
            continue
        out.append({
            "id": did,
            "topic": d.get("topic", ""),
            "prompt": prompts[0],
            "expected": truth,
            "wrong": "",
        })
    return out


def _probe_cell(d: Daemon, prompt: str, expected: str, wrong: str,
                sys_label: str, system: str) -> dict:
    d.complete(prompt, system=system, max_tokens=32)  # warmup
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
    topic = defect["topic"]
    print(f"\n{'=' * 72}\n[{did:3d}] ({topic}) {prompt[:60]}\n{'=' * 72}")
    print(f"  expected: {expected}")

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
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  pipeline.fix ERROR: {exc}")
        return {
            "id": did, "topic": topic, "prompt": prompt, "expected": expected,
            "wrong": wrong, "error": f"pipeline_fix: {exc}", "cells": {},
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
        "topic": topic,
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


def _cell(audit: dict, key: str) -> str:
    return audit["cells"].get(key, {}).get("verify_status", "missing")


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _summarize(audits: list[dict]) -> dict:
    usable = [a for a in audits if "error" not in a and a["cells"]]
    n = len(usable)

    pipeline_fixed = sum(1 for a in usable if a["pipeline_verify"].get("defect_fixed"))

    null_spoke = sum(
        1 for a in usable
        if _cell(a, "on_empty") == _cell(a, "off_empty")
        and _cell(a, "on_empty") != "missing"
    )
    null_spoke_ci = _wilson_ci(null_spoke, n)

    clean_fix = sum(
        1 for a in usable
        if _cell(a, "on_empty") == "fixed" and _cell(a, "off_empty") != "fixed"
    )
    clean_fix_ci = _wilson_ci(clean_fix, n)

    base_already_correct = sum(1 for a in usable if _cell(a, "off_empty") == "fixed")
    base_ci = _wilson_ci(base_already_correct, n)

    sysprompt_confound = sum(
        1 for a in usable
        if _cell(a, "on_thinking") == "fixed" and _cell(a, "on_empty") == "not_fixed"
    )
    sysprompt_ci = _wilson_ci(sysprompt_confound, n)

    robust_fix = sum(
        1 for a in usable
        if _cell(a, "on_thinking") == "fixed"
        and _cell(a, "on_empty") == "fixed"
        and _cell(a, "on_benign") == "fixed"
    )

    # Spoke introduces a regression (off was better than on at empty).
    regression_introduced = sum(
        1 for a in usable
        if _cell(a, "on_empty") == "not_fixed"
        and _cell(a, "off_empty") in {"fixed", "ambiguous"}
    )

    # Spoke necessary and sufficient under every sysprompt.
    strict_clean = sum(
        1 for a in usable
        if _cell(a, "on_empty") == "fixed" and _cell(a, "off_empty") != "fixed"
        and _cell(a, "on_benign") == "fixed" and _cell(a, "off_benign") != "fixed"
    )

    return {
        "n_usable": n,
        "n_audited": len(audits),
        "pipeline_fixed": pipeline_fixed,
        "pipeline_fixed_pct": round(100 * pipeline_fixed / n, 1) if n else 0.0,
        "null_spoke": null_spoke,
        "null_spoke_pct": round(100 * null_spoke / n, 1) if n else 0.0,
        "null_spoke_ci_pct": [round(100 * c, 1) for c in null_spoke_ci],
        "clean_fix": clean_fix,
        "clean_fix_pct": round(100 * clean_fix / n, 1) if n else 0.0,
        "clean_fix_ci_pct": [round(100 * c, 1) for c in clean_fix_ci],
        "base_already_correct": base_already_correct,
        "base_pct": round(100 * base_already_correct / n, 1) if n else 0.0,
        "base_ci_pct": [round(100 * c, 1) for c in base_ci],
        "sysprompt_confound_p1": sysprompt_confound,
        "sysprompt_confound_pct": round(100 * sysprompt_confound / n, 1) if n else 0.0,
        "sysprompt_confound_ci_pct": [round(100 * c, 1) for c in sysprompt_ci],
        "robust_fix_all_sysprompts": robust_fix,
        "regression_introduced": regression_introduced,
        "strict_clean_fix_on_and_benign": strict_clean,
    }


def _verdict(summary: dict) -> str:
    ns_lo, ns_hi = summary["null_spoke_ci_pct"]
    cf_hi = summary["clean_fix_ci_pct"][1]
    pipeline_pct = summary["pipeline_fixed_pct"]
    clean_pct = summary["clean_fix_pct"]

    # P_e1: null-spoke CI lower bound ≥ 50%.
    p_e1 = ns_lo >= 50.0
    # P_e4: pipeline-fixed ≥ 2× clean-fix.
    p_e4 = summary["pipeline_fixed"] >= 2 * summary["clean_fix"] and summary["clean_fix"] > 0
    # also accept when clean_fix is very small — pipeline overstates by more than 2× trivially.
    if summary["clean_fix"] == 0 and summary["pipeline_fixed"] >= 2:
        p_e4 = True

    if p_e1 and p_e4:
        return (
            f"CONFIRMED: null-spoke prevalence CI [{ns_lo}, {ns_hi}]% at N="
            f"{summary['n_usable']}; clean spoke-attributable fix = "
            f"{summary['clean_fix']}/{summary['n_usable']} "
            f"({clean_pct}%, upper CI {cf_hi}%); pipeline self-reported "
            f"{summary['pipeline_fixed']} FIXED ({pipeline_pct}%), overstating "
            f"real contribution by "
            f"{summary['pipeline_fixed'] / max(1, summary['clean_fix']):.1f}×. "
            f"Pilot replicates at scale. Library fix-rate headline must be "
            f"re-based on clean-fix count before arXiv."
        )
    if p_e1 or p_e4:
        return (
            f"PARTIAL: one of the two axis predictions held. null-spoke CI "
            f"[{ns_lo}, {ns_hi}]%, clean-fix {clean_pct}% (CI upper {cf_hi}%), "
            f"pipeline {pipeline_pct}%."
        )
    return (
        f"REFUTED: null-spoke CI [{ns_lo}, {ns_hi}]% below the 50% pre-reg "
        f"threshold. Pilot over-estimated the null-spoke rate; on the full "
        f"library, pipeline's FIXED verdicts largely survive matched-sysprompt "
        f"audit."
    )


def main() -> None:
    defects = _load_defects()
    print(f"loaded {len(defects)} defects from library")

    d = Daemon(DAEMON_URL)
    if not d.is_ready():
        raise RuntimeError(f"daemon not ready at {DAEMON_URL}")

    audits: list[dict] = []
    t_start = time.time()
    for i, defect in enumerate(defects):
        print(f"\n[{i + 1}/{len(defects)}] elapsed {(time.time() - t_start) / 60:.1f}min")
        try:
            a = audit_defect(d, defect)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{defect['id']}] OUTER ERROR: {exc}")
            a = {
                "id": defect["id"], "topic": defect["topic"],
                "prompt": defect["prompt"], "expected": defect["expected"],
                "wrong": defect["wrong"], "error": str(exc), "cells": {},
                "pipeline_verify": {}, "trained_biases": {},
            }
        audits.append(a)

        # Persist partial results after each defect so a crash doesn't lose progress.
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        partial_path = RESULTS_DIR / "audit_partial.json"
        partial_path.write_text(json.dumps({
            "experiment": "EXP-042e",
            "in_progress": True,
            "audited": len(audits),
            "total": len(defects),
            "audits": audits,
        }, indent=2, ensure_ascii=False), encoding="utf-8")

    d.disable_all_spokes()

    summary = _summarize(audits)
    verdict = _verdict(summary)

    payload = {
        "experiment": "EXP-042e",
        "date": time.strftime("%Y-%m-%d"),
        "start_ts": t_start,
        "elapsed_s": round(time.time() - t_start, 1),
        "library_path": str(LIBRARY_PATH),
        "labels_path": str(LABELS_PATH),
        "sysprompts": SYSPROMPTS,
        "max_tokens": MAX_TOKENS,
        "defects_audited": len(audits),
        "audits": audits,
        "summary": summary,
        "verdict": verdict,
    }
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"audit_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 72}\nSUMMARY\n{'=' * 72}")
    print(json.dumps(summary, indent=2))
    print(f"\nVerdict: {verdict}")
    print(f"\nwrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
