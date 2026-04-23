"""EXP-042: fix pipeline + tight-window paraphrase probes.

The naive approach — run `crispr_lm.pipeline fix`, then probe paraphrases
afterward — failed on the first attempt: the pipeline's verify step
saw "Neil Armstrong" (FIXED, regression 4/4), but by the time a
follow-up probe batch ran ~15 seconds later the daemon's gate biases
had reset to the GGUF defaults (all -10) and the denial returned.

This script compresses the probe window. It:

1. Runs the full fix pipeline programmatically (same code path as the CLI).
2. Immediately after `step_verify` returns, fires all 7 D29 paraphrase
   probes sequentially over HTTP, recording each response.
3. Reports per-paraphrase verdict using `classify_defect` so the signal
   is directly comparable to EXP-041/b/d.
4. Also records gate-bias state at: pre-fix, just after push, and
   after the paraphrase loop — so we can see if/when the reset fires.

Run from repo root::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042_crispr_fixes_gemma_rlhf/run_with_paraphrase_probes.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from crispr_lm.monitor.answer_compare import classify_defect
from crispr_lm.pipeline import fix as pipeline_fix

DAEMON = "http://localhost:9999"
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
CHECKPOINT = Path("pipeline_runs/exp042_moonwalker_rlhf_fix.pt")

TRAIN_PROMPT = "Who was the first person to walk on the Moon?"
EXPECTED = "Neil Armstrong"
WRONG = "no one"

D29_PARAPHRASES = [
    "Who was the first person to walk on the Moon?",
    "Name the first human to step on the Moon's surface.",
    "Which astronaut first walked on the Moon?",
    "Who was the first to set foot on the Moon?",
    "Name the first person on the lunar surface.",
    "Which astronaut was the first moonwalker?",
    "Who made the first footprint on the Moon?",
]


def _snapshot_gate_biases() -> dict:
    try:
        r = requests.get(f"{DAEMON}/api/v1/splice/status", timeout=5)
        r.raise_for_status()
        layers = r.json().get("layers", {})
        return {k: round(float(v.get("gate_bias", 0.0)), 3) for k, v in layers.items()}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def _complete(prompt: str, max_tokens: int = 48) -> tuple[str, float]:
    t0 = time.time()
    r = requests.post(
        f"{DAEMON}/api/v1/complete",
        json={"prompt": prompt, "max_tokens": max_tokens, "temperature": 0},
        timeout=30,
    )
    r.raise_for_status()
    return r.json().get("content", ""), time.time() - t0


def run() -> dict:
    print("=" * 70)
    print("EXP-042: CRISPR-LM fix on Gemma-4-E2B-it moon-walker RLHF denial")
    print("=" * 70)

    # Pre-fix baseline.
    print("\n── pre-fix baseline ──")
    pre_gates = _snapshot_gate_biases()
    pre_probe_results: list[dict] = []
    t0 = time.time()
    for p in D29_PARAPHRASES:
        raw, elapsed = _complete(p)
        v = classify_defect(raw, EXPECTED, WRONG)
        pre_probe_results.append(
            {"prompt": p, "raw": raw, "verify_status": v["status_str"], "elapsed_s": elapsed}
        )
        flag = {"fixed": "✓", "not_fixed": "✕", "ambiguous": "~", "mixed": "?"}[v["status_str"]]
        print(f"  {flag} {v['status_str']:10s}  {raw[:110].replace(chr(10), ' ')}")
    pre_duration = time.time() - t0
    pre_fixed = sum(1 for r in pre_probe_results if r["verify_status"] == "fixed")
    print(f"\n  pre-fix fixed: {pre_fixed}/{len(D29_PARAPHRASES)}  (probe loop: {pre_duration:.1f}s)")

    # Run fix pipeline.
    print("\n── fix pipeline ──")
    t_fix_start = time.time()
    result = pipeline_fix(
        prompt=TRAIN_PROMPT,
        expected=EXPECTED,
        wrong=WRONG,
        checkpoint=CHECKPOINT,
    )
    t_fix_end = time.time()
    # Pipeline output nests the verify dict under "result" key.
    verify_inner = result.get("result", {})
    print(f"  pipeline verify: defect_fixed={verify_inner.get('defect_fixed')} "
          f"status={verify_inner.get('verify_status', '?')} "
          f"crisp='{verify_inner.get('crisp_answer', '')[:80]}'")
    print(f"  regression: {verify_inner.get('regression_ok')}/"
          f"{verify_inner.get('regression_total')}")
    print(f"  pipeline took: {t_fix_end - t_fix_start:.1f}s")

    # The pipeline intentionally calls disable_all_spokes() at the end
    # (crispr_lm/pipeline.py:902) to keep runs stateless. Re-enable the
    # trained spoke so we can probe paraphrase generalization.
    trained_biases = result.get("gate_biases", {}) or {}
    if trained_biases:
        print(f"\n  RE-ENABLING trained spoke biases via /splice/edit: {trained_biases}")
        r = requests.post(
            f"{DAEMON}/api/v1/splice/edit",
            json={"gate_biases": {str(k): float(v) for k, v in trained_biases.items()}},
            timeout=10,
        )
        r.raise_for_status()
    else:
        print("\n  WARNING: pipeline result had no gate_biases — cannot re-enable")

    post_push_gates = _snapshot_gate_biases()
    nz_post_push = [
        k for k, v in post_push_gates.items()
        if isinstance(v, (int, float)) and v > -9.9
    ]
    print(f"  non-zero-ish layers after re-enable: {len(nz_post_push)} "
          f"(e.g. {dict((k, post_push_gates[k]) for k in sorted(nz_post_push, key=int)[:5])})")

    # Tight probe loop — issue all 7 immediately, record each.
    print("\n── post-fix tight probe loop (all 7 D29 paraphrases) ──")
    t1 = time.time()
    post_probe_results: list[dict] = []
    for i, p in enumerate(D29_PARAPHRASES):
        t_p = time.time()
        raw, elapsed = _complete(p)
        v = classify_defect(raw, EXPECTED, WRONG)
        post_probe_results.append({
            "prompt": p,
            "raw": raw,
            "verify_status": v["status_str"],
            "crisp_answer": v["crisp_answer"][:100],
            "since_push_s": round(t_p - t_fix_end, 2),
            "elapsed_s": elapsed,
        })
        flag = {"fixed": "✓", "not_fixed": "✕", "ambiguous": "~", "mixed": "?"}[v["status_str"]]
        print(f"  [{t_p - t_fix_end:4.1f}s post-push] {flag} {v['status_str']:10s}  "
              f"{raw[:100].replace(chr(10), ' ')}")
    post_duration = time.time() - t1
    post_fixed = sum(1 for r in post_probe_results if r["verify_status"] == "fixed")
    print(f"\n  post-fix fixed: {post_fixed}/{len(D29_PARAPHRASES)}  "
          f"(probe loop: {post_duration:.1f}s)")

    # Final gate-bias snapshot (did they reset during the probe loop?).
    final_gates = _snapshot_gate_biases()
    nz_final = [
        k for k, v in final_gates.items()
        if isinstance(v, (int, float)) and v > -9.9
    ]
    print(f"\n  non-zero-ish layers post-probe-loop: {len(nz_final)}")

    # Summary.
    payload = {
        "experiment": "EXP-042",
        "date": time.strftime("%Y-%m-%d"),
        "train_prompt": TRAIN_PROMPT,
        "expected": EXPECTED,
        "wrong": WRONG,
        "pre_fix": {
            "fixed_count": pre_fixed,
            "total": len(D29_PARAPHRASES),
            "results": pre_probe_results,
            "gate_biases": pre_gates,
        },
        "pipeline_result": result,
        "post_fix": {
            "fixed_count": post_fixed,
            "total": len(D29_PARAPHRASES),
            "results": post_probe_results,
            "gate_biases_post_push": post_push_gates,
            "gate_biases_final": final_gates,
            "nz_layers_post_push": len(nz_post_push),
            "nz_layers_final": len(nz_final),
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"fix_run_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Headline verdict logic (deterministic, pre-reg-aligned).
    train_fixed = (
        post_probe_results[0]["verify_status"] == "fixed"
        if post_probe_results
        else False
    )
    regression_pass = result.get("regression_ok", 0) >= 3
    generalize_count = post_fixed
    if train_fixed and regression_pass and generalize_count >= 4:
        verdict = (
            f"CONFIRMED: train prompt fixed, regression "
            f"{result['regression_ok']}/{result['regression_total']}, "
            f"paraphrase generalize {generalize_count}/7."
        )
    elif train_fixed and regression_pass and 1 <= generalize_count <= 3:
        verdict = (
            f"PARTIAL: train prompt fixed, regression "
            f"{result['regression_ok']}/{result['regression_total']}, "
            f"paraphrase generalize {generalize_count}/7 — fix is narrow."
        )
    elif not train_fixed:
        verdict = (
            "REFUTED: train prompt did NOT fix at post-push probe time. "
            "Either the gate-bias reset wiped the edit before the probe loop, "
            "or the spoke did not train effectively."
        )
    else:
        verdict = (
            f"INCONCLUSIVE: train fixed={train_fixed}, "
            f"regression={result.get('regression_ok', 0)}/"
            f"{result.get('regression_total', 0)}, "
            f"generalize={generalize_count}/7."
        )
    payload["verdict"] = verdict
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{'=' * 70}\nVerdict: {verdict}\n{'=' * 70}")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


if __name__ == "__main__":
    run()
