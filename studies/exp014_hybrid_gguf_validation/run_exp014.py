"""EXP-014: Hybrid GGUF (F16 Spoke Slots) Validates Quant-Loss Causality.

Swaps the daemon from the production RQ4 GGUF (4-bit spoke slots, known to
destroy low-magnitude corrective deltas via F32 -> RQ4 auto-quantize on
push) to the EXP-009 hybrid GGUF (RQ4 base + F16 spoke slots) and re-runs
pipeline.fix on the 4 defects that EXP-011/012/013 consistently failed.
If the hypothesis holds, F32 -> F16 push is near-lossless and at least
2/4 defects recover.

Pre-registered in experiments/registry.md. Swaps back to production at end.

Usage:
    python -m studies.exp014_hybrid_gguf_validation.run_exp014
    python -m studies.exp014_hybrid_gguf_validation.run_exp014 --resume
    python -m studies.exp014_hybrid_gguf_validation.run_exp014 --only france_time_zones
    python -m studies.exp014_hybrid_gguf_validation.run_exp014 --no-restore  # skip swap-back
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import requests

from crispr_lm.diagnosis import classifier as _classifier
from crispr_lm.pipeline import Daemon, fix

STUDY_DIR = Path(__file__).parent
DEFECTS_PATH = STUDY_DIR / "defects.json"
RESULTS_DIR = STUDY_DIR / "results"
RESULTS_JSON = RESULTS_DIR / "exp014_sweep.json"
RESULTS_MD = RESULTS_DIR / "exp014_summary.md"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."


def extract_final(text: str) -> str:
    if "<channel|>" in text:
        return text.rsplit("<channel|>", 1)[-1].strip()
    return text.strip()


def probe_baseline(daemon: Daemon, prompt: str) -> str:
    raw = daemon.complete(prompt, system=SYSTEM_THINK)
    return extract_final(raw)[:240]


def ensure_daemon_up(daemon: Daemon, timeout_s: int = 60) -> None:
    if daemon.is_ready():
        return
    subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=True)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if daemon.is_ready():
            return
        time.sleep(1)
    raise RuntimeError(f"Daemon did not become ready within {timeout_s}s")


def swap_and_verify(gguf_filename: str, timeout_s: int = 30) -> None:
    """Swap the daemon's active chat model and confirm it loaded."""
    print(f"  Swapping to {gguf_filename} ...")
    r = requests.post(
        f"{DAEMON_URL}/api/v1/models/active",
        json={"chat_model": gguf_filename},
        timeout=timeout_s,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Swap failed: HTTP {r.status_code} {r.text[:200]}")
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        h = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=5).json()
        if h.get("llm_available") and h.get("llm_model") == gguf_filename:
            print(f"  Daemon now serving {gguf_filename} (llm_available=true).")
            return
        time.sleep(1)
    raise RuntimeError(f"Daemon did not settle on {gguf_filename} within {timeout_s}s")


def load_existing(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"per_defect": [], "config": None, "started": None, "completed": None}


def save_results(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f, indent=2, default=str)


def render_summary(state: dict) -> str:
    rows = state["per_defect"]
    if not rows:
        return "# EXP-014 Hybrid GGUF Validation\n\n(no results yet)\n"

    n = len(rows)
    n_fixed = sum(1 for r in rows if r["fixed"])
    reg_mean = sum(r["regression_ok"] / max(r["regression_total"], 1) for r in rows) / n

    out = []
    out.append("# EXP-014: Hybrid GGUF (F16 Spoke Slots) Validation")
    out.append("")
    out.append(f"- Deployment model: `{state['config']['hybrid_model']}`")
    out.append(f"- Defects tested: **{n}** (the 4 quant-dead subset from EXP-011/012/013)")
    out.append(f"- **Fix rate: {n_fixed}/{n} ({100 * n_fixed / n:.0f}%)**")
    out.append(f"- Mean regression: **{100 * reg_mean:.0f}%**")
    out.append(f"- Started: {state.get('started')}")
    out.append(f"- Completed: {state.get('completed')}")
    out.append("")
    out.append("## Per-defect results")
    out.append("")
    out.append("| Defect | Fixed | Regression | Elapsed | RQ4 baseline -> F16 post-edit |")
    out.append("|---|---|---|---|---|")
    for r in rows:
        fixed = "**YES**" if r["fixed"] else "no"
        reg = f"{r['regression_ok']}/{r['regression_total']}"
        baseline = (r.get("baseline_answer") or "")[:40].replace("|", "/").replace("\n", " ")
        post = (r.get("post_edit_answer") or "")[:60].replace("|", "/").replace("\n", " ")
        out.append(
            f"| {r['id']} | {fixed} | {reg} | {r['elapsed_seconds']:.0f}s | "
            f"`{baseline}` -> `{post}` |"
        )
    out.append("")
    return "\n".join(out)


def run_one(defect: dict, daemon: Daemon) -> dict:
    ensure_daemon_up(daemon)
    baseline = probe_baseline(daemon, defect["prompt"])
    print(f"  Baseline (hybrid GGUF): {baseline[:100]}")

    t0 = time.time()
    try:
        pipeline_out = fix(
            prompt=defect["prompt"],
            expected=defect["expected"],
            wrong=defect["wrong"],
            daemon_url=DAEMON_URL,
            seed=42,
        )
        err = None
    except Exception as e:  # pragma: no cover
        pipeline_out = None
        err = f"{type(e).__name__}: {e}"
        print(f"  PIPELINE FAILED: {err}")
    elapsed = time.time() - t0

    if pipeline_out is None:
        return {
            "id": defect["id"],
            "category": defect["category"],
            "baseline_answer": baseline,
            "fixed": False,
            "regression_ok": 0,
            "regression_total": 0,
            "regression_details": [],
            "elapsed_seconds": elapsed,
            "target_layers": None,
            "post_edit_answer": None,
            "rq4_post_edit_answer": defect.get("rq4_post_edit_answer"),
            "error": err,
        }

    result = pipeline_out["result"]
    return {
        "id": defect["id"],
        "category": defect["category"],
        "baseline_answer": baseline,
        "fixed": bool(result["defect_fixed"]),
        "regression_ok": int(result["regression_ok"]),
        "regression_total": int(result["regression_total"]),
        "regression_details": result["regression_details"],
        "elapsed_seconds": float(pipeline_out["elapsed_seconds"]),
        "target_layers": list(pipeline_out.get("target_layers") or []),
        "post_edit_answer": result.get("answer"),
        "rq4_post_edit_answer": defect.get("rq4_post_edit_answer"),
        "error": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", default=None, help="Single defect id")
    ap.add_argument(
        "--no-restore",
        action="store_true",
        help="Skip final swap back to production RQ4 GGUF",
    )
    args = ap.parse_args()

    with open(DEFECTS_PATH) as f:
        spec = json.load(f)
    defects = spec["defects"]
    hybrid_model = spec["deployment_model"]
    control_model = spec["control_model"]
    if args.only:
        defects = [d for d in defects if d["id"] == args.only]
        if not defects:
            raise SystemExit(f"No defect matched --only={args.only}")

    daemon = Daemon(DAEMON_URL)
    ensure_daemon_up(daemon)

    # Swap to hybrid GGUF before anything else.
    swap_and_verify(hybrid_model)

    state = (
        load_existing(RESULTS_JSON)
        if args.resume
        else {
            "per_defect": [],
            "config": {
                "daemon_url": DAEMON_URL,
                "hybrid_model": hybrid_model,
                "control_model": control_model,
                "registered_experiment": "EXP-014",
            },
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "completed": None,
        }
    )
    done_ids = {r["id"] for r in state["per_defect"]} if args.resume else set()

    for i, defect in enumerate(defects, 1):
        if defect["id"] in done_ids:
            print(f"\n[{i}/{len(defects)}] SKIP {defect['id']} (resume)")
            continue
        print(f"\n{'=' * 72}")
        print(f"[{i}/{len(defects)}] DEFECT: {defect['id']} ({defect['category']})")
        print("=" * 72)
        _classifier._LAYER_CACHE.clear()
        record = run_one(defect, daemon)
        state["per_defect"].append(record)
        save_results(RESULTS_JSON, state)
        RESULTS_MD.write_text(render_summary(state))
        print(
            f"  Record: fixed={record['fixed']} "
            f"regression={record['regression_ok']}/{record['regression_total']} "
            f"elapsed={record['elapsed_seconds']:.0f}s"
        )

    state["completed"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_results(RESULTS_JSON, state)
    RESULTS_MD.write_text(render_summary(state))

    # Always restore production RQ4 unless explicitly suppressed -- mnemonic's
    # encoding path runs against the production model and we don't want to leave
    # the daemon on an experimental GGUF.
    if not args.no_restore:
        print("\nRestoring production RQ4 GGUF ...")
        ensure_daemon_up(daemon)
        swap_and_verify(control_model)

    print("\n" + "=" * 72)
    print("SWEEP COMPLETE")
    print("=" * 72)
    n = len(state["per_defect"])
    n_fixed = sum(1 for r in state["per_defect"] if r["fixed"])
    print(f"  Fix rate: {n_fixed}/{n} ({100 * n_fixed / max(n, 1):.0f}%)")


if __name__ == "__main__":
    main()
