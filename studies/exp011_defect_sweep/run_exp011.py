"""EXP-011: Logit-Lens Pipeline Sweep across 10 factual defects.

Pre-registered in experiments/registry.md. Do not edit defects.json after the
sweep starts running -- the pre-registration is binding.

Usage:
    python -m studies.exp011_defect_sweep.run_exp011

    # Resume after crash / partial run (skip already-completed defect ids):
    python -m studies.exp011_defect_sweep.run_exp011 --resume

    # Run a single defect only (useful for debugging):
    python -m studies.exp011_defect_sweep.run_exp011 --only france_time_zones
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from crispr_lm.diagnosis import classifier as _classifier
from crispr_lm.pipeline import Daemon, fix

STUDY_DIR = Path(__file__).parent
DEFECTS_PATH = STUDY_DIR / "defects.json"
RESULTS_DIR = STUDY_DIR / "results"
RESULTS_JSON = RESULTS_DIR / "exp011_sweep.json"
RESULTS_MD = RESULTS_DIR / "exp011_summary.md"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."


def extract_final(text: str) -> str:
    """Strip thinking channel from the daemon completion.

    Daemon thinking-mode format is ``<|channel>thought\\n...<channel|>final``.
    If only the opening ``<|channel>`` is present, the thinking trace was
    truncated before the final answer was emitted — return empty string so
    trivial-substring matches do not classify thinking content as a fix.
    """
    if "<channel|>" in text:
        return text.rsplit("<channel|>", 1)[-1].strip()
    if "<|channel>" in text:
        return ""
    return text.strip()


def probe_baseline(daemon: Daemon, prompt: str) -> str:
    """Probe the production daemon for the pre-edit baseline answer."""
    raw = daemon.complete(prompt, system=SYSTEM_THINK)
    return extract_final(raw)[:240]


def ensure_daemon_up(daemon: Daemon, timeout_s: int = 60) -> None:
    """Start mnemonic if it's not already running and wait for readiness."""
    if daemon.is_ready():
        return
    subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=True)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if daemon.is_ready():
            return
        time.sleep(1)
    raise RuntimeError(f"Daemon did not become ready within {timeout_s}s")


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
    """Render a markdown summary from the sweep state."""
    rows = state["per_defect"]
    if not rows:
        return "# EXP-011 Sweep\n\n(no results yet)\n"

    n = len(rows)
    n_fixed = sum(1 for r in rows if r["fixed"])
    reg_totals = [(r["regression_ok"], r["regression_total"]) for r in rows]
    reg_mean = sum(o / t for o, t in reg_totals) / max(n, 1) if reg_totals else 0.0
    elapsed = sorted(r["elapsed_seconds"] for r in rows)
    median_elapsed = elapsed[n // 2] if elapsed else 0.0

    out = []
    out.append("# EXP-011: Logit-Lens Pipeline Sweep -- Summary")
    out.append("")
    out.append(f"- Defects completed: **{n}**")
    out.append(f"- Fix rate: **{n_fixed}/{n}** ({100 * n_fixed / max(n, 1):.0f}%)")
    out.append(f"- Mean regression pass rate: **{100 * reg_mean:.0f}%**")
    out.append(f"- Median elapsed per defect: **{median_elapsed:.0f}s**")
    out.append(f"- Started: {state.get('started')}")
    out.append(f"- Completed: {state.get('completed')}")
    out.append("")
    out.append("## Per-defect results")
    out.append("")
    out.append("| ID | Category | Fixed | Regression | Elapsed | Layers | Baseline -> Post-edit |")
    out.append("|---|---|---|---|---|---|---|")
    for r in rows:
        fixed = "YES" if r["fixed"] else "no"
        reg = f"{r['regression_ok']}/{r['regression_total']}"
        layers = ",".join(str(x) for x in r.get("target_layers") or [])
        baseline = (r.get("baseline_answer") or "")[:60].replace("|", "/").replace("\n", " ")
        post = (r.get("post_edit_answer") or "")[:60].replace("|", "/").replace("\n", " ")
        out.append(
            f"| {r['id']} | {r['category']} | {fixed} | {reg} | "
            f"{r['elapsed_seconds']:.0f}s | {layers} | `{baseline}` -> `{post}` |"
        )
    out.append("")
    return "\n".join(out)


def run_one(defect: dict, daemon: Daemon) -> dict:
    """Run the pipeline on a single defect, returning a normalized record."""
    ensure_daemon_up(daemon)
    baseline = probe_baseline(daemon, defect["prompt"])
    print(f"  Baseline answer: {baseline[:120]}")

    t0 = time.time()
    try:
        pipeline_out = fix(
            prompt=defect["prompt"],
            expected=defect["expected"],
            wrong=defect["wrong"],
            daemon_url=DAEMON_URL,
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
            "prompt": defect["prompt"],
            "expected": defect["expected"],
            "wrong": defect["wrong"],
            "baseline_answer": baseline,
            "fixed": False,
            "regression_ok": 0,
            "regression_total": 0,
            "elapsed_seconds": elapsed,
            "target_layers": None,
            "lens_peak_layer": None,
            "lens_commitment_layers": None,
            "post_edit_answer": None,
            "error": err,
        }

    result = pipeline_out["result"]
    lens = pipeline_out.get("logit_lens") or {}
    return {
        "id": defect["id"],
        "category": defect["category"],
        "prompt": defect["prompt"],
        "expected": defect["expected"],
        "wrong": defect["wrong"],
        "baseline_answer": baseline,
        "fixed": bool(result["defect_fixed"]),
        "regression_ok": int(result["regression_ok"]),
        "regression_total": int(result["regression_total"]),
        "regression_details": result["regression_details"],
        "elapsed_seconds": float(pipeline_out["elapsed_seconds"]),
        "target_layers": list(pipeline_out.get("target_layers") or []),
        "lens_peak_layer": lens.get("peak_layer"),
        "lens_commitment_layers": lens.get("commitment_layers"),
        "post_edit_answer": result.get("answer"),
        "error": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", help="Skip defects already present in results")
    ap.add_argument("--only", default=None, help="Run a single defect by id")
    args = ap.parse_args()

    with open(DEFECTS_PATH) as f:
        defects = json.load(f)["defects"]
    if args.only:
        defects = [d for d in defects if d["id"] == args.only]
        if not defects:
            raise SystemExit(f"No defect matched --only={args.only}")

    # Pre-registered protocol: every defect must go through the logit-lens
    # locator (EXP-010 path). Clear the seeded/in-memory layer cache so prior
    # EXP-008 entries ("time zone", "moon", ...) and intra-sweep cache writes
    # don't short-circuit the lens. Each defect's result reflects the lens
    # pipeline only.
    _classifier._LAYER_CACHE.clear()

    daemon = Daemon(DAEMON_URL)
    ensure_daemon_up(daemon)

    state = (
        load_existing(RESULTS_JSON)
        if args.resume
        else {
            "per_defect": [],
            "config": {
                "daemon_url": DAEMON_URL,
                "defect_file": str(DEFECTS_PATH),
                "registered_experiment": "EXP-011",
            },
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "completed": None,
        }
    )
    done_ids = {r["id"] for r in state["per_defect"]} if args.resume else set()

    for i, defect in enumerate(defects, 1):
        if defect["id"] in done_ids:
            print(f"\n[{i}/{len(defects)}] SKIP {defect['id']} (already in results)")
            continue
        print(f"\n{'=' * 72}")
        print(f"[{i}/{len(defects)}] DEFECT: {defect['id']} ({defect['category']})")
        print(f"  Prompt:   {defect['prompt']}")
        print(f"  Expected: {defect['expected']}")
        print(f"  Wrong:    {defect['wrong']}")
        print("=" * 72)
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

    print("\n" + "=" * 72)
    print("SWEEP COMPLETE")
    print("=" * 72)
    n = len(state["per_defect"])
    n_fixed = sum(1 for r in state["per_defect"] if r["fixed"])
    print(f"  Fix rate:   {n_fixed}/{n} ({100 * n_fixed / max(n, 1):.0f}%)")
    print(f"  Results:    {RESULTS_JSON}")
    print(f"  Summary:    {RESULTS_MD}")


if __name__ == "__main__":
    main()
