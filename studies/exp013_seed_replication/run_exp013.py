"""EXP-013: Seed Replication of EXP-011 Sweep.

Runs the EXP-011 defect set under 3 different training seeds to quantify
variance around the 6/10 point estimate and test classification stability.

Pre-registered in experiments/registry.md. Re-uses the EXP-011 defect file
(studies/exp011_defect_sweep/defects.json) unchanged.

Usage:
    python -m studies.exp013_seed_replication.run_exp013
    python -m studies.exp013_seed_replication.run_exp013 --resume
    python -m studies.exp013_seed_replication.run_exp013 --only squid_hearts
    python -m studies.exp013_seed_replication.run_exp013 --seeds 0 123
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
DEFECTS_PATH = STUDY_DIR.parent / "exp011_defect_sweep" / "defects.json"
RESULTS_DIR = STUDY_DIR / "results"
RESULTS_JSON = RESULTS_DIR / "exp013_sweep.json"
RESULTS_MD = RESULTS_DIR / "exp013_summary.md"

DAEMON_URL = "http://localhost:9999"
SEEDS_DEFAULT = [0, 42, 123]

# EXP-011 reference classifications (seed=42), for classification-stability metric.
EXP011_FIXED = {
    "vatican_smallest_country",
    "smallest_planet",
    "scotland_national_animal",
    "most_moons_planet",
    "polar_bear_skin",
    "smallest_bone",
}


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


def load_existing(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"per_run": [], "config": None, "started": None, "completed": None}


def save_results(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f, indent=2, default=str)


def render_summary(state: dict) -> str:
    rows = state["per_run"]
    if not rows:
        return "# EXP-013 Seed Replication\n\n(no results yet)\n"

    seeds_seen = sorted({r["seed"] for r in rows})
    defects_seen = sorted({r["id"] for r in rows})

    n = len(rows)
    n_fixed = sum(1 for r in rows if r["fixed"])
    reg_mean = sum(r["regression_ok"] / max(r["regression_total"], 1) for r in rows) / n

    out = []
    out.append("# EXP-013: Seed Replication of EXP-011")
    out.append("")
    out.append(f"- Total runs: **{n}** ({len(defects_seen)} defects x {len(seeds_seen)} seeds)")
    out.append(f"- Overall fix rate: **{n_fixed}/{n}** ({100 * n_fixed / n:.0f}%)")
    out.append(f"- Overall mean regression: **{100 * reg_mean:.0f}%**")
    out.append(f"- Started: {state.get('started')}")
    out.append(f"- Completed: {state.get('completed')}")
    out.append("")

    out.append("## Per-seed aggregates")
    out.append("")
    out.append("| Seed | Fix rate | Mean regression |")
    out.append("|---|---|---|")
    for seed in seeds_seen:
        runs = [r for r in rows if r["seed"] == seed]
        sf = sum(1 for r in runs if r["fixed"])
        sr = sum(r["regression_ok"] / max(r["regression_total"], 1) for r in runs) / len(runs)
        out.append(f"| {seed} | {sf}/{len(runs)} ({100 * sf / len(runs):.0f}%) | {100 * sr:.0f}% |")
    out.append("")

    # Classification stability
    out.append("## Per-defect fix counts across seeds")
    out.append("")
    out.append("| Defect | Seeds fixed / total | EXP-011 class | Stable match |")
    out.append("|---|---|---|---|")
    stable_matches = 0
    for did in defects_seen:
        runs = [r for r in rows if r["id"] == did]
        nf = sum(1 for r in runs if r["fixed"])
        exp011_was_fixed = did in EXP011_FIXED
        # Classification stable if >=2/3 seeds agree with EXP-011 classification
        if exp011_was_fixed:
            stable = nf >= (2 * len(runs) + 2) // 3  # ceil(2*N/3)
        else:
            stable = (len(runs) - nf) >= (2 * len(runs) + 2) // 3
        if stable and len(runs) == len(seeds_seen):
            stable_matches += 1
        cls = "fixed" if exp011_was_fixed else "unfixed"
        out.append(f"| {did} | {nf}/{len(runs)} | {cls} | {'YES' if stable else 'no'} |")
    out.append("")
    out.append(
        f"**Classification stability:** {stable_matches}/{len(defects_seen)} "
        "defects match EXP-011 at >= 2/3 seeds."
    )
    out.append("")

    # Detailed per-run
    out.append("## Per-run detail")
    out.append("")
    out.append("| Defect | Seed | Fixed | Regression | Layers | Post-edit |")
    out.append("|---|---|---|---|---|---|")
    for did in defects_seen:
        for seed in seeds_seen:
            rs = [r for r in rows if r["id"] == did and r["seed"] == seed]
            if not rs:
                continue
            r = rs[0]
            fixed = "YES" if r["fixed"] else "no"
            reg = f"{r['regression_ok']}/{r['regression_total']}"
            layers = ",".join(str(x) for x in r.get("target_layers") or [])
            post = (r.get("post_edit_answer") or "")[:50].replace("|", "/").replace("\n", " ")
            out.append(f"| {did} | {seed} | {fixed} | {reg} | {layers} | `{post}` |")
    out.append("")
    return "\n".join(out)


def run_one(defect: dict, seed: int) -> dict:
    t0 = time.time()
    try:
        pipeline_out = fix(
            prompt=defect["prompt"],
            expected=defect["expected"],
            wrong=defect["wrong"],
            daemon_url=DAEMON_URL,
            seed=seed,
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
            "seed": seed,
            "fixed": False,
            "regression_ok": 0,
            "regression_total": 0,
            "regression_details": [],
            "elapsed_seconds": elapsed,
            "target_layers": None,
            "post_edit_answer": None,
            "error": err,
        }

    result = pipeline_out["result"]
    return {
        "id": defect["id"],
        "category": defect["category"],
        "seed": seed,
        "fixed": bool(result["defect_fixed"]),
        "regression_ok": int(result["regression_ok"]),
        "regression_total": int(result["regression_total"]),
        "regression_details": result["regression_details"],
        "elapsed_seconds": float(pipeline_out["elapsed_seconds"]),
        "target_layers": list(pipeline_out.get("target_layers") or []),
        "post_edit_answer": result.get("answer"),
        "error": None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", default=None, help="Single defect id")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    args = ap.parse_args()

    with open(DEFECTS_PATH) as f:
        defects = json.load(f)["defects"]
    if args.only:
        defects = [d for d in defects if d["id"] == args.only]
        if not defects:
            raise SystemExit(f"No defect matched --only={args.only}")

    # Pre-reg strengthened over EXP-011/012: clear the in-memory _LAYER_CACHE
    # once at start AND before every run. Within-sweep cache contamination is
    # real -- each successful fix calls register_layer_result(), and
    # lookup_cached_layers() substring-matches on prompt[:50], so later seeds
    # on the same defect would short-circuit the lens and silently bias the
    # per-seed comparison. The clear-per-run ensures every (defect, seed) pair
    # goes through the full lens + train path.
    _classifier._LAYER_CACHE.clear()

    daemon = Daemon(DAEMON_URL)
    ensure_daemon_up(daemon)

    state = (
        load_existing(RESULTS_JSON)
        if args.resume
        else {
            "per_run": [],
            "config": {
                "daemon_url": DAEMON_URL,
                "defect_file": str(DEFECTS_PATH),
                "registered_experiment": "EXP-013",
                "seeds": args.seeds,
            },
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "completed": None,
        }
    )
    done_keys = {(r["id"], r["seed"]) for r in state["per_run"]} if args.resume else set()

    total = len(defects) * len(args.seeds)
    i = 0
    for defect in defects:
        for seed in args.seeds:
            i += 1
            key = (defect["id"], seed)
            if key in done_keys:
                print(f"\n[{i}/{total}] SKIP {defect['id']} seed={seed} (resume)")
                continue
            print(f"\n{'=' * 72}")
            print(f"[{i}/{total}] DEFECT: {defect['id']} | seed={seed}")
            print("=" * 72)
            ensure_daemon_up(daemon)
            _classifier._LAYER_CACHE.clear()
            record = run_one(defect, seed)
            state["per_run"].append(record)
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
    n = len(state["per_run"])
    n_fixed = sum(1 for r in state["per_run"] if r["fixed"])
    print(f"  Fix rate: {n_fixed}/{n} ({100 * n_fixed / max(n, 1):.0f}%)")


if __name__ == "__main__":
    main()
