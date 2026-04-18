"""EXP-012: Gate-Bias Amplification on EXP-011 Unfixed Subset.

Sweeps deploy-time gate_bias in {1.0, 2.0, 3.0} on the 4 defects that
failed EXP-011 to test whether gain amplification recovers corrections
that F32 -> RQ4 auto-quantization attenuated.

Pre-registered in experiments/registry.md. Training seed is fixed (42) so
cross-gate comparisons are attributable to deploy gate alone.

Usage:
    python -m studies.exp012_gate_bias_sweep.run_exp012
    python -m studies.exp012_gate_bias_sweep.run_exp012 --resume
    python -m studies.exp012_gate_bias_sweep.run_exp012 --only france_time_zones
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
RESULTS_JSON = RESULTS_DIR / "exp012_sweep.json"
RESULTS_MD = RESULTS_DIR / "exp012_summary.md"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."


def extract_final(text: str) -> str:
    if "<channel|>" in text:
        return text.rsplit("<channel|>", 1)[-1].strip()
    if "<|channel>" in text:
        return ""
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
        return "# EXP-012 Gate-Bias Sweep\n\n(no results yet)\n"

    # Group by defect
    by_defect: dict[str, dict[float, dict]] = {}
    for r in rows:
        by_defect.setdefault(r["id"], {})[r["gate_bias"]] = r

    n = len(rows)
    n_fixed = sum(1 for r in rows if r["fixed"])
    reg_mean = sum(r["regression_ok"] / max(r["regression_total"], 1) for r in rows) / n

    # Per-gate aggregates
    by_gate: dict[float, list[dict]] = {}
    for r in rows:
        by_gate.setdefault(r["gate_bias"], []).append(r)

    out = []
    out.append("# EXP-012: Gate-Bias Sweep on EXP-011 Unfixed Subset")
    out.append("")
    out.append(f"- Total runs: **{n}** ({len(by_defect)} defects x {len(by_gate)} gates)")
    out.append(f"- Overall fix rate: **{n_fixed}/{n}** ({100 * n_fixed / n:.0f}%)")
    out.append(f"- Overall mean regression: **{100 * reg_mean:.0f}%**")
    out.append(f"- Started: {state.get('started')}")
    out.append(f"- Completed: {state.get('completed')}")
    out.append("")
    out.append("## Per-gate aggregates")
    out.append("")
    out.append("| Gate | Fix rate | Mean regression | Canberra passes |")
    out.append("|---|---|---|---|")
    for gate in sorted(by_gate.keys()):
        runs = by_gate[gate]
        gf = sum(1 for r in runs if r["fixed"])
        gr = sum(r["regression_ok"] / max(r["regression_total"], 1) for r in runs) / len(runs)
        canberra = sum(
            1
            for r in runs
            for reg in r.get("regression_details") or []
            if reg["expected"] == "Canberra" and reg["ok"]
        )
        out.append(
            f"| {gate:.1f} | {gf}/{len(runs)} ({100 * gf / len(runs):.0f}%) | "
            f"{100 * gr:.0f}% | {canberra}/{len(runs)} |"
        )
    out.append("")
    out.append("## Per-defect, per-gate results")
    out.append("")
    out.append("| Defect | Gate | Fixed | Regression | Elapsed | Post-edit answer |")
    out.append("|---|---|---|---|---|---|")
    for did in sorted(by_defect.keys()):
        for gate in sorted(by_defect[did].keys()):
            r = by_defect[did][gate]
            fixed = "YES" if r["fixed"] else "no"
            reg = f"{r['regression_ok']}/{r['regression_total']}"
            post = (r.get("post_edit_answer") or "")[:70].replace("|", "/").replace("\n", " ")
            out.append(
                f"| {did} | {gate:.1f} | {fixed} | {reg} | {r['elapsed_seconds']:.0f}s | `{post}` |"
            )
    out.append("")
    return "\n".join(out)


def run_one(defect: dict, gate_bias: float, daemon: Daemon) -> dict:
    ensure_daemon_up(daemon)
    baseline = probe_baseline(daemon, defect["prompt"])
    print(f"  Baseline: {baseline[:100]}")

    t0 = time.time()
    try:
        pipeline_out = fix(
            prompt=defect["prompt"],
            expected=defect["expected"],
            wrong=defect["wrong"],
            daemon_url=DAEMON_URL,
            gate_bias=gate_bias,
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
            "gate_bias": gate_bias,
            "baseline_answer": baseline,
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
        "gate_bias": gate_bias,
        "baseline_answer": baseline,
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
    args = ap.parse_args()

    with open(DEFECTS_PATH) as f:
        spec = json.load(f)
    defects = spec["defects"]
    gates = spec["gate_biases"]
    if args.only:
        defects = [d for d in defects if d["id"] == args.only]
        if not defects:
            raise SystemExit(f"No defect matched --only={args.only}")

    # Same pre-registration protocol as EXP-011: clear layer cache so every
    # run goes through the logit lens. Each (defect, gate) pair retrains.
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
                "registered_experiment": "EXP-012",
                "gate_biases": gates,
            },
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "completed": None,
        }
    )
    done_keys = {(r["id"], r["gate_bias"]) for r in state["per_run"]} if args.resume else set()

    total = len(defects) * len(gates)
    i = 0
    for defect in defects:
        for gate in gates:
            i += 1
            key = (defect["id"], gate)
            if key in done_keys:
                print(f"\n[{i}/{total}] SKIP {defect['id']} gate={gate} (resume)")
                continue
            print(f"\n{'=' * 72}")
            print(f"[{i}/{total}] DEFECT: {defect['id']} | gate_bias={gate:.1f}")
            print("=" * 72)
            record = run_one(defect, gate, daemon)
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
