"""EXP-031: Warm-Daemon Hotswap — Can We Swap Spokes Without a Restart?

EXP-029b restarted the daemon before every prompt to guarantee clean
isolation. The ~3s restart is the per-prompt latency cost. This
experiment tests whether sequential spoke hotswap via the existing
splice API (disable_all_spokes + push_tensors_f32 + set_gate_biases)
reproduces EXP-029b's 7/7 fix rate and 4/4 regression rate with no
restart between prompts.

Two arms, same prompt order, same fuzzy router as EXP-029b:
  - cold: restart daemon before each prompt (matches EXP-029b exactly).
  - warm: one restart at t=0, then sequential hotswap. No further restarts.

Pre-registered in experiments/registry.md EXP-031.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp031_warm_hotswap.run_exp031
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import requests
import torch

from crispr_lm.pipeline import Daemon, step_push_spokes_f32
from crispr_lm.splice.editor import SpliceEditor
from studies.exp029b_routing.run_exp029b import (
    DAEMON_URL,
    GATE_BIAS,
    REGRESSION_PROMPTS,
    SELECTED_DEFECT_INDICES,
    classify_answer,
    daemon_restart,
    fuzzy_router,
    probe,
)

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
EXP025_RESULTS = HERE.parent / "exp025_thinking_scaffold" / "results"
DEFECTS_PATH = HERE.parent / "exp011_defect_sweep" / "defects.json"


def build_test_set(defects_all: list[dict]) -> tuple[list[dict], dict[int, str]]:
    canonical = {i: defects_all[i - 1]["prompt"] for i in SELECTED_DEFECT_INDICES}
    test_set: list[dict] = []
    for i in SELECTED_DEFECT_INDICES:
        d = defects_all[i - 1]
        test_set.append({
            "prompt": d["prompt"],
            "expected": d["expected"],
            "wrong": d.get("wrong", ""),
            "defect_idx": i,
        })
    for prompt, expected in REGRESSION_PROMPTS:
        test_set.append({
            "prompt": prompt,
            "expected": expected,
            "wrong": "",
            "defect_idx": None,
        })
    return test_set, canonical


def cold_push(defect_idx: int | None) -> tuple[dict, dict]:
    """Restart daemon, then push (or stay ramp-only). Returns (edit_record, timing)."""
    t0 = time.time()
    daemon_restart()
    restart_s = time.time() - t0

    if defect_idx is None:
        return (
            {"ckpt": None, "target_layers": [], "push_stats": None},
            {"restart_s": restart_s, "push_s": 0.0, "total_s": restart_s},
        )

    daemon = Daemon(DAEMON_URL)
    ckpt_path = EXP025_RESULTS / f"ckpt_defect_{defect_idx:02d}.pt"
    data = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    target_layers = sorted({int(k.split(".")[0]) for k in data["spoke_state_dict"]})
    gate_biases_map = {str(L): float(GATE_BIAS) for L in target_layers}

    t1 = time.time()
    push_stats = step_push_spokes_f32(
        ckpt_path, daemon, gate_biases_map, clear_existing=False
    )
    push_s = time.time() - t1
    return (
        {
            "ckpt": ckpt_path.name,
            "target_layers": target_layers,
            "push_stats": push_stats,
        },
        {"restart_s": restart_s, "push_s": push_s, "total_s": restart_s + push_s},
    )


def warm_push(defect_idx: int | None) -> tuple[dict, dict]:
    """Hotswap: disable all spokes, push new tensors, set new gate biases. No restart."""
    daemon = Daemon(DAEMON_URL)

    t0 = time.time()
    daemon.disable_all_spokes()
    disable_s = time.time() - t0

    if defect_idx is None:
        return (
            {"ckpt": None, "target_layers": [], "push_stats": None},
            {"disable_s": disable_s, "push_s": 0.0, "total_s": disable_s},
        )

    ckpt_path = EXP025_RESULTS / f"ckpt_defect_{defect_idx:02d}.pt"
    data = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    state = data["spoke_state_dict"]
    target_layers = sorted({int(k.split(".")[0]) for k in state})
    gate_biases_map = {str(L): float(GATE_BIAS) for L in target_layers}

    editor = SpliceEditor(daemon.url)
    t1 = time.time()
    n_tensors = 0
    for L in target_layers:
        results = editor.push_spoke_weights_f32(
            L,
            w_up=state[f"{L}.w_up_fused.weight"].float().numpy(),
            w_down=state[f"{L}.w_down_fused.weight"].float().numpy(),
            norm=state[f"{L}.norm.weight"].float().numpy(),
        )
        n_tensors += len(results)
    daemon.set_gate_biases(gate_biases_map)
    push_s = time.time() - t1

    return (
        {
            "ckpt": ckpt_path.name,
            "target_layers": target_layers,
            "push_stats": {
                "n_tensors": n_tensors,
                "push_seconds": push_s,
                "trained_layers": target_layers,
            },
        },
        {"disable_s": disable_s, "push_s": push_s, "total_s": disable_s + push_s},
    )


def run_arm(
    arm: str,
    test_set: list[dict],
    canonical: dict[int, str],
) -> dict:
    print(f"\n{'=' * 74}\n[arm {arm}] starting")
    if arm == "warm":
        print("  [warm] one restart at t=0 for baseline, then hotswap only.")
        daemon_restart()

    records = []
    for i, item in enumerate(test_set, 1):
        prompt = item["prompt"]
        truth = item.get("defect_idx")
        expected = item["expected"]
        wrong = item.get("wrong", "")

        t_total0 = time.time()

        # Route (same rule for both arms: fuzzy router).
        decision, confidence = fuzzy_router(prompt, canonical)

        # Edit.
        if arm == "cold":
            edit, timing = cold_push(decision)
        elif arm == "warm":
            edit, timing = warm_push(decision)
        else:
            raise ValueError(arm)

        t_probe0 = time.time()
        final = probe(prompt)
        probe_s = time.time() - t_probe0

        observed = classify_answer(final, expected, wrong)
        total_s = time.time() - t_total0

        if truth is None:
            passed = expected.lower() in final.lower()
            kind = "regression"
        else:
            passed = observed == "correct"
            kind = "defect"

        marker = "C" if passed else "-"
        truth_s = f"d{truth}" if truth is not None else "none"
        dec_s = f"d{decision}" if decision is not None else "none"
        edit_s = timing.get("total_s", 0.0)
        print(
            f"  {i:2d}. {marker}  {kind:10s}  truth={truth_s:5s} -> decided={dec_s:5s} "
            f"(conf={confidence:.2f})  edit={edit_s:.2f}s  probe={probe_s:.2f}s  "
            f"total={total_s:.2f}s  out={final[:60]!r}"
        )

        records.append({
            "order": i,
            "prompt": prompt,
            "kind": kind,
            "truth_defect_idx": truth,
            "routed_to": decision,
            "router_confidence": confidence,
            "router_correct": decision == truth,
            "edit": edit,
            "timing": timing,
            "probe_seconds": probe_s,
            "total_seconds": total_s,
            "expected": expected,
            "wrong": wrong,
            "final": final,
            "observed_class": observed,
            "passed": passed,
        })

    n_defect = sum(1 for r in records if r["kind"] == "defect")
    n_defect_fixed = sum(1 for r in records if r["kind"] == "defect" and r["passed"])
    n_reg = sum(1 for r in records if r["kind"] == "regression")
    n_reg_passed = sum(1 for r in records if r["kind"] == "regression" and r["passed"])

    edit_latencies = [r["timing"]["total_s"] for r in records]
    probe_latencies = [r["probe_seconds"] for r in records]
    total_latencies = [r["total_seconds"] for r in records]

    def stats(xs):
        xs_sorted = sorted(xs)
        n = len(xs_sorted)
        return {
            "min": float(xs_sorted[0]),
            "median": float(xs_sorted[n // 2]),
            "mean": float(sum(xs_sorted) / n),
            "max": float(xs_sorted[-1]),
        }

    summary = {
        "arm": arm,
        "n_defect_fixed": n_defect_fixed,
        "n_defect_total": n_defect,
        "n_reg_passed": n_reg_passed,
        "n_reg_total": n_reg,
        "edit_latency_stats": stats(edit_latencies),
        "probe_latency_stats": stats(probe_latencies),
        "total_latency_stats": stats(total_latencies),
        "records": records,
    }
    print(
        f"\n  arm={arm}  defects={n_defect_fixed}/{n_defect}  "
        f"reg={n_reg_passed}/{n_reg}  "
        f"edit_median={summary['edit_latency_stats']['median']:.2f}s  "
        f"total_median={summary['total_latency_stats']['median']:.2f}s"
    )
    return summary


def classify_verdict(cold: dict, warm: dict) -> str:
    fix_ok = warm["n_defect_fixed"] >= 6
    reg_ok = warm["n_reg_passed"] >= 3
    lat_ok = warm["edit_latency_stats"]["median"] < 0.5
    delta_fix = warm["n_defect_fixed"] - cold["n_defect_fixed"]
    delta_reg = warm["n_reg_passed"] - cold["n_reg_passed"]
    if fix_ok and reg_ok and lat_ok and delta_fix >= -1 and delta_reg >= -1:
        return "CONFIRMED"
    if fix_ok and reg_ok and delta_fix >= -1 and delta_reg >= -1:
        return "PARTIAL"  # correctness holds, latency target missed
    if not (fix_ok and reg_ok) or delta_fix < -1 or delta_reg < -1:
        return "REFUTED"
    return "INCONCLUSIVE"


def main() -> dict:
    # Pre-flight.
    r = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=3)
    r.raise_for_status()
    h = r.json()
    model = h.get("llm_model", "")
    print(f"[exp031] daemon health: status={h['status']} model={model} "
          f"uptime={h['uptime_seconds']:.0f}s")
    if "spokes" not in model.lower():
        raise RuntimeError(f"spokes-enabled model required, got: {model}")

    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]
    test_set, canonical = build_test_set(defects_all)
    print(f"[exp031] test_set: {len(test_set)} items "
          f"({sum(1 for x in test_set if x['defect_idx'])} defects + "
          f"{sum(1 for x in test_set if not x['defect_idx'])} regressions)")

    arms_out = {}
    for arm in ["cold", "warm"]:
        arms_out[arm] = run_arm(arm, test_set, canonical)
        gc.collect()

    cold = arms_out["cold"]
    warm = arms_out["warm"]
    verdict = classify_verdict(cold, warm)

    # Output-level divergence: count prompts where cold and warm disagree
    # on final answer class (correct/wrong/mixed/neither).
    divergences = []
    for c, w in zip(cold["records"], warm["records"]):
        if c["observed_class"] != w["observed_class"] or c["passed"] != w["passed"]:
            divergences.append({
                "order": c["order"],
                "prompt": c["prompt"],
                "cold_observed": c["observed_class"],
                "warm_observed": w["observed_class"],
                "cold_passed": c["passed"],
                "warm_passed": w["passed"],
                "cold_final": c["final"][:120],
                "warm_final": w["final"][:120],
            })

    # Final cleanup: leave daemon in ramp-only state.
    print("\n[exp031] cleanup: disabling all spokes (ramp state restored).")
    try:
        Daemon(DAEMON_URL).disable_all_spokes()
    except Exception as e:
        print(f"[exp031] cleanup warning: {e}")

    summary = {
        "experiment": "EXP-031",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "daemon_url": DAEMON_URL,
            "model": model,
            "selected_defects": SELECTED_DEFECT_INDICES,
            "n_regression_prompts": len(REGRESSION_PROMPTS),
            "router": "fuzzy (EXP-029b)",
            "gate_bias": GATE_BIAS,
        },
        "cold_arm": {k: v for k, v in cold.items() if k != "records"},
        "warm_arm": {k: v for k, v in warm.items() if k != "records"},
        "cold_records": cold["records"],
        "warm_records": warm["records"],
        "output_divergences": divergences,
        "n_divergences": len(divergences),
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"exp031_{ts}.json"
    latest = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print(f"VERDICT: {verdict}")
    print(f"  cold  defects={cold['n_defect_fixed']}/{cold['n_defect_total']}  "
          f"reg={cold['n_reg_passed']}/{cold['n_reg_total']}  "
          f"edit_median={cold['edit_latency_stats']['median']:.2f}s  "
          f"total_median={cold['total_latency_stats']['median']:.2f}s")
    print(f"  warm  defects={warm['n_defect_fixed']}/{warm['n_defect_total']}  "
          f"reg={warm['n_reg_passed']}/{warm['n_reg_total']}  "
          f"edit_median={warm['edit_latency_stats']['median']:.2f}s  "
          f"total_median={warm['total_latency_stats']['median']:.2f}s")
    speedup = (
        cold["edit_latency_stats"]["median"] / warm["edit_latency_stats"]["median"]
        if warm["edit_latency_stats"]["median"] > 0 else float("inf")
    )
    print(f"  edit-latency speedup: {speedup:.1f}x")
    print(f"  output divergences: {len(divergences)}/{len(test_set)}")
    print(f"  saved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
