"""EXP-031c: Warm Hotswap with Zero-Tensor + Ramp-Bias Restore.

EXP-031b left 1/7 defects (d8 Saturn) and 1/4 regressions (Canberra)
failing under warm hotswap. Mechanism: previously-pushed defect tensors
remain in deactivated layer slots, gated by ramp bias. This experiment
pushes ZERO tensors to deactivated layers so the spoke contribution is
neutralized regardless of gate_bias, while untouched layers retain the
pretrained ramp. Gate biases on deactivated layers are also restored to
ramp values (same as EXP-031b) for consistency with cold-restart state.

Pre-registered in experiments/registry.md EXP-031c.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp031c_zero_tensors.run_exp031c
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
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

# Shapes from EXP-025 rank-64 fused spokes (fused_rank=256, d_model=1536).
# All EXP-011 defects share these shapes.
SHAPE_W_UP = (1536, 256)
SHAPE_W_DOWN = (256, 1536)
SHAPE_NORM = (1536,)


ZERO_W_UP = np.zeros(SHAPE_W_UP, dtype=np.float32)
ZERO_W_DOWN = np.zeros(SHAPE_W_DOWN, dtype=np.float32)
ZERO_NORM = np.zeros(SHAPE_NORM, dtype=np.float32)


def build_test_set(defects_all: list[dict]) -> tuple[list[dict], dict[int, str]]:
    canonical = {i: defects_all[i - 1]["prompt"] for i in SELECTED_DEFECT_INDICES}
    test_set: list[dict] = []
    for i in SELECTED_DEFECT_INDICES:
        d = defects_all[i - 1]
        test_set.append({
            "prompt": d["prompt"], "expected": d["expected"],
            "wrong": d.get("wrong", ""), "defect_idx": i,
        })
    for prompt, expected in REGRESSION_PROMPTS:
        test_set.append({
            "prompt": prompt, "expected": expected, "wrong": "", "defect_idx": None,
        })
    return test_set, canonical


def cold_push(defect_idx: int | None) -> tuple[dict, dict]:
    t0 = time.time()
    daemon_restart()
    restart_s = time.time() - t0
    if defect_idx is None:
        return ({"ckpt": None, "target_layers": [], "push_stats": None},
                {"restart_s": restart_s, "push_s": 0.0, "total_s": restart_s})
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
    return ({"ckpt": ckpt_path.name, "target_layers": target_layers, "push_stats": push_stats},
            {"restart_s": restart_s, "push_s": push_s, "total_s": restart_s + push_s})


def warm_zero_push(
    defect_idx: int | None,
    editor: SpliceEditor,
    ramp_snapshot: dict[int, float],
    prev_active: set[int],
) -> tuple[dict, dict, set[int]]:
    """Restore ramp-bias + push zero tensors on (prev_active - new_active),
    then push new defect tensors and set gate_bias=1.0 on new_active.
    """
    t0 = time.time()

    if defect_idx is None:
        # Deactivate previously-active layers: zeros + ramp bias.
        n_zeroed = 0
        for L in sorted(prev_active):
            editor.push_spoke_weights_f32(
                L, w_up=ZERO_W_UP, w_down=ZERO_W_DOWN, norm=ZERO_NORM,
            )
            n_zeroed += 1
        if prev_active:
            editor.push_gate_biases({L: ramp_snapshot[L] for L in prev_active})
        total_s = time.time() - t0
        return (
            {"ckpt": None, "target_layers": [], "push_stats": {"n_zeroed": n_zeroed}},
            {"zero_restore_s": total_s, "push_s": 0.0, "total_s": total_s},
            set(),
        )

    ckpt_path = EXP025_RESULTS / f"ckpt_defect_{defect_idx:02d}.pt"
    data = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    state = data["spoke_state_dict"]
    target_layers = sorted({int(k.split(".")[0]) for k in state})
    new_active = set(target_layers)

    to_deactivate = prev_active - new_active

    t_zero0 = time.time()
    for L in sorted(to_deactivate):
        editor.push_spoke_weights_f32(
            L, w_up=ZERO_W_UP, w_down=ZERO_W_DOWN, norm=ZERO_NORM,
        )
    if to_deactivate:
        editor.push_gate_biases({L: ramp_snapshot[L] for L in to_deactivate})
    zero_s = time.time() - t_zero0

    t_push0 = time.time()
    n_tensors = 0
    for L in target_layers:
        results = editor.push_spoke_weights_f32(
            L,
            w_up=state[f"{L}.w_up_fused.weight"].float().numpy(),
            w_down=state[f"{L}.w_down_fused.weight"].float().numpy(),
            norm=state[f"{L}.norm.weight"].float().numpy(),
        )
        n_tensors += len(results)
    editor.push_gate_biases({L: float(GATE_BIAS) for L in target_layers})
    push_s = time.time() - t_push0
    total_s = time.time() - t0

    return (
        {
            "ckpt": ckpt_path.name, "target_layers": target_layers,
            "push_stats": {
                "n_tensors": n_tensors, "push_seconds": push_s,
                "trained_layers": target_layers,
                "zeroed_layers": sorted(to_deactivate),
            },
        },
        {"zero_restore_s": zero_s, "push_s": push_s, "total_s": total_s},
        new_active,
    )


def run_arm(arm: str, test_set: list[dict], canonical: dict[int, str]) -> dict:
    print(f"\n{'=' * 74}\n[arm {arm}] starting")

    ramp_snapshot: dict[int, float] = {}
    editor = SpliceEditor(DAEMON_URL)
    prev_active: set[int] = set()

    if arm == "warm_zero":
        print("  [warm_zero] one restart, snapshot ramp, then zero-tensor hotswap.")
        daemon_restart()
        status = editor.get_status()
        ramp_snapshot = {layer: s.gate_bias for layer, s in status.items()}

    records = []
    for i, item in enumerate(test_set, 1):
        prompt = item["prompt"]
        truth = item.get("defect_idx")
        expected = item["expected"]
        wrong = item.get("wrong", "")

        t_total0 = time.time()
        decision, confidence = fuzzy_router(prompt, canonical)

        if arm == "cold":
            edit, timing = cold_push(decision)
        elif arm == "warm_zero":
            edit, timing, new_active = warm_zero_push(
                decision, editor, ramp_snapshot, prev_active
            )
            prev_active = new_active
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
            "order": i, "prompt": prompt, "kind": kind,
            "truth_defect_idx": truth, "routed_to": decision,
            "router_confidence": confidence, "router_correct": decision == truth,
            "edit": edit, "timing": timing, "probe_seconds": probe_s,
            "total_seconds": total_s, "expected": expected, "wrong": wrong,
            "final": final, "observed_class": observed, "passed": passed,
        })

    n_defect = sum(1 for r in records if r["kind"] == "defect")
    n_defect_fixed = sum(1 for r in records if r["kind"] == "defect" and r["passed"])
    n_reg = sum(1 for r in records if r["kind"] == "regression")
    n_reg_passed = sum(1 for r in records if r["kind"] == "regression" and r["passed"])

    def stats(xs):
        xs_sorted = sorted(xs)
        n = len(xs_sorted)
        return {
            "min": float(xs_sorted[0]), "median": float(xs_sorted[n // 2]),
            "mean": float(sum(xs_sorted) / n), "max": float(xs_sorted[-1]),
        }

    edit_latencies = [r["timing"]["total_s"] for r in records]
    probe_latencies = [r["probe_seconds"] for r in records]
    total_latencies = [r["total_seconds"] for r in records]

    summary = {
        "arm": arm, "n_defect_fixed": n_defect_fixed, "n_defect_total": n_defect,
        "n_reg_passed": n_reg_passed, "n_reg_total": n_reg,
        "edit_latency_stats": stats(edit_latencies),
        "probe_latency_stats": stats(probe_latencies),
        "total_latency_stats": stats(total_latencies),
        "ramp_snapshot": {str(k): v for k, v in ramp_snapshot.items()} if arm == "warm_zero" else None,
        "records": records,
    }
    print(
        f"\n  arm={arm}  defects={n_defect_fixed}/{n_defect}  "
        f"reg={n_reg_passed}/{n_reg}  "
        f"edit_median={summary['edit_latency_stats']['median']:.2f}s"
    )
    return summary


def classify_verdict(cold: dict, warm: dict) -> str:
    fix = warm["n_defect_fixed"]
    reg = warm["n_reg_passed"]
    lat_ok = warm["edit_latency_stats"]["median"] < 0.5
    if fix == 7 and reg == 4 and lat_ok:
        return "CONFIRMED_STRONG"
    if lat_ok and (
        (fix >= 6 and reg >= 4) or (fix == 7 and reg >= 3)
    ):
        return "CONFIRMED"
    # PARTIAL: strictly beats EXP-031b's 6/3 at sub-0.5s latency.
    if lat_ok and (fix > 6 or reg > 3):
        return "PARTIAL"
    return "REFUTED"


def main() -> dict:
    r = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=5)
    r.raise_for_status()
    h = r.json()
    model = h.get("llm_model", "")
    print(f"[exp031c] daemon: status={h['status']} model={model} "
          f"uptime={h['uptime_seconds']:.0f}s")
    if "spokes" not in model.lower():
        raise RuntimeError(f"spokes-enabled model required, got: {model}")

    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]
    test_set, canonical = build_test_set(defects_all)

    arms_out = {}
    for arm in ["cold", "warm_zero"]:
        arms_out[arm] = run_arm(arm, test_set, canonical)
        gc.collect()

    cold = arms_out["cold"]
    warm = arms_out["warm_zero"]
    verdict = classify_verdict(cold, warm)

    divergences = []
    for c, w in zip(cold["records"], warm["records"]):
        if c["observed_class"] != w["observed_class"] or c["passed"] != w["passed"]:
            divergences.append({
                "order": c["order"], "prompt": c["prompt"],
                "cold_observed": c["observed_class"], "warm_observed": w["observed_class"],
                "cold_passed": c["passed"], "warm_passed": w["passed"],
                "cold_final": c["final"][:120], "warm_final": w["final"][:120],
            })

    # Cleanup: restart once so daemon returns to pristine pretrained state.
    print("\n[exp031c] cleanup: final restart to restore pristine ramp+tensor state.")
    try:
        daemon_restart()
    except Exception as e:
        print(f"[exp031c] cleanup warning: {e}")

    summary = {
        "experiment": "EXP-031c",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "daemon_url": DAEMON_URL, "model": model,
            "selected_defects": SELECTED_DEFECT_INDICES,
            "n_regression_prompts": len(REGRESSION_PROMPTS),
            "router": "fuzzy (EXP-029b)", "gate_bias": GATE_BIAS,
            "zero_tensor_shapes": {
                "w_up": list(SHAPE_W_UP),
                "w_down": list(SHAPE_W_DOWN),
                "norm": list(SHAPE_NORM),
            },
        },
        "cold_arm": {k: v for k, v in cold.items() if k != "records"},
        "warm_arm": {k: v for k, v in warm.items() if k != "records"},
        "cold_records": cold["records"], "warm_records": warm["records"],
        "output_divergences": divergences, "n_divergences": len(divergences),
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"exp031c_{ts}.json"
    latest = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print(f"VERDICT: {verdict}")
    print(f"  cold       defects={cold['n_defect_fixed']}/{cold['n_defect_total']}  "
          f"reg={cold['n_reg_passed']}/{cold['n_reg_total']}  "
          f"edit_median={cold['edit_latency_stats']['median']:.2f}s")
    print(f"  warm_zero  defects={warm['n_defect_fixed']}/{warm['n_defect_total']}  "
          f"reg={warm['n_reg_passed']}/{warm['n_reg_total']}  "
          f"edit_median={warm['edit_latency_stats']['median']:.2f}s")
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
