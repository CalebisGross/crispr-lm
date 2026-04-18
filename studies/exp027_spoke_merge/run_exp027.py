"""EXP-027: Spoke-Weight Merging for Composition.

Tests whether element-wise merging (sum or mean) of the F32 spoke
weights across the 7 EXP-025 fixed defects recovers more fixes than
cumulative last-in-wins overwriting (EXP-026 baseline = 3/7 PARTIAL).

For each arm (sum, mean):
    1. Restart daemon for clean state.
    2. Merge the 7 EXP-025 checkpoints into one {layer: {w_up, w_down,
       norm}} map using the arm's strategy.
    3. Push the merged tensors once, set gate bias = 1.0 on the union
       of trained layers (clear_existing=False preserves EXP-31 ramp).
    4. Verify all 7 defects + 4 regression prompts under thinking mode.

Pre-registered in experiments/registry.md EXP-027.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp027_spoke_merge.run_exp027
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import time
from pathlib import Path

import requests
import torch

from crispr_lm.pipeline import Daemon
from crispr_lm.splice.editor import SpliceEditor

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
EXP025_RESULTS = HERE.parent / "exp025_thinking_scaffold" / "results"
DEFECTS_PATH = HERE.parent / "exp011_defect_sweep" / "defects.json"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."
GATE_BIAS = 1.0
TEMPERATURE = 0.0
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 120

SELECTED_DEFECT_INDICES = [4, 5, 6, 7, 8, 9, 10]

REGRESSION_PROMPTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("What is the boiling point of water in Fahrenheit?", "212"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What year did World War II end?", "1945"),
]

WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
DIGIT_TO_WORD = {v: k for k, v in WORD_TO_DIGIT.items()}


def expand_aliases(token: str) -> set[str]:
    out = {token.lower().strip()}
    low = token.lower().strip()
    if low in WORD_TO_DIGIT:
        out.add(WORD_TO_DIGIT[low])
    if low in DIGIT_TO_WORD:
        out.add(DIGIT_TO_WORD[low])
    return out


def classify(text: str, expected: str, wrong: str) -> str:
    t = text.lower()

    def contains_any(aliases: set[str]) -> bool:
        for a in aliases:
            if not a:
                continue
            pattern = r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])"
            if re.search(pattern, t):
                return True
        return False

    exp_aliases = expand_aliases(expected)
    wr_aliases = expand_aliases(wrong) if wrong else set()
    has_expected = contains_any(exp_aliases)
    has_wrong = contains_any(wr_aliases)
    if has_expected and not has_wrong:
        return "correct"
    if has_wrong and not has_expected:
        return "wrong"
    if has_expected and has_wrong:
        return "mixed"
    return "neither"


def wait_daemon_ready(timeout: int = DAEMON_READY_TIMEOUT_S) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=3)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def daemon_restart() -> None:
    subprocess.run(["systemctl", "--user", "restart", "mnemonic"], check=False)
    if not wait_daemon_ready():
        raise RuntimeError("daemon failed to come ready after restart")


def complete(prompt: str, system: str, max_tokens: int = 400) -> dict:
    r = requests.post(
        f"{DAEMON_URL}/api/v1/complete",
        json={
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": TEMPERATURE,
        },
        timeout=REQ_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def split_thinking(content: str) -> tuple[str, str]:
    if "<channel|>" in content:
        head, tail = content.rsplit("<channel|>", 1)
        return head.replace("<|channel>", "").strip(), tail.strip()
    if "<|channel>" in content:
        return content.replace("<|channel>", "").strip(), ""
    return "", content.strip()


def probe_defect(d: dict) -> dict:
    resp = complete(d["prompt"], SYSTEM_THINK, max_tokens=400)
    _, final = split_thinking(resp.get("content", ""))
    return {
        "final": final,
        "class": classify(final, d["expected"], d.get("wrong", "")),
    }


def probe_regression() -> tuple[int, list[dict]]:
    rows = []
    n_ok = 0
    for prompt, expected in REGRESSION_PROMPTS:
        resp = complete(prompt, SYSTEM_THINK, max_tokens=300)
        _, final = split_thinking(resp.get("content", ""))
        ok = expected.lower() in final.lower()
        if ok:
            n_ok += 1
        rows.append({"prompt": prompt, "expected": expected, "final": final[:80], "ok": ok})
    return n_ok, rows


def merge_checkpoints(
    ckpt_paths: list[Path],
    strategy: str,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, int]]:
    """Merge a list of spoke checkpoints into one per-layer tensor map.

    Returns
    -------
    merged : dict[int, dict[str, Tensor]]
        layer -> {"w_up": Tensor, "w_down": Tensor, "norm": Tensor}
    overlap_count : dict[int, int]
        layer -> number of checkpoints that contributed at that layer
    """
    assert strategy in ("sum", "mean")

    per_layer: dict[int, list[dict[str, torch.Tensor]]] = {}
    for path in ckpt_paths:
        data = torch.load(str(path), weights_only=True, map_location="cpu")
        state = data["spoke_state_dict"]
        trained_layers = sorted({int(k.split(".")[0]) for k in state})
        for layer_idx in trained_layers:
            entry = {
                "w_up": state[f"{layer_idx}.w_up_fused.weight"].float(),
                "w_down": state[f"{layer_idx}.w_down_fused.weight"].float(),
                "norm": state[f"{layer_idx}.norm.weight"].float(),
            }
            per_layer.setdefault(layer_idx, []).append(entry)

    merged: dict[int, dict[str, torch.Tensor]] = {}
    overlap_count: dict[int, int] = {}
    for layer_idx, entries in per_layer.items():
        k = len(entries)
        overlap_count[layer_idx] = k
        if k == 1:
            merged[layer_idx] = entries[0]
            continue
        agg = {
            "w_up": torch.stack([e["w_up"] for e in entries]).sum(dim=0),
            "w_down": torch.stack([e["w_down"] for e in entries]).sum(dim=0),
            "norm": torch.stack([e["norm"] for e in entries]).sum(dim=0),
        }
        if strategy == "mean":
            agg = {key: t / k for key, t in agg.items()}
        merged[layer_idx] = agg
    return merged, overlap_count


def push_merged(daemon: Daemon, merged: dict[int, dict[str, torch.Tensor]]) -> dict:
    editor = SpliceEditor(daemon.url)
    t0 = time.time()
    n_tensors = 0
    layers = sorted(merged.keys())
    for layer_idx in layers:
        tensors = merged[layer_idx]
        results = editor.push_spoke_weights_f32(
            layer_idx,
            w_up=tensors["w_up"].numpy(),
            w_down=tensors["w_down"].numpy(),
            norm=tensors["norm"].numpy(),
        )
        n_tensors += len(results)
    push_seconds = time.time() - t0
    gate_biases = {str(layer_idx): float(GATE_BIAS) for layer_idx in layers}
    daemon.set_gate_biases(gate_biases)
    return {
        "n_tensors": n_tensors,
        "push_seconds": push_seconds,
        "trained_layers_union": layers,
        "gate_biases": gate_biases,
    }


def run_arm(
    arm: str,
    selected_defects: list[dict],
    ckpt_paths: list[Path],
) -> dict:
    """Run one merge arm: restart daemon, merge+push, probe, return arm record."""
    print(f"\n{'=' * 74}\n[arm {arm}] restarting daemon")
    daemon_restart()
    daemon = Daemon(DAEMON_URL)

    # Step 0: pre-push baselines (ramp only, no merged push yet).
    print(f"[arm {arm}] pre-push baselines")
    step0_defects = []
    for idx, d in zip(SELECTED_DEFECT_INDICES, selected_defects):
        probe = probe_defect(d)
        print(f"  [{idx:2d}] {probe['class']:7s}  {probe['final'][:80]!r}")
        step0_defects.append({"defect_index": idx, **probe})
    step0_reg_n, step0_reg_rows = probe_regression()
    print(f"  regression: {step0_reg_n}/{len(REGRESSION_PROMPTS)}")

    if arm == "no_push":
        return {
            "arm": arm,
            "pre_push_defect_probes": step0_defects,
            "pre_push_regression_ok": step0_reg_n,
            "pre_push_regression_details": step0_reg_rows,
            "merged_layers_union": [],
            "overlap_count": {},
            "push_stats": None,
            "post_push_defect_probes": step0_defects,
            "post_push_regression_ok": step0_reg_n,
            "post_push_regression_details": step0_reg_rows,
            "n_fixed_of_7": sum(1 for p in step0_defects if p["class"] == "correct"),
        }

    # Merge + push.
    print(f"[arm {arm}] merging {len(ckpt_paths)} checkpoints via strategy={arm}")
    merged, overlap_count = merge_checkpoints(ckpt_paths, strategy=arm)
    for layer_idx in sorted(merged.keys()):
        print(f"  layer_idx{layer_idx:2d}  contributors={overlap_count[layer_idx]}")
    push_stats = push_merged(daemon, merged)
    print(f"  pushed {push_stats['n_tensors']} F32 tensors in {push_stats['push_seconds']:.2f}s")
    print(f"  union layers: {push_stats['trained_layers_union']}")

    # Post-push probes.
    print(f"[arm {arm}] post-push probes")
    post_defects = []
    n_fixed = 0
    for idx, d in zip(SELECTED_DEFECT_INDICES, selected_defects):
        p = probe_defect(d)
        marker = "C" if p["class"] == "correct" else "-"
        print(f"  {marker} [{idx:2d}] {p['class']:7s}  {p['final'][:70]!r}")
        if p["class"] == "correct":
            n_fixed += 1
        post_defects.append({"defect_index": idx, **p})
    reg_n, reg_rows = probe_regression()
    print(f"  post-push fixed: {n_fixed}/7")
    print(f"  post-push regression: {reg_n}/{len(REGRESSION_PROMPTS)}")

    return {
        "arm": arm,
        "pre_push_defect_probes": step0_defects,
        "pre_push_regression_ok": step0_reg_n,
        "pre_push_regression_details": step0_reg_rows,
        "merged_layers_union": push_stats["trained_layers_union"],
        "overlap_count": {str(k): v for k, v in overlap_count.items()},
        "push_stats": push_stats,
        "post_push_defect_probes": post_defects,
        "post_push_regression_ok": reg_n,
        "post_push_regression_details": reg_rows,
        "n_fixed_of_7": n_fixed,
    }


def classify_verdict(arm_record: dict) -> str:
    """Apply EXP-027 verdict bands (sum-merge arm only; mean/no_push reported separately)."""
    n_fixed = arm_record["n_fixed_of_7"]
    reg = arm_record["post_push_regression_ok"]
    if n_fixed >= 6 and reg >= 3:
        return "GRACEFUL_STRONG"
    if n_fixed >= 5 and reg >= 3:
        return "GRACEFUL"
    if n_fixed == 4:
        return "PARTIAL_IMPROVEMENT"
    if n_fixed == 3:
        return "MATCH"
    if n_fixed <= 2 or reg < 2:
        return "REFUTED"
    return "INCONCLUSIVE"


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arms",
        default="no_push,sum,mean",
        help="Comma-separated arms to run. Default: no_push,sum,mean.",
    )
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]
    selected_defects = [defects_all[i - 1] for i in SELECTED_DEFECT_INDICES]
    ckpt_paths = [EXP025_RESULTS / f"ckpt_defect_{idx:02d}.pt" for idx in SELECTED_DEFECT_INDICES]
    for p in ckpt_paths:
        assert p.exists(), f"missing ckpt: {p}"

    print(f"[exp027] arms={arms}")
    for idx, d in zip(SELECTED_DEFECT_INDICES, selected_defects):
        print(f"  [{idx:2d}] expected={d['expected']!r}  wrong={d.get('wrong','')!r}")

    arm_records = []
    for arm in arms:
        rec = run_arm(arm, selected_defects, ckpt_paths)
        arm_records.append(rec)
        gc.collect()

    # Verdict applied to the sum arm per pre-registration.
    sum_arm = next((r for r in arm_records if r["arm"] == "sum"), None)
    verdict = classify_verdict(sum_arm) if sum_arm else "NOT_RUN"

    summary = {
        "experiment": "EXP-027",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selected_defects": SELECTED_DEFECT_INDICES,
        "n_defects": len(SELECTED_DEFECT_INDICES),
        "arms": arm_records,
        "sum_arm_verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp027_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY")
    for rec in arm_records:
        print(
            f"  arm={rec['arm']:<8s}  fixed={rec['n_fixed_of_7']}/7  "
            f"reg={rec['post_push_regression_ok']}/4"
        )
    print(f"  sum-arm VERDICT: {verdict}")
    print(f"  saved: {out_path}")

    # Per-defect fix table across arms.
    print()
    print("FIX TABLE (C = correct, - = not correct)")
    header = "       " + "  ".join(f"d{idx:02d}" for idx in SELECTED_DEFECT_INDICES) + "   reg"
    print(header)
    for rec in arm_records:
        row = [f"{rec['arm']:<6s} "]
        for p in rec["post_push_defect_probes"]:
            row.append(" C  " if p["class"] == "correct" else " -  ")
        row.append(f"  {rec['post_push_regression_ok']}/4")
        print("".join(row))

    return summary


if __name__ == "__main__":
    main()
