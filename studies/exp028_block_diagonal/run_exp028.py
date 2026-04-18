"""EXP-028: Block-Diagonal Spoke Composition via Spoke-Slot Packing.

Packs multiple EXP-025 spoke checkpoints into disjoint fused-slot index
ranges of the 256-slot fused adapter. The spoke forward
``up @ SiLU(down @ norm(h))`` factors exactly into per-block contributions
when w_down's rows and w_up's columns are block-partitioned with zeros
off-diagonal, giving clean additive composition up to the n_spokes=4
natural capacity. Beyond 4 adapters per layer, rank-per-adapter is
truncated via importance ranking over the 256 fused slots.

Arms:
    - pairwise: pack defects 5 (Mercury) and 10 (stapes), each rank-128.
    - full_7way: pack all 7 EXP-025 fixed defects; rank = 256 // k_layer.
    - (control) no_push: restart-only baseline.

Pre-registered in experiments/registry.md EXP-028.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp028_block_diagonal.run_exp028
    python -m studies.exp028_block_diagonal.run_exp028 --arms pairwise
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
FUSED_RANK = 256

FULL_7WAY_INDICES = [4, 5, 6, 7, 8, 9, 10]
PAIRWISE_INDICES = [5, 10]  # Mercury + stapes, both touch L30-L34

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


def load_entries(
    defect_indices: list[int],
) -> dict[int, list[tuple[int, dict[str, torch.Tensor]]]]:
    """Return layer -> [(defect_index, {w_up, w_down, norm}), ...]."""
    per_layer: dict[int, list[tuple[int, dict[str, torch.Tensor]]]] = {}
    for idx in defect_indices:
        path = EXP025_RESULTS / f"ckpt_defect_{idx:02d}.pt"
        data = torch.load(str(path), weights_only=True, map_location="cpu")
        state = data["spoke_state_dict"]
        trained_layers = sorted({int(k.split(".")[0]) for k in state})
        for layer_idx in trained_layers:
            entry = {
                "w_up": state[f"{layer_idx}.w_up_fused.weight"].float(),
                "w_down": state[f"{layer_idx}.w_down_fused.weight"].float(),
                "norm": state[f"{layer_idx}.norm.weight"].float(),
            }
            per_layer.setdefault(layer_idx, []).append((idx, entry))
    return per_layer


def pack_block_diagonal(
    entries: list[tuple[int, dict[str, torch.Tensor]]],
    fused_rank: int = FUSED_RANK,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Block-pack k adapters into one fused adapter with zero cross-terms.

    importance-ranked top-r selection per adapter, where r = fused_rank // k.
    Each adapter's norm_weight is folded into its truncated w_down rows,
    so the merged norm can be identity.
    """
    k = len(entries)
    first = entries[0][1]
    d_model = first["w_up"].shape[0]
    if k == 1:
        return {
            "w_up": first["w_up"].clone(),
            "w_down": first["w_down"].clone(),
            "norm": first["norm"].clone(),
        }, {"k": 1, "r_per": fused_rank, "defect_slots": {str(entries[0][0]): [0, fused_rank]}}

    r_per = fused_rank // k
    fused_up = torch.zeros(d_model, fused_rank, dtype=torch.float32)
    fused_down = torch.zeros(fused_rank, d_model, dtype=torch.float32)
    defect_slots: dict[str, list[int]] = {}

    for i, (defect_idx, e) in enumerate(entries):
        w_up = e["w_up"]       # [d_model, 256]
        w_down = e["w_down"]   # [256, d_model]
        norm_weight = e["norm"]  # [d_model]

        w_down_folded = w_down * norm_weight.unsqueeze(0)

        up_norms = w_up.norm(dim=0)     # [256]
        down_norms = w_down.norm(dim=1)  # [256]
        importance = up_norms * down_norms
        top_idx = torch.topk(importance, r_per).indices.sort().values

        slot_start = i * r_per
        slot_end = slot_start + r_per
        fused_up[:, slot_start:slot_end] = w_up[:, top_idx]
        fused_down[slot_start:slot_end, :] = w_down_folded[top_idx, :]
        defect_slots[str(defect_idx)] = [slot_start, slot_end]

    merged_norm = torch.ones(d_model, dtype=torch.float32)
    meta = {
        "k": k,
        "r_per": r_per,
        "slots_used": k * r_per,
        "slots_padded": fused_rank - k * r_per,
        "defect_slots": defect_slots,
    }
    return {"w_up": fused_up, "w_down": fused_down, "norm": merged_norm}, meta


def build_merged_map(
    per_layer: dict[int, list[tuple[int, dict[str, torch.Tensor]]]],
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, dict]]:
    merged: dict[int, dict[str, torch.Tensor]] = {}
    meta_by_layer: dict[int, dict] = {}
    for layer_idx, entries in per_layer.items():
        tensors, meta = pack_block_diagonal(entries)
        merged[layer_idx] = tensors
        meta_by_layer[layer_idx] = meta
    return merged, meta_by_layer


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
    gate_biases = {str(L): float(GATE_BIAS) for L in layers}
    daemon.set_gate_biases(gate_biases)
    return {
        "n_tensors": n_tensors,
        "push_seconds": push_seconds,
        "trained_layers_union": layers,
        "gate_biases": gate_biases,
    }


def probe_set(
    probe_indices: list[int],
    defects_all: list[dict],
) -> tuple[list[dict], int]:
    """Probe each defect in probe_indices; return (records, n_fixed)."""
    records = []
    n_fixed = 0
    for idx in probe_indices:
        d = defects_all[idx - 1]
        p = probe_defect(d)
        records.append({"defect_index": idx, **p})
        marker = "C" if p["class"] == "correct" else "-"
        print(f"  {marker} [{idx:2d}] {p['class']:7s}  {p['final'][:70]!r}")
        if p["class"] == "correct":
            n_fixed += 1
    return records, n_fixed


def run_arm(
    arm: str,
    defects_all: list[dict],
) -> dict:
    print(f"\n{'=' * 74}\n[arm {arm}] restarting daemon")
    daemon_restart()
    daemon = Daemon(DAEMON_URL)

    if arm == "no_push":
        probe_indices = FULL_7WAY_INDICES
    elif arm == "pairwise":
        probe_indices = PAIRWISE_INDICES
    elif arm == "full_7way":
        probe_indices = FULL_7WAY_INDICES
    else:
        raise ValueError(f"unknown arm: {arm}")

    # Pre-push baseline.
    print(f"[arm {arm}] pre-push baselines (probing {probe_indices})")
    pre_records, pre_fixed = probe_set(probe_indices, defects_all)
    pre_reg_n, pre_reg_rows = probe_regression()
    print(f"  regression: {pre_reg_n}/{len(REGRESSION_PROMPTS)}")

    if arm == "no_push":
        return {
            "arm": arm,
            "probe_indices": probe_indices,
            "pre_push_defect_probes": pre_records,
            "pre_push_regression_ok": pre_reg_n,
            "pre_push_regression_details": pre_reg_rows,
            "meta_by_layer": {},
            "push_stats": None,
            "post_push_defect_probes": pre_records,
            "post_push_regression_ok": pre_reg_n,
            "post_push_regression_details": pre_reg_rows,
            "n_fixed": pre_fixed,
            "n_total": len(probe_indices),
        }

    # Build merge.
    if arm == "pairwise":
        packed_indices = PAIRWISE_INDICES
    else:
        packed_indices = FULL_7WAY_INDICES
    print(f"[arm {arm}] packing {len(packed_indices)} checkpoints block-diagonally")
    per_layer = load_entries(packed_indices)
    merged, meta_by_layer = build_merged_map(per_layer)
    for layer_idx in sorted(meta_by_layer.keys()):
        m = meta_by_layer[layer_idx]
        used = m.get("slots_used", m["r_per"])
        print(
            f"  L{layer_idx:2d}  k={m['k']}  r_per={m['r_per']}  "
            f"slots_used={used}/{FUSED_RANK}"
        )

    push_stats = push_merged(daemon, merged)
    print(f"  pushed {push_stats['n_tensors']} F32 tensors in {push_stats['push_seconds']:.2f}s")
    print(f"  union layers: {push_stats['trained_layers_union']}")

    # Post-push probes.
    print(f"[arm {arm}] post-push probes (probing {probe_indices})")
    post_records, post_fixed = probe_set(probe_indices, defects_all)
    post_reg_n, post_reg_rows = probe_regression()
    print(f"  post-push fixed: {post_fixed}/{len(probe_indices)}")
    print(f"  post-push regression: {post_reg_n}/{len(REGRESSION_PROMPTS)}")

    return {
        "arm": arm,
        "probe_indices": probe_indices,
        "packed_indices": packed_indices,
        "pre_push_defect_probes": pre_records,
        "pre_push_regression_ok": pre_reg_n,
        "pre_push_regression_details": pre_reg_rows,
        "meta_by_layer": {str(k): v for k, v in meta_by_layer.items()},
        "push_stats": push_stats,
        "post_push_defect_probes": post_records,
        "post_push_regression_ok": post_reg_n,
        "post_push_regression_details": post_reg_rows,
        "n_fixed": post_fixed,
        "n_total": len(probe_indices),
    }


def classify_verdict(records: list[dict]) -> str:
    """Primary verdict derived from the pairwise arm per pre-registration."""
    pw = next((r for r in records if r["arm"] == "pairwise"), None)
    f7 = next((r for r in records if r["arm"] == "full_7way"), None)

    pw_fixed = pw["n_fixed"] if pw else None
    pw_reg = pw["post_push_regression_ok"] if pw else None
    f7_fixed = f7["n_fixed"] if f7 else None
    f7_reg = f7["post_push_regression_ok"] if f7 else None

    if pw_fixed == 2 and pw_reg is not None and pw_reg >= 3:
        return "GRACEFUL_STRONG"
    if pw_fixed == 2:
        return "GRACEFUL"
    if f7_fixed is not None and f7_fixed >= 5 and f7_reg is not None and f7_reg >= 3:
        return "GRACEFUL"
    if pw_fixed == 1 or (f7_fixed is not None and f7_fixed == 4):
        return "PARTIAL_IMPROVEMENT"
    if f7_fixed is not None and f7_fixed == 3:
        return "MATCH"
    if pw_fixed == 0 and pw_reg is not None and pw_reg < 2:
        return "REFUTED"
    if f7_fixed is not None and f7_fixed <= 2:
        return "REFUTED"
    if pw_fixed == 0:
        return "MATCH"
    return "INCONCLUSIVE"


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arms",
        default="no_push,pairwise,full_7way",
        help="Comma-separated arms. Default: no_push,pairwise,full_7way.",
    )
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]
    print(f"[exp028] arms={arms}")

    arm_records = []
    for arm in arms:
        rec = run_arm(arm, defects_all)
        arm_records.append(rec)
        gc.collect()

    verdict = classify_verdict(arm_records)

    summary = {
        "experiment": "EXP-028",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "full_7way_indices": FULL_7WAY_INDICES,
        "pairwise_indices": PAIRWISE_INDICES,
        "arms": arm_records,
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp028_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY")
    for rec in arm_records:
        print(
            f"  arm={rec['arm']:<10s}  fixed={rec['n_fixed']}/{rec['n_total']}  "
            f"reg={rec['post_push_regression_ok']}/4  "
            f"probed={rec['probe_indices']}"
        )
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")

    return summary


if __name__ == "__main__":
    main()
