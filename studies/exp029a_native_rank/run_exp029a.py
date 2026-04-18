"""EXP-029a: Native-Rank-40 Training Closes the Pack Gap?

Retrains all 7 EXP-025 thinking-fixed defects at spoke_rank=10, n_spokes=4
(fused_rank=40) — the approximate per-adapter slot budget at L32 under
6-way block-diagonal packing. Tests whether EXP-028's 4/7 ceiling is a
training-side artifact (post-hoc importance truncation discards signal)
or a capacity one (rank-40 is structurally insufficient).

Phases:
    1. Load HF base once.
    2. For each of the 7 defects, retrain at spoke_rank=10 using the
       EXP-025 target layers, thinking-scaffolded training data. Export
       a checkpoint with native fused_rank=40 tensors.
    3. Daemon restart per defect, single-defect verify at rank-40
       (baseline for single-defect fix rate).
    4. Daemon restart once, block-pack the 7 rank-40 adapters with no
       truncation needed (k*40 <= 240 <= 256), push once, verify all 7
       + regression.

Pre-registered in experiments/registry.md EXP-029a.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp029a_native_rank.run_exp029a
"""

from __future__ import annotations

import gc
import json
import re
import subprocess
import time
from pathlib import Path

import requests
import torch

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
DEFECTS_PATH = HERE.parent / "exp011_defect_sweep" / "defects.json"
EXP025_RESULTS = HERE.parent / "exp025_thinking_scaffold" / "results"

HF_MODEL = "google/gemma-4-E2B-it"
DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."
GATE_BIAS = 1.0
GATE_BIAS_INIT = 1.5
TEMPERATURE = 0.0
SEED = 42
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 120

SPOKE_RANK = 10  # per-spoke rank; with n_spokes=4 -> fused_rank = 40
N_SPOKES = 4
FUSED_RANK = SPOKE_RANK * N_SPOKES  # 40
DEPLOY_FUSED_RANK = 256
LR = 1e-4
N_STEPS = 20
KL_WEIGHT = 0.3

SELECTED_DEFECT_INDICES = [4, 5, 6, 7, 8, 9, 10]

# Target layers per defect (from EXP-025 lens localization).
TARGET_LAYERS_BY_DEFECT = {
    4: [26, 27, 28, 29, 33],
    5: [29, 30, 31, 32, 33, 34],
    6: [28, 29, 30, 31, 32],
    7: [30, 31, 32, 33, 34],
    8: [28, 29, 30, 32, 34],
    9: [27, 28, 32, 33, 34],
    10: [30, 31, 32, 33, 34],
}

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


def daemon_stop() -> None:
    subprocess.run(["systemctl", "--user", "stop", "mnemonic"], check=False)
    time.sleep(2)


def daemon_start() -> None:
    subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=False)
    if not wait_daemon_ready():
        raise RuntimeError("daemon failed to come ready after start")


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


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_one_defect(
    hf_model,
    hf_tokenizer,
    defect: dict,
    target_layers: list[int],
) -> dict[str, torch.Tensor]:
    """Train a single rank-40 adapter; return state dict keyed by layer idx."""
    from crispr_lm.edits.spoke_finetune import (
        SpokeTrainConfig,
        export_spoke_state_dict,
        train_corrective_spokes,
    )
    from crispr_lm.pipeline import _build_training_data_thinking

    training_data = _build_training_data_thinking(defect["prompt"], defect["expected"])
    cfg = SpokeTrainConfig(
        target_layers=target_layers,
        spoke_rank=SPOKE_RANK,
        n_spokes=N_SPOKES,
        lr=LR,
        n_steps=N_STEPS,
        gate_bias_init=GATE_BIAS_INIT,
        kl_weight=KL_WEIGHT,
        seed=SEED,
        device="cuda",
        layer_template="model.language_model.layers.{layer}",
    )
    t0 = time.time()
    adapters = train_corrective_spokes(hf_model, hf_tokenizer, training_data, cfg)
    train_seconds = time.time() - t0
    print(f"    trained in {train_seconds:.1f}s")

    state = export_spoke_state_dict(adapters)
    # Verify shape: w_up_fused should be [d_model, 40], w_down_fused [40, d_model].
    sample_layer = target_layers[0]
    w_up = state[f"{sample_layer}.w_up_fused.weight"]
    assert w_up.shape[1] == FUSED_RANK, f"expected fused={FUSED_RANK}, got {w_up.shape}"
    return state


# ---------------------------------------------------------------------------
# Packing (no truncation — native rank already matches)
# ---------------------------------------------------------------------------


def pad_to_deploy_slot(tensor_40: torch.Tensor, deploy: int = DEPLOY_FUSED_RANK) -> torch.Tensor:
    """Embed a rank-40 tensor at slots [0, 40) of a rank-`deploy` tensor, zeros elsewhere.

    Handles both w_up [d_model, 40] -> [d_model, deploy] and w_down
    [40, d_model] -> [deploy, d_model].
    """
    if tensor_40.ndim != 2:
        raise ValueError(f"expected 2D tensor, got shape {tensor_40.shape}")
    if tensor_40.shape[0] == FUSED_RANK:
        out = torch.zeros(deploy, tensor_40.shape[1], dtype=torch.float32)
        out[:FUSED_RANK, :] = tensor_40
        return out
    if tensor_40.shape[1] == FUSED_RANK:
        out = torch.zeros(tensor_40.shape[0], deploy, dtype=torch.float32)
        out[:, :FUSED_RANK] = tensor_40
        return out
    raise ValueError(f"tensor shape {tensor_40.shape} has no FUSED_RANK={FUSED_RANK} axis")


def pack_block_diagonal_native(
    per_layer_entries: dict[int, list[tuple[int, dict[str, torch.Tensor]]]],
    slot_per: int = FUSED_RANK,
    deploy: int = DEPLOY_FUSED_RANK,
) -> tuple[dict[int, dict[str, torch.Tensor]], dict[int, dict]]:
    """Block-pack native rank-40 adapters into deploy-sized fused tensors.

    Each adapter gets its own contiguous slot range [i*slot_per, (i+1)*slot_per)
    in the 256-slot deployed fused adapter. No truncation; no importance
    ranking. Each adapter's norm_weight is folded into its 40 w_down rows.
    """
    merged: dict[int, dict[str, torch.Tensor]] = {}
    meta_by_layer: dict[int, dict] = {}
    for layer_idx, entries in per_layer_entries.items():
        k = len(entries)
        if k * slot_per > deploy:
            raise ValueError(
                f"L{layer_idx} has k={k} contributors; k*{slot_per}={k * slot_per} "
                f"exceeds deploy fused_rank={deploy}"
            )
        first = entries[0][1]
        d_model = first["w_up"].shape[0]

        fused_up = torch.zeros(d_model, deploy, dtype=torch.float32)
        fused_down = torch.zeros(deploy, d_model, dtype=torch.float32)
        defect_slots: dict[str, list[int]] = {}

        for i, (defect_idx, e) in enumerate(entries):
            w_up = e["w_up"]       # [d_model, 40]
            w_down = e["w_down"]   # [40, d_model]
            norm_weight = e["norm"]  # [d_model]
            w_down_folded = w_down * norm_weight.unsqueeze(0)

            slot_start = i * slot_per
            slot_end = slot_start + slot_per
            fused_up[:, slot_start:slot_end] = w_up
            fused_down[slot_start:slot_end, :] = w_down_folded
            defect_slots[str(defect_idx)] = [slot_start, slot_end]

        merged[layer_idx] = {
            "w_up": fused_up,
            "w_down": fused_down,
            "norm": torch.ones(d_model, dtype=torch.float32),
        }
        meta_by_layer[layer_idx] = {
            "k": k,
            "slot_per": slot_per,
            "slots_used": k * slot_per,
            "slots_padded": deploy - k * slot_per,
            "defect_slots": defect_slots,
        }
    return merged, meta_by_layer


def push_map(daemon, tensor_map: dict[int, dict[str, torch.Tensor]]) -> dict:
    from crispr_lm.splice.editor import SpliceEditor

    editor = SpliceEditor(daemon.url)
    t0 = time.time()
    n_tensors = 0
    layers = sorted(tensor_map.keys())
    for layer_idx in layers:
        tensors = tensor_map[layer_idx]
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
        "union_layers": layers,
        "gate_biases": gate_biases,
    }


def build_single_defect_push_map(
    state_rank40: dict[str, torch.Tensor],
    target_layers: list[int],
) -> dict[int, dict[str, torch.Tensor]]:
    """Wrap a single adapter's rank-40 tensors as a deploy-sized push map.

    Uses pack_block_diagonal_native with k=1, which zero-pads the 40-slot
    adapter into the 256-slot deploy tensor and folds norm.
    """
    entries_by_layer: dict[int, list[tuple[int, dict[str, torch.Tensor]]]] = {}
    for layer_idx in target_layers:
        entry = {
            "w_up": state_rank40[f"{layer_idx}.w_up_fused.weight"],
            "w_down": state_rank40[f"{layer_idx}.w_down_fused.weight"],
            "norm": state_rank40[f"{layer_idx}.norm.weight"],
        }
        entries_by_layer[layer_idx] = [(0, entry)]
    merged, _ = pack_block_diagonal_native(entries_by_layer)
    return merged


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> dict:
    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]
    selected = [(i, defects_all[i - 1]) for i in SELECTED_DEFECT_INDICES]

    print(f"[exp029a] retraining {len(selected)} defects at spoke_rank={SPOKE_RANK} "
          f"(fused={FUSED_RANK})")
    for i, d in selected:
        print(f"  [{i:2d}] expected={d['expected']!r}  wrong={d.get('wrong','')!r}  "
              f"layers={TARGET_LAYERS_BY_DEFECT[i]}")

    # Phase 1: daemon stop, HF load, train all 7 at rank-40.
    print("\n[phase 1] stopping daemon, loading HF base")
    daemon_stop()

    rank40_states: dict[int, dict[str, torch.Tensor]] = {}
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    hf_model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL,
        dtype=torch.float16,
        device_map="cuda",
    )
    try:
        for i, d in selected:
            print(f"\n  [{i:2d}] training {d['prompt'][:60]!r}")
            state = train_one_defect(
                hf_model, hf_tokenizer, d, TARGET_LAYERS_BY_DEFECT[i]
            )
            # Persist each rank-40 checkpoint.
            ckpt_path = RESULTS_DIR / f"ckpt_rank40_defect_{i:02d}.pt"
            torch.save(
                {
                    "spoke_config": {"num_spokes": N_SPOKES, "spoke_rank": SPOKE_RANK},
                    "spoke_state_dict": state,
                    "target_layers": TARGET_LAYERS_BY_DEFECT[i],
                },
                ckpt_path,
            )
            rank40_states[i] = state
            print(f"    saved -> {ckpt_path.name}")
    finally:
        del hf_model, hf_tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    print("\n[phase 1] restarting daemon")
    daemon_start()

    # Phase 2: per-defect single-defect fix rate at rank-40.
    print("\n[phase 2] single-defect rank-40 verify (daemon restart per defect)")
    from crispr_lm.pipeline import Daemon

    single_defect_records = []
    n_single_fixed = 0
    for i, d in selected:
        daemon_restart()
        daemon = Daemon(DAEMON_URL)

        pre = probe_defect(d)
        pre_reg_n, _pre_reg = probe_regression()

        push_map_single = build_single_defect_push_map(
            rank40_states[i], TARGET_LAYERS_BY_DEFECT[i]
        )
        push_stats = push_map(daemon, push_map_single)

        post = probe_defect(d)
        post_reg_n, post_reg_rows = probe_regression()
        fixed = post["class"] == "correct"
        if fixed:
            n_single_fixed += 1
        marker = "C" if fixed else "-"
        print(f"  {marker} [{i:2d}] pre={pre['class']:7s} post={post['class']:7s} "
              f"reg={post_reg_n}/4  out={post['final'][:60]!r}")
        single_defect_records.append({
            "defect_index": i,
            "pre": pre,
            "post": post,
            "pre_reg_ok": pre_reg_n,
            "post_reg_ok": post_reg_n,
            "post_reg_details": post_reg_rows,
            "target_layers": TARGET_LAYERS_BY_DEFECT[i],
            "push_stats": push_stats,
        })

    print(f"\n  single-defect rank-40 fix rate: {n_single_fixed}/{len(selected)}")

    # Phase 3: full 7-way pack at rank-40, one push, verify all.
    print("\n[phase 3] full 7-way pack at rank-40 (daemon restart once)")
    daemon_restart()
    daemon = Daemon(DAEMON_URL)

    # Build per-layer entries for all 7 defects.
    per_layer_entries: dict[int, list[tuple[int, dict[str, torch.Tensor]]]] = {}
    for i, _d in selected:
        state = rank40_states[i]
        for layer_idx in TARGET_LAYERS_BY_DEFECT[i]:
            entry = {
                "w_up": state[f"{layer_idx}.w_up_fused.weight"],
                "w_down": state[f"{layer_idx}.w_down_fused.weight"],
                "norm": state[f"{layer_idx}.norm.weight"],
            }
            per_layer_entries.setdefault(layer_idx, []).append((i, entry))

    # Pre-push baselines.
    print("[phase 3] pre-push baselines")
    pack_pre = []
    for i, d in selected:
        p = probe_defect(d)
        pack_pre.append({"defect_index": i, **p})
    pack_pre_reg_n, pack_pre_reg_rows = probe_regression()
    print(f"  regression: {pack_pre_reg_n}/4")

    merged, meta_by_layer = pack_block_diagonal_native(per_layer_entries)
    for layer_idx in sorted(meta_by_layer.keys()):
        m = meta_by_layer[layer_idx]
        print(f"  L{layer_idx:2d}  k={m['k']}  slot_per={m['slot_per']}  "
              f"slots_used={m['slots_used']}/{DEPLOY_FUSED_RANK}")

    pack_push_stats = push_map(daemon, merged)
    print(f"  pushed {pack_push_stats['n_tensors']} F32 tensors "
          f"in {pack_push_stats['push_seconds']:.2f}s")

    # Post-pack probes.
    print("[phase 3] post-pack probes")
    pack_post = []
    n_pack_fixed = 0
    for i, d in selected:
        p = probe_defect(d)
        marker = "C" if p["class"] == "correct" else "-"
        print(f"  {marker} [{i:2d}] {p['class']:7s}  {p['final'][:70]!r}")
        if p["class"] == "correct":
            n_pack_fixed += 1
        pack_post.append({"defect_index": i, **p})
    pack_post_reg_n, pack_post_reg_rows = probe_regression()
    print(f"  pack fixed: {n_pack_fixed}/{len(selected)}")
    print(f"  pack regression: {pack_post_reg_n}/4")

    # Verdict.
    if n_pack_fixed >= 6 and pack_post_reg_n >= 3:
        verdict = "CONFIRMED_STRONG"
    elif n_pack_fixed >= 5 and pack_post_reg_n >= 3:
        verdict = "CONFIRMED"
    elif n_pack_fixed == 4:
        verdict = "MATCH_WITH_TRUNCATION"
    elif n_pack_fixed < 4 or n_single_fixed < 5:
        verdict = "REFUTED"
    else:
        verdict = "INCONCLUSIVE"

    summary = {
        "experiment": "EXP-029a",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "spoke_rank": SPOKE_RANK,
            "n_spokes": N_SPOKES,
            "fused_rank": FUSED_RANK,
            "deploy_fused_rank": DEPLOY_FUSED_RANK,
            "n_steps": N_STEPS,
            "lr": LR,
            "kl_weight": KL_WEIGHT,
            "gate_bias_init": GATE_BIAS_INIT,
            "gate_bias_at_push": GATE_BIAS,
            "seed": SEED,
        },
        "selected_defect_indices": SELECTED_DEFECT_INDICES,
        "target_layers_by_defect": {str(k): v for k, v in TARGET_LAYERS_BY_DEFECT.items()},
        "single_defect_records": single_defect_records,
        "n_single_fixed": n_single_fixed,
        "n_total": len(selected),
        "pack": {
            "meta_by_layer": {str(k): v for k, v in meta_by_layer.items()},
            "push_stats": pack_push_stats,
            "pre_push_defect_probes": pack_pre,
            "pre_push_regression_ok": pack_pre_reg_n,
            "pre_push_regression_details": pack_pre_reg_rows,
            "post_push_defect_probes": pack_post,
            "post_push_regression_ok": pack_post_reg_n,
            "post_push_regression_details": pack_post_reg_rows,
            "n_fixed": n_pack_fixed,
        },
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp029a_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY")
    print(f"  single-defect rank-40:  {n_single_fixed}/{len(selected)} fixed")
    print(f"  7-way pack rank-40:     {n_pack_fixed}/{len(selected)} fixed  "
          f"reg {pack_post_reg_n}/4")
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")
    return summary


if __name__ == "__main__":
    main()
