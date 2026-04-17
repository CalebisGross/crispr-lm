"""EXP-019: Residual probe extended to all 10 EXP-011 defects.

Generalizes studies/residual_probe/probe_octopus.py to the full defect
set. For each defect: train KL-penalized corrective spokes on HF at
the lens-selected layers; capture pre- and post-spoke residuals at
every decoder layer at the final input position; run greedy
generation with spokes installed; measure HF_WITH_SPOKES_CORRECT.

Tests the two remaining candidate mechanisms for EXP-011's fix ceiling:
    H_substrate: training produces transplantable spokes on HF for
        all defects; the F32->RQ4 deployment pipeline drops some.
    H_training:  training itself fails for some unfixable defects.

Pre-registered primary: HF-with-spokes greedy correct on >= 3/4
EXP-011-unfixed defects -> H_substrate supported. <= 2/4 supports
H_training.

Usage:
    systemctl --user stop mnemonic
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp019_residual_full.run_exp019 2>&1 | \\
        tee studies/exp019_residual_full/results/run.log
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.diagnosis.logit_lens import find_commitment_layers, logit_lens
from crispr_lm.edits.spoke_finetune import (
    SpokeTrainConfig,
    install_spoke_hooks,
    train_corrective_spokes,
)

HF_MODEL = "google/gemma-4-E2B-it"
LAYER_TEMPLATE = "model.language_model.layers.{layer}"
DEVICE = "cuda"
PROMPT_SUFFIX = " Answer with just the number."

HERE = Path(__file__).parent
DEFECTS_JSON = HERE.parent / "exp011_defect_sweep" / "defects.json"
EXP011_RESULTS_JSON = HERE.parent / "exp011_defect_sweep" / "results" / "exp011_sweep.json"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXP011_UNFIXED = {"france_time_zones", "octopus_hearts", "squid_hearts", "food_never_spoils"}
GENUINE_FIXES = {"scotland_national_animal", "polar_bear_skin", "smallest_bone"}


def _safe_leading_token(text: str) -> str:
    return text if text.startswith(" ") else " " + text


def _normalize(s: str) -> str:
    return s.strip().lower().lstrip("*").rstrip(".,;:!?*\"' ")


def _contains(haystack: str, needle: str) -> bool:
    return _normalize(needle) in _normalize(haystack)


def load_defects() -> list[dict]:
    with open(DEFECTS_JSON) as f:
        return json.load(f)["defects"]


def load_exp011_outcomes() -> dict[str, bool]:
    with open(EXP011_RESULTS_JSON) as f:
        data = json.load(f)
    return {entry["id"]: bool(entry["fixed"]) for entry in data["per_defect"]}


def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    messages = [{"role": "user", "content": f"{user_prompt}{PROMPT_SUFFIX}"}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"Q: {user_prompt}\nA: "


@torch.no_grad()
def capture_residuals(model, tokenizer, prompt: str):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    # hidden_states = (embedding, after_L0, ..., after_LN-1)
    residuals = [h[:, -1, :].clone() for h in out.hidden_states[1:]]
    final_logits = out.logits[:, -1, :].clone()
    return residuals, final_logits


@torch.no_grad()
def hf_greedy_generate(model, tokenizer, prompt: str, *, max_new_tokens: int = 5) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    gen = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    new_tokens = gen[0][inputs.input_ids.shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def _parse_final_loss(captured_stdout: str) -> float | None:
    """Parse the last 'step NN: loss=X.XXXX ...' line from captured stdout."""
    last = None
    for line in captured_stdout.splitlines():
        m = re.search(r"step\s+\d+:\s+loss=([0-9.]+)", line)
        if m:
            last = float(m.group(1))
    return last


def _build_training_data_local(prompt: str, expected: str) -> list[dict]:
    # Match crispr_lm.pipeline._build_training_data exactly.
    return [
        {"prompt": prompt + "\n", "completion": f"The answer is {expected}."},
        {"prompt": f"Q: {prompt}\nA: ", "completion": expected},
    ]


def pick_target_layers(model, tokenizer, defect: dict, chat_prompt: str, top_k: int = 5):
    correct_probe = _safe_leading_token(defect["expected"])
    wrong_probe = _safe_leading_token(defect["wrong"])
    lens = logit_lens(model, tokenizer, chat_prompt, [correct_probe, wrong_probe])
    try:
        layers = find_commitment_layers(lens, correct_probe, wrong_probe, top_k=top_k)
    except KeyError:
        layers = []
    return layers, lens


def per_defect(model, tokenizer, defect: dict) -> dict:
    t_all = time.time()
    chat_prompt = build_chat_prompt(tokenizer, defect["prompt"])

    # Base greedy (no spokes).
    t0 = time.time()
    base_out = hf_greedy_generate(model, tokenizer, chat_prompt, max_new_tokens=5)
    base_correct = _contains(base_out, defect["expected"])
    base_residuals, _ = capture_residuals(model, tokenizer, chat_prompt)
    pre_elapsed = time.time() - t0

    # Lens + layer selection.
    t0 = time.time()
    target_layers, _ = pick_target_layers(model, tokenizer, defect, chat_prompt, top_k=5)
    if not target_layers:
        target_layers = [26, 27, 30, 32, 33]  # fallback matching EXP-010
    lens_elapsed = time.time() - t0

    # Train spokes (capture stdout to parse final loss).
    t0 = time.time()
    training_data = _build_training_data_local(
        defect["prompt"].replace(PROMPT_SUFFIX, ""), defect["expected"]
    )
    cfg = SpokeTrainConfig(
        target_layers=target_layers,
        spoke_rank=64,
        n_spokes=4,
        lr=1e-4,
        n_steps=20,
        gate_bias_init=1.5,
        kl_weight=0.3,
        seed=42,
        device=DEVICE,
        layer_template=LAYER_TEMPLATE,
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        adapters = train_corrective_spokes(model, tokenizer, training_data, cfg)
    training_stdout = buf.getvalue()
    final_loss = _parse_final_loss(training_stdout)
    train_elapsed = time.time() - t0

    # Install spokes for post-training measurements.
    t0 = time.time()
    handles = install_spoke_hooks(model, adapters, LAYER_TEMPLATE)
    try:
        spoked_out = hf_greedy_generate(model, tokenizer, chat_prompt, max_new_tokens=5)
        spoked_correct = _contains(spoked_out, defect["expected"])
        spoked_residuals, _ = capture_residuals(model, tokenizer, chat_prompt)
    finally:
        for h in handles:
            h.remove()
    post_elapsed = time.time() - t0

    # Per-layer ||dh|| analysis.
    n_layers = len(base_residuals)
    layer_stats = []
    for idx in range(n_layers):
        diff = (spoked_residuals[idx] - base_residuals[idx]).float()
        dh = float(diff.norm().item())
        h_base = float(base_residuals[idx].float().norm().item())
        layer_stats.append(
            {
                "layer": idx,
                "is_target": idx in target_layers,
                "dh": dh,
                "h_base": h_base,
                "rel_dh": dh / max(h_base, 1e-9),
            }
        )

    target_dh = [s["dh"] for s in layer_stats if s["is_target"]]
    nontarget_dh = [s["dh"] for s in layer_stats if not s["is_target"]]
    mean_target_dh = sum(target_dh) / max(len(target_dh), 1)
    mean_nontarget_dh = sum(nontarget_dh) / max(len(nontarget_dh), 1)
    late_dh = [s["dh"] for s in layer_stats if s["layer"] >= max(target_layers) + 1]
    mean_late_dh = sum(late_dh) / max(len(late_dh), 1)

    return {
        "id": defect["id"],
        "category": defect["category"],
        "prompt": defect["prompt"],
        "expected": defect["expected"],
        "wrong": defect["wrong"],
        "chat_prompt": chat_prompt,
        "target_layers": target_layers,
        "hf_base_output": base_out,
        "hf_base_correct": base_correct,
        "hf_spoked_output": spoked_out,
        "hf_spoked_correct": spoked_correct,
        "final_training_loss": final_loss,
        "training_stdout": training_stdout,
        "mean_target_dh": mean_target_dh,
        "mean_nontarget_dh": mean_nontarget_dh,
        "mean_late_dh": mean_late_dh,
        "target_over_nontarget_ratio": mean_target_dh / max(mean_nontarget_dh, 1e-9),
        "layer_stats": layer_stats,
        "elapsed": {
            "pre_probe": pre_elapsed,
            "lens": lens_elapsed,
            "train": train_elapsed,
            "post_probe": post_elapsed,
            "total": time.time() - t_all,
        },
    }


def _median(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def summarize(rows: list[dict]) -> dict:
    unfixed_rows = [r for r in rows if r["id"] in EXP011_UNFIXED]
    fix_rows = [r for r in rows if r["id"] in GENUINE_FIXES]

    primary_num = sum(1 for r in unfixed_rows if r["hf_spoked_correct"])
    secondary_num = sum(1 for r in fix_rows if r["hf_spoked_correct"])

    ratios = [r["target_over_nontarget_ratio"] for r in rows]
    losses = [r["final_training_loss"] for r in rows if r["final_training_loss"] is not None]

    verdict = "INCONCLUSIVE"
    if primary_num >= 3:
        verdict = "H_SUBSTRATE_SUPPORTED"
    elif primary_num <= 2:
        verdict = "H_TRAINING_SUPPORTED"

    return {
        "primary_unfixed_hf_spoked_correct": primary_num,
        "primary_unfixed_total": len(unfixed_rows),
        "primary_threshold": 3,
        "primary_pass": primary_num >= 3,
        "secondary_genuine_fix_hf_spoked_correct": secondary_num,
        "secondary_genuine_fix_total": len(fix_rows),
        "secondary_threshold": 2,
        "secondary_pass": secondary_num >= 2,
        "tertiary_ratio_target_over_nontarget": {
            "median": _median(ratios),
            "min": min(ratios) if ratios else None,
            "max": max(ratios) if ratios else None,
        },
        "tertiary_pass": all(3.0 <= r <= 30.0 for r in ratios) if ratios else False,
        "quaternary_final_loss_distribution": {
            "median": _median(losses),
            "n_below_1": sum(1 for x in losses if x <= 1.0),
            "n_total": len(losses),
        },
        "quaternary_pass": sum(1 for x in losses if x <= 1.0) >= 8,
        "per_defect_unfixed": [
            {
                "id": r["id"],
                "hf_base_correct": r["hf_base_correct"],
                "hf_spoked_correct": r["hf_spoked_correct"],
                "hf_spoked_output": r["hf_spoked_output"],
                "final_loss": r["final_training_loss"],
            }
            for r in unfixed_rows
        ],
        "per_defect_fixes": [
            {
                "id": r["id"],
                "hf_base_correct": r["hf_base_correct"],
                "hf_spoked_correct": r["hf_spoked_correct"],
                "hf_spoked_output": r["hf_spoked_output"],
                "final_loss": r["final_training_loss"],
            }
            for r in fix_rows
        ],
        "verdict": verdict,
    }


def main() -> None:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

    defects = load_defects()
    exp011 = load_exp011_outcomes()
    print(f"Loaded {len(defects)} defects. EXP-011 fix rate {sum(exp011.values())}/{len(exp011)}.")
    print(f"EXP-011 unfixed (primary): {sorted(EXP011_UNFIXED)}")
    print(f"Genuine fixes (positive control): {sorted(GENUINE_FIXES)}")

    print(f"\nLoading {HF_MODEL} ...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=torch.float16, device_map=DEVICE)
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s")

    rows: list[dict] = []
    for i, defect in enumerate(defects):
        print(
            f"\n[{i + 1}/{len(defects)}] {defect['id']} "
            f"(expected={defect['expected']!r}, wrong={defect['wrong']!r})"
        )
        sys.stdout.flush()
        r = per_defect(model, tokenizer, defect)
        print(
            f"  targets={r['target_layers']}  base={r['hf_base_output']!r} "
            f"(correct={r['hf_base_correct']})"
        )
        print(
            f"  spoked={r['hf_spoked_output']!r} "
            f"(correct={r['hf_spoked_correct']})  "
            f"loss={r['final_training_loss']}  "
            f"target/non ||dh||={r['target_over_nontarget_ratio']:.2f}x"
        )
        rows.append(r)

    summary = summarize(rows)
    _ = exp011  # kept for parity with EXP-011 outcomes; not used in primary score
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out_json = OUT_DIR / "exp019.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "model": HF_MODEL,
                "summary": summary,
                "per_defect": rows,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
