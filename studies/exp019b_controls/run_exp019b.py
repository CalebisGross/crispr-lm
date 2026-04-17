"""EXP-019b: Methodology controls for the substrate inversion.

Three simultaneous fixes vs EXP-019 (none tuned post-hoc):
    1. Chat-template system prompt: "<|think|>\\nAnswer concisely."
       matching EXP-011 SYSTEM_THINK.
    2. Eval prompt: raw defect prompt from defects.json. No extra
       " Answer with just the number." suffix for non-numeric
       defects (numeric ones already carry it in defects.json).
    3. Training examples: single example per defect,
       `[{"prompt": defect_prompt, "completion": expected}]`.

If the EXP-019 inversion persists, it's defensible. If it collapses
under these controls, it was protocol artifact.

Usage:
    systemctl --user stop mnemonic
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp019b_controls.run_exp019b 2>&1 | \\
        tee studies/exp019b_controls/results/run.log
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
SYSTEM_THINK = "<|think|>\nAnswer concisely."
MAX_NEW_TOKENS = 400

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


def build_chat_prompt(tokenizer, raw_prompt: str) -> str:
    """Chat template with SYSTEM_THINK system + raw user prompt (no suffix)."""
    messages = [
        {"role": "system", "content": SYSTEM_THINK},
        {"role": "user", "content": raw_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback if system role unsupported: prepend system to user.
        messages = [{"role": "user", "content": f"{SYSTEM_THINK}\n\n{raw_prompt}"}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def build_lens_prompt(tokenizer, raw_prompt: str) -> str:
    """Lens layer-selection prompt: match EXP-011 step_localize_with_lens
    which uses chat template + user-only (no system thinking)."""
    messages = [{"role": "user", "content": raw_prompt}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"Q: {raw_prompt}\nA: "


@torch.no_grad()
def hf_greedy_generate(
    model, tokenizer, prompt: str, *, max_new_tokens: int = MAX_NEW_TOKENS
) -> str:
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
    last = None
    for line in captured_stdout.splitlines():
        m = re.search(r"step\s+\d+:\s+loss=([0-9.]+)", line)
        if m:
            last = float(m.group(1))
    return last


def pick_target_layers(model, tokenizer, defect: dict, top_k: int = 5):
    correct_probe = _safe_leading_token(defect["expected"])
    wrong_probe = _safe_leading_token(defect["wrong"])
    lens_prompt = build_lens_prompt(tokenizer, defect["prompt"])
    lens = logit_lens(model, tokenizer, lens_prompt, [correct_probe, wrong_probe])
    try:
        layers = find_commitment_layers(lens, correct_probe, wrong_probe, top_k=top_k)
    except KeyError:
        layers = []
    return layers


def per_defect(model, tokenizer, defect: dict) -> dict:
    t_all = time.time()
    chat_prompt = build_chat_prompt(tokenizer, defect["prompt"])

    t0 = time.time()
    base_out = hf_greedy_generate(model, tokenizer, chat_prompt)
    base_correct = _contains(base_out, defect["expected"])
    pre_elapsed = time.time() - t0

    t0 = time.time()
    target_layers = pick_target_layers(model, tokenizer, defect, top_k=5)
    if not target_layers:
        target_layers = [26, 27, 30, 32, 33]
    lens_elapsed = time.time() - t0

    # Single-example training data (matches probe_octopus.py).
    t0 = time.time()
    training_data = [{"prompt": defect["prompt"], "completion": defect["expected"]}]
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

    t0 = time.time()
    handles = install_spoke_hooks(model, adapters, LAYER_TEMPLATE)
    try:
        spoked_out = hf_greedy_generate(model, tokenizer, chat_prompt)
        spoked_correct = _contains(spoked_out, defect["expected"])
    finally:
        for h in handles:
            h.remove()
    post_elapsed = time.time() - t0

    return {
        "id": defect["id"],
        "category": defect["category"],
        "raw_prompt": defect["prompt"],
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


def summarize(rows: list[dict], exp011_outcomes: dict[str, bool]) -> dict:
    unfixed_rows = [r for r in rows if r["id"] in EXP011_UNFIXED]
    fix_rows = [r for r in rows if r["id"] in GENUINE_FIXES]

    hf_fixed_ids = [r["id"] for r in rows if r["hf_spoked_correct"]]
    hf_nontrivial_fixes = [
        r["id"] for r in rows if r["hf_spoked_correct"] and not r["hf_base_correct"]
    ]
    exp011_fixed_ids = [k for k, v in exp011_outcomes.items() if v]
    overlap = set(hf_nontrivial_fixes) & set(exp011_fixed_ids)

    inversion_survives = len(hf_nontrivial_fixes) <= 3 and not {
        "scotland_national_animal",
        "polar_bear_skin",
        "smallest_bone",
    }.issubset(set(hf_nontrivial_fixes))

    losses = [r["final_training_loss"] for r in rows if r["final_training_loss"] is not None]
    octopus_loss = next(
        (r["final_training_loss"] for r in rows if r["id"] == "octopus_hearts"), None
    )

    return {
        "primary_hf_spoked_nontrivial_fixes": hf_nontrivial_fixes,
        "primary_hf_spoked_all_correct": hf_fixed_ids,
        "primary_hf_spoked_nontrivial_count": len(hf_nontrivial_fixes),
        "primary_threshold_max": 3,
        "primary_inversion_survives": inversion_survives,
        "primary_overlap_with_exp011_fixed": sorted(overlap),
        "secondary_n_loss_below_1": sum(1 for x in losses if x <= 1.0),
        "secondary_threshold": 5,
        "secondary_pass": sum(1 for x in losses if x <= 1.0) >= 5,
        "tertiary_octopus_loss": octopus_loss,
        "tertiary_threshold": 0.5,
        "tertiary_pass": (octopus_loss is not None) and (octopus_loss <= 0.5),
        "quaternary_thinking_rescue": [
            r["id"]
            for r in rows
            if r["id"] in {"scotland_national_animal", "polar_bear_skin"} and r["hf_spoked_correct"]
        ],
        "quaternary_pass": any(
            r["hf_spoked_correct"]
            for r in rows
            if r["id"] in {"scotland_national_animal", "polar_bear_skin"}
        ),
        "loss_distribution": {
            "median": _median(losses),
            "min": min(losses) if losses else None,
            "max": max(losses) if losses else None,
            "n_below_1": sum(1 for x in losses if x <= 1.0),
            "n_total": len(losses),
        },
        "per_defect_unfixed": [
            {
                "id": r["id"],
                "hf_base_correct": r["hf_base_correct"],
                "hf_spoked_correct": r["hf_spoked_correct"],
                "final_loss": r["final_training_loss"],
            }
            for r in unfixed_rows
        ],
        "per_defect_fixes": [
            {
                "id": r["id"],
                "hf_base_correct": r["hf_base_correct"],
                "hf_spoked_correct": r["hf_spoked_correct"],
                "final_loss": r["final_training_loss"],
            }
            for r in fix_rows
        ],
    }


def main() -> None:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

    defects = load_defects()
    exp011 = load_exp011_outcomes()
    print(f"Loaded {len(defects)} defects. EXP-011 fix rate {sum(exp011.values())}/{len(exp011)}.")

    print(f"\nLoading {HF_MODEL} ...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=torch.float16, device_map=DEVICE)
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s")

    rows: list[dict] = []
    for i, defect in enumerate(defects):
        print(f"\n[{i + 1}/{len(defects)}] {defect['id']} (expected={defect['expected']!r})")
        sys.stdout.flush()
        r = per_defect(model, tokenizer, defect)
        print(
            f"  targets={r['target_layers']}  "
            f"base_correct={r['hf_base_correct']}  "
            f"spoked_correct={r['hf_spoked_correct']}  "
            f"loss={r['final_training_loss']}  "
            f"elapsed={r['elapsed']['total']:.1f}s"
        )
        rows.append(r)

    summary = summarize(rows, exp011)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out_json = OUT_DIR / "exp019b.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "model": HF_MODEL,
                "system_prompt": SYSTEM_THINK,
                "max_new_tokens": MAX_NEW_TOKENS,
                "training_examples_per_defect": 1,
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
