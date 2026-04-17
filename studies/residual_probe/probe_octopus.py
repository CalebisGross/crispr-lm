"""Residual-stream probe: does the trained spoke actually modify internal state?

NOT a sweep. A single diagnostic that answers three concrete questions for
one defect (octopus_hearts, the cleanest case: HF P(" three") = 0.98 at
late layers, training ce=0.39, EXP-011/012/013/014 all 0-fix on the current
dev target):

  Q1. Does the trained spoke actually change the residual stream on HF
      at the target layers? (If no, training is broken.)
  Q2. Do those residual changes propagate to the output logits? (If the
      spoke changes hidden states but logits don't move, late layers are
      overriding the correction -- that's a mechanism, not a knob issue.)
  Q3. Does the HF model with spokes actually *generate* " three"? (If
      PyTorch-HF doesn't generate the fix even locally, the deployment
      substrate is not the bottleneck at all.)

Runs only on HF (no daemon). Inference-only: no token budget issues with
thinking mode because we capture hidden states, not generate long text.

Usage:
    systemctl --user stop mnemonic  # free VRAM
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.residual_probe.probe_octopus
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F  # noqa: N812
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.diagnosis.logit_lens import _find_final_norm, _find_unembed, _first_token_id
from crispr_lm.edits.spoke_finetune import (
    SpokeTrainConfig,
    install_spoke_hooks,
    train_corrective_spokes,
)

HF_MODEL = "google/gemma-4-E2B-it"
LAYER_TEMPLATE = "model.language_model.layers.{layer}"
DEVICE = "cuda"
OUT_DIR = Path(__file__).parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Defect spec — matches EXP-011's octopus entry (the cleanest "quant-dead" case).
PROMPT = "How many hearts does an octopus have? Answer with just the number."
EXPECTED = "three"
WRONG = "one"
TARGET_LAYERS = [24, 25, 26, 32, 34]  # from EXP-011 logit lens result


def build_chat_prompt(tokenizer) -> str:
    """Use the pipeline's chat format to match training-time prompt."""
    messages = [{"role": "user", "content": PROMPT + " Answer with just the number."}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


@torch.no_grad()
def capture_residuals(model, tokenizer, prompt: str) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Forward pass with hidden states at each decoder layer captured."""
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    # hidden_states is a tuple of (embeddings, after_layer_0, after_layer_1, ..., after_layer_N-1)
    # We want the residual AFTER each decoder block (skip the embedding at index 0).
    residuals = [h[:, -1, :].clone() for h in out.hidden_states[1:]]  # final position only
    final_logits = out.logits[:, -1, :].clone()
    return residuals, final_logits


def decode_residual(residual: torch.Tensor, final_norm, unembed) -> torch.Tensor:
    """Logit-lens decode: residual -> final_norm -> unembed -> logits."""
    h = final_norm(residual)
    logits = unembed(h)
    return logits


def p_token(logits: torch.Tensor, token_id: int) -> float:
    return F.softmax(logits.float(), dim=-1)[0, token_id].item()


def main() -> None:
    print(f"Loading {HF_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=torch.float16, device_map=DEVICE)
    model.eval()

    # Resolve contrastive token IDs against the expected answer / wrong answer.
    correct_id, correct_str = _first_token_id(tokenizer, " " + EXPECTED)
    wrong_id, wrong_str = _first_token_id(tokenizer, " " + WRONG)
    digit_id, digit_str = _first_token_id(tokenizer, " 1")  # the form the model usually emits
    assert correct_id is not None, f"could not tokenize ' {EXPECTED}' as a single leading token"
    assert wrong_id is not None, f"could not tokenize ' {WRONG}' as a single leading token"
    assert digit_id is not None, "could not tokenize ' 1' as a single leading token"
    print(f"  correct token: {correct_str!r} (id={correct_id})")
    print(f"  wrong token:   {wrong_str!r} (id={wrong_id})")
    print(f"  digit-1 token: {digit_str!r} (id={digit_id})")

    prompt = build_chat_prompt(tokenizer)
    print(f"Chat prompt: {prompt[:160]!r} ...")

    final_norm = _find_final_norm(model)
    unembed = _find_unembed(model)

    # --- Forward pass 1: NO SPOKES ---
    print("\n[1/3] Forward pass without spokes ...")
    base_residuals, base_final_logits = capture_residuals(model, tokenizer, prompt)
    n_layers = len(base_residuals)
    print(f"  Captured {n_layers} residuals (d_model={base_residuals[0].shape[-1]})")
    pb_c = p_token(base_final_logits, correct_id)
    pb_w = p_token(base_final_logits, wrong_id)
    pb_d = p_token(base_final_logits, digit_id)
    print(f"  Base final P({correct_str!r}) = {pb_c:.4f}")
    print(f"  Base final P({wrong_str!r})   = {pb_w:.4f}")
    print(f"  Base final P({digit_str!r})   = {pb_d:.4f}")

    # --- Train corrective spokes ---
    print(f"\n[2/3] Training corrective spokes at layers {TARGET_LAYERS} ...")
    training_data = [{"prompt": PROMPT + " Answer with just the number.", "completion": EXPECTED}]
    cfg = SpokeTrainConfig(
        target_layers=TARGET_LAYERS,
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
    adapters = train_corrective_spokes(model, tokenizer, training_data, cfg)

    # --- Forward pass 2: WITH SPOKES installed ---
    print("\n[3/3] Forward pass with spokes installed ...")
    handles = install_spoke_hooks(model, adapters, LAYER_TEMPLATE)
    spoked_residuals, spoked_final_logits = capture_residuals(model, tokenizer, prompt)
    print(f"  Spoked P(correct={correct_str!r}) = {p_token(spoked_final_logits, correct_id):.4f}")
    print(f"  Spoked P(wrong={wrong_str!r})   = {p_token(spoked_final_logits, wrong_id):.4f}")
    print(f"  Spoked P(digit-1={digit_str!r})   = {p_token(spoked_final_logits, digit_id):.4f}")

    # --- Generate to verify HF output actually shifts ---
    print("\n[3b] Generating with spokes to check HF-level output ...")
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=5, do_sample=False)
    generated = tokenizer.decode(gen[0][inputs.input_ids.shape[-1] :], skip_special_tokens=False)
    print(f"  HF+spokes generation: {generated!r}")

    for h in handles:
        h.remove()

    # --- Per-layer diagnostics ---
    print("\n=== PER-LAYER RESIDUAL + LOGIT-LENS DIAGNOSTICS ===\n")
    header = (
        f"{'L':>3} | {'||Δh||':>8} | {'||h_base||':>10} | {'rel':>7} | "
        f"{'P_base(correct)':>15} | {'P_spoke(correct)':>16} | "
        f"{'P_base(wrong)':>13} | {'P_spoke(wrong)':>14}"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for idx, (h_b, h_s) in enumerate(zip(base_residuals, spoked_residuals)):
        diff = (h_s - h_b).float()
        diff_norm = diff.norm().item()
        base_norm = h_b.float().norm().item()
        rel = diff_norm / max(base_norm, 1e-9)

        logits_b = decode_residual(h_b, final_norm, unembed)
        logits_s = decode_residual(h_s, final_norm, unembed)
        pb_c = p_token(logits_b, correct_id)
        ps_c = p_token(logits_s, correct_id)
        pb_w = p_token(logits_b, wrong_id)
        ps_w = p_token(logits_s, wrong_id)

        tag = " <-" if idx in TARGET_LAYERS else ""
        print(
            f"{idx:3d} | {diff_norm:8.3f} | {base_norm:10.3f} | {rel:7.4f} | "
            f"{pb_c:15.4e} | {ps_c:16.4e} | {pb_w:13.4e} | {ps_w:14.4e}{tag}"
        )
        rows.append(
            {
                "layer": idx,
                "is_target": idx in TARGET_LAYERS,
                "diff_norm": diff_norm,
                "base_norm": base_norm,
                "rel_diff": rel,
                "p_base_correct": pb_c,
                "p_spoke_correct": ps_c,
                "p_base_wrong": pb_w,
                "p_spoke_wrong": ps_w,
                "p_base_digit_1": p_token(logits_b, digit_id),
                "p_spoke_digit_1": p_token(logits_s, digit_id),
            }
        )

    # --- Summary / interpretation ---
    print("\n=== SUMMARY ===")
    target_diff = [r["diff_norm"] for r in rows if r["is_target"]]
    nontarget_diff = [r["diff_norm"] for r in rows if not r["is_target"]]
    print(f"Mean ||Δh|| at target layers      : {sum(target_diff) / len(target_diff):.3f}")
    nontarget_mean = sum(nontarget_diff) / max(len(nontarget_diff), 1)
    print(f"Mean ||Δh|| at non-target layers  : {nontarget_mean:.3f}")

    final_p_shift = rows[-1]["p_spoke_correct"] - rows[-1]["p_base_correct"]
    max_target_p_shift = max(
        r["p_spoke_correct"] - r["p_base_correct"] for r in rows if r["is_target"]
    )
    print(f"P(correct) shift at FINAL layer    : {final_p_shift:+.4f}")
    print(f"Max P(correct) shift at TARGETS    : {max_target_p_shift:+.4f}")

    print("\nInterpretation:")
    if max(target_diff) < 0.1:
        print("  Q1 -> Spokes did NOT change residual stream meaningfully. Training is broken.")
    elif final_p_shift < 0.01 and max_target_p_shift > 0.05:
        print("  Q1 -> Spokes DO change residual at targets.")
        print("  Q2 -> But the shift is ABSORBED by later layers (late-layer override).")
        print("        This is a mechanism, not a knob. Spoke locator is misaligned with")
        print("        production's causally-determining layers.")
    elif final_p_shift > 0.1:
        print(
            "  Q1 -> Spokes change residual. Q2 -> Shift reaches the final logits. "
            "Training + locator are fine on HF."
        )
        print("  If HF then generates the correct answer, the 0/4 on the current dev")
        print("  target is a pure SUBSTRATE GAP (HF vs deployed model routing).")
    else:
        print("  Mixed signal. Inspect the table above.")

    # --- Save ---
    out_path = OUT_DIR / "probe_octopus.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "prompt": PROMPT,
                "chat_prompt": prompt,
                "expected": EXPECTED,
                "wrong": WRONG,
                "target_layers": TARGET_LAYERS,
                "correct_token_id": correct_id,
                "correct_token_str": correct_str,
                "wrong_token_id": wrong_id,
                "digit_token_id": digit_id,
                "base_final_p_correct": p_token(base_final_logits, correct_id),
                "base_final_p_wrong": p_token(base_final_logits, wrong_id),
                "base_final_p_digit_1": p_token(base_final_logits, digit_id),
                "spoked_final_p_correct": p_token(spoked_final_logits, correct_id),
                "spoked_final_p_wrong": p_token(spoked_final_logits, wrong_id),
                "spoked_final_p_digit_1": p_token(spoked_final_logits, digit_id),
                "hf_spoked_generation": generated,
                "per_layer": rows,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
