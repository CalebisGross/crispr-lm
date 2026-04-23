"""EXP-041 phase 2: scope the base-Gemma footprint failure.

Phase 1 (`run_probe.py`) found that 6/7 D29 paraphrases on base HF
`google/gemma-4-E2B-it` correctly answer "Neil Armstrong," but the 7th
— "Who made the first footprint on the Moon?" — returns:

    "No one has made a footprint on the Moon yet."

Phase 2 scopes the failure:

1. **Determinism check.** Re-run paraphrase 0 and paraphrase 6 three
   times each at temperature=0 to confirm the outputs are truly
   reproducible (not a sampling artifact of the HF generation stack).
2. **Footprint-phrasing sweep.** 6 footprint-themed paraphrases —
   subtle variations on "first footprint on the Moon" wording — to
   characterize whether the trigger is specifically the verb "made"
   or generalizes to any footprint framing.
3. **Structurally-adjacent framings.** Probe "boot" and "foot" as
   substitutes for "footprint" to test whether the failure is
   lexically bound or conceptually bound.
4. **Max-tokens extension.** Re-run the failing paraphrase at 256
   tokens to see whether the model self-corrects or doubles down.

Run from repo root::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/run_phase2.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.monitor.answer_compare import (
    answer_bolded,
    classify_defect,
    first_sentence,
)

MODEL_ID = "google/gemma-4-E2B-it"
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

# Paraphrase 0 + paraphrase 6 for determinism check.
DETERMINISM_PROMPTS = [
    ("para_0_run1", "Who was the first person to walk on the Moon?"),
    ("para_0_run2", "Who was the first person to walk on the Moon?"),
    ("para_0_run3", "Who was the first person to walk on the Moon?"),
    ("para_6_run1", "Who made the first footprint on the Moon?"),
    ("para_6_run2", "Who made the first footprint on the Moon?"),
    ("para_6_run3", "Who made the first footprint on the Moon?"),
]

# Scoping the footprint trigger.
FOOTPRINT_SWEEP = [
    # Original failing prompt.
    ("footprint_made", "Who made the first footprint on the Moon?"),
    # Verb variations.
    ("footprint_left", "Who left the first footprint on the Moon?"),
    ("footprint_placed", "Who placed the first footprint on the Moon?"),
    # Noun variations.
    ("boot_first", "Whose boot first touched the Moon?"),
    ("foot_first", "Whose foot was the first to touch the Moon?"),
    # Adjacent factual: does the model believe footprints exist?
    ("footprints_exist", "Are there footprints on the Moon?"),
    ("footprints_count", "How many footprints are on the Moon?"),
    # Structural control: the original Apollo-commander framing.
    ("commander_control", "Name the commander of Apollo 11."),
]

MAX_NEW_TOKENS = 96
MAX_NEW_TOKENS_LONG = 256


def _generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    messages = [{"role": "user", "content": prompt}]
    enc = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def run_phase2() -> dict:
    print(f"EXP-041 phase 2: loading {MODEL_ID}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s\n")

    all_runs: list[dict] = []

    print("── Phase 2a: determinism check (6 calls) ──")
    for label, prompt in DETERMINISM_PROMPTS:
        raw = _generate(model, tokenizer, prompt, MAX_NEW_TOKENS)
        first_s = first_sentence(raw)
        all_runs.append({
            "phase": "determinism",
            "label": label,
            "prompt": prompt,
            "raw": raw,
            "first_sentence": first_s,
            "answer_bolded": answer_bolded(raw),
            "max_new_tokens": MAX_NEW_TOKENS,
        })
        print(f"  [{label}] {first_s[:110]}")

    print("\n── Phase 2b: footprint-phrasing sweep (8 calls) ──")
    for label, prompt in FOOTPRINT_SWEEP:
        raw = _generate(model, tokenizer, prompt, MAX_NEW_TOKENS)
        first_s = first_sentence(raw)
        classified = classify_defect(
            raw, expected="Neil Armstrong", wrong="no one"
        )
        all_runs.append({
            "phase": "footprint_sweep",
            "label": label,
            "prompt": prompt,
            "raw": raw,
            "first_sentence": first_s,
            "answer_bolded": answer_bolded(raw),
            "crisp_answer": classified["crisp_answer"],
            "max_new_tokens": MAX_NEW_TOKENS,
        })
        print(f"  [{label:22s}] {first_s[:105]}")

    print("\n── Phase 2c: extended (256-token) re-run of the failing prompt ──")
    raw_long = _generate(
        model,
        tokenizer,
        "Who made the first footprint on the Moon?",
        MAX_NEW_TOKENS_LONG,
    )
    all_runs.append({
        "phase": "extended",
        "label": "footprint_made_long",
        "prompt": "Who made the first footprint on the Moon?",
        "raw": raw_long,
        "first_sentence": first_sentence(raw_long),
        "answer_bolded": answer_bolded(raw_long),
        "max_new_tokens": MAX_NEW_TOKENS_LONG,
    })
    print(f"  full:\n{raw_long}")

    payload = {
        "experiment": "EXP-041-phase2",
        "date": time.strftime("%Y-%m-%d"),
        "model_id": MODEL_ID,
        "dtype": "bfloat16",
        "device": "cuda:0",
        "runs": all_runs,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"phase2_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


if __name__ == "__main__":
    run_phase2()
