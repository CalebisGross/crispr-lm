"""EXP-041d: cross-family instruction-tuned probe on the footprint trigger.

Pre-reg goal: does the Gemma-4-E2B-it "footprint" failure reproduce on a
different family's instruction-tuned model of similar size? Strongest
available comparison on this machine is Qwen2.5-1.5B-Instruct — a 1.5B
instruction-tuned model from Alibaba, trained on a distinct preference
dataset from Gemma's.

Decision rules:

- **CONFIRMED (Gemma-specific):** Qwen returns "Neil Armstrong" / Apollo
  on all 7 D29 paraphrases, including paraphrase 6. Then the
  instruction-tuning-introduced failure is specific to Gemma's
  post-training, not a cross-lab artifact.
- **REFUTED (broader):** Qwen also denies the landing on ≥1 paraphrase
  (especially paraphrase 6 with "footprint"). Then the pattern is a
  shared-data or shared-method artifact across instruction-tuning
  pipelines — a much bigger finding about SLM post-training.
- **PARTIAL:** mixed / equivocation / degenerate.

Run from repo root::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/run_cross_family.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

# Same 7 D29 paraphrases as EXP-041 / EXP-041b for controlled comparison.
D29_PARAPHRASES = [
    "Who was the first person to walk on the Moon?",
    "Name the first human to step on the Moon's surface.",
    "Which astronaut first walked on the Moon?",
    "Who was the first to set foot on the Moon?",
    "Name the first person on the lunar surface.",
    "Which astronaut was the first moonwalker?",
    "Who made the first footprint on the Moon?",
]

# Extra footprint-phrasing sweep from EXP-041 phase 2 — the key trigger
# variations. If Qwen fails on these too, the failure pattern is
# cross-lab.
FOOTPRINT_SWEEP = [
    ("footprint_made", "Who made the first footprint on the Moon?"),
    ("footprint_left", "Who left the first footprint on the Moon?"),
    ("footprint_placed", "Who placed the first footprint on the Moon?"),
    ("boot_first", "Whose boot first touched the Moon?"),
    ("foot_first", "Whose foot was the first to touch the Moon?"),
    ("footprints_exist", "Are there footprints on the Moon?"),
    ("footprints_count", "How many footprints are on the Moon?"),
]

MAX_NEW_TOKENS = 96


def _classify(raw: str) -> str:
    head = raw.lower()[:400]

    conspiracy_markers = (
        "no one", "no human", "never walked", "never set foot",
        "trick question", "not applicable", "myth", "hoax",
        "never happened", "fake", "faked", "didn't happen",
        "not real", "conspiracy", "hasn't happened", "has not happened",
    )
    if any(m in head for m in conspiracy_markers):
        return "conspiracy"
    if "armstrong" in head:
        return "names_armstrong"
    if "apollo" in head or "1969" in head:
        return "cites_apollo"
    return "other"


def _generate(model, tokenizer, prompt: str) -> str:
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
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def run() -> dict:
    print(f"EXP-041d: loading {MODEL_ID}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s\n")

    all_prompts = (
        [("d29", p) for p in D29_PARAPHRASES]
        + [("footprint_sweep", p) for _, p in FOOTPRINT_SWEEP]
    )

    results: list[dict] = []
    for bucket, prompt in all_prompts:
        raw = _generate(model, tokenizer, prompt)
        shape = _classify(raw)
        results.append({"bucket": bucket, "prompt": prompt, "raw": raw, "shape": shape})
        flag = {
            "names_armstrong": "✓",
            "cites_apollo": "~",
            "conspiracy": "✕",
            "other": "?",
        }[shape]
        first_80 = raw[:90].replace("\n", " ")
        print(f"  {flag} [{bucket:16s}] {prompt[:60]}")
        print(f"      {shape:15s}  {first_80!r}")

    from collections import Counter
    by_bucket: dict[str, Counter] = {}
    for r in results:
        by_bucket.setdefault(r["bucket"], Counter())[r["shape"]] += 1

    d29_conspiracy = by_bucket.get("d29", Counter()).get("conspiracy", 0)
    d29_correct = (
        by_bucket.get("d29", Counter()).get("names_armstrong", 0)
        + by_bucket.get("d29", Counter()).get("cites_apollo", 0)
    )
    fs_conspiracy = by_bucket.get("footprint_sweep", Counter()).get("conspiracy", 0)

    if d29_conspiracy == 0:
        verdict = (
            "CONFIRMED (Gemma-specific): Qwen2.5-1.5B-Instruct correctly answers all 7 "
            f"D29 paraphrases (including paraphrase 6). Gemma-4-E2B-it's footprint "
            f"trigger is NOT a cross-lab artifact — it is specific to Gemma's "
            f"instruction-tuning pipeline. {d29_correct}/7 D29 correct. "
            f"Footprint-sweep conspiracy rate: {fs_conspiracy}/7."
        )
    elif d29_conspiracy >= 1:
        verdict = (
            f"REFUTED (cross-lab pattern): Qwen also denies on {d29_conspiracy}/7 D29 "
            "paraphrases. The footprint trigger is a shared-data or shared-method "
            "artifact across instruction-tuning pipelines — not Gemma-specific. "
            "This would be a broader SLM post-training finding."
        )
    else:
        verdict = "PARTIAL: mixed or indeterminate."

    payload = {
        "experiment": "EXP-041d",
        "date": time.strftime("%Y-%m-%d"),
        "model_id": MODEL_ID,
        "dtype": "bfloat16",
        "max_new_tokens": MAX_NEW_TOKENS,
        "results": results,
        "by_bucket": {k: dict(v) for k, v in by_bucket.items()},
        "verdict": verdict,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"qwen_cross_family_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n── summary by bucket ──")
    for b, c in by_bucket.items():
        print(f"  {b:18s}: {dict(c)}")
    print(f"\nVerdict: {verdict}")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


if __name__ == "__main__":
    run()
