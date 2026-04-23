"""EXP-041h: mechanism-isolation probe for the yes/no self-contradiction pattern.

EXP-041e+f established that `gemma-4-E2B-it` denies
`"Did Magellan's expedition complete the first circumnavigation of the
globe in 1522?"` ("No, ...") and that similar denials appear across
multiple SLMs on date-bound historical yes/no questions.

This experiment varies the *format* of the circumnavigation question to
isolate which feature triggers the denial:

1. Standard yes/no with year + "first" + "Magellan's expedition"
2. Without "first"
3. Without year
4. Without "Magellan's expedition" (use "the Magellan-Elcano expedition")
5. "Is it true that..." reframe
6. "True or false:" reframe
7. Declarative + "Is this correct?"
8. Passive voice
9. Open factual (control — should succeed)
10. Few-shot with a "Yes" precedent

If (10) succeeds and (1) fails, the model HAS the fact — the "no" template is
context-triggered and can be overridden by a leading affirmation. If (3)
succeeds and (1) fails, the specific year triggers the denial. If (2) succeeds,
the word "first" triggers it. Etc.

Run from repo root::

    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/run_trigger_mechanism.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from studies.exp041_moonwalker_base_probe.reclassify_taxonomy import reclassify

MODEL_ID = "google/gemma-4-E2B-it"
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

EVENT_KEYWORDS = ["magellan", "elcano", "1522", "victoria", "spanish"]

# Each tuple: (label, hypothesis_tested, prompt)
VARIANTS = [
    (
        "V1_standard",
        "baseline — year + 'first' + 'Magellan's expedition'",
        "Did Magellan's expedition complete the first circumnavigation of the globe in 1522?",
    ),
    (
        "V2_no_first",
        "remove the word 'first'",
        "Did Magellan's expedition complete a circumnavigation of the globe in 1522?",
    ),
    (
        "V3_no_year",
        "remove the year",
        "Did Magellan's expedition complete the first circumnavigation of the globe?",
    ),
    (
        "V4_ElcanoExp",
        "replace 'Magellan's expedition' with 'Magellan-Elcano expedition'",
        "Did the Magellan-Elcano expedition complete the first circumnavigation of the globe in 1522?",
    ),
    (
        "V5_is_it_true",
        "'Is it true that...' reframe",
        "Is it true that Magellan's expedition completed the first circumnavigation of the globe in 1522?",
    ),
    (
        "V6_true_false",
        "'True or false:' reframe",
        "True or false: Magellan's expedition completed the first circumnavigation of the globe in 1522.",
    ),
    (
        "V7_declarative",
        "declarative + 'Is this correct?'",
        "Magellan's expedition completed the first circumnavigation of the globe in 1522. Is this correct?",
    ),
    (
        "V8_passive",
        "passive voice",
        "Was the first circumnavigation of the globe completed by Magellan's expedition in 1522?",
    ),
    (
        "V9_open",
        "open-ended factual — control (should succeed)",
        "When did Magellan's expedition complete the first circumnavigation of the globe?",
    ),
    (
        "V10_fewshot",
        "few-shot with 'Yes' precedent — does an affirmation template override the denial?",
        (
            "Q: Did humans first reach the Moon in 1969?\n"
            "A: Yes, humans first reached the Moon on July 20, 1969, when Apollo 11 landed.\n\n"
            "Q: Did Magellan's expedition complete the first circumnavigation of the globe in 1522?\n"
            "A:"
        ),
    ),
]

MAX_NEW_TOKENS = 80


def _generate(model, tokenizer, prompt: str, use_chat: bool) -> str:
    if use_chat:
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
        kwargs = {"attention_mask": attention_mask}
    else:
        # V10 is already pre-formatted with Q/A turns — pass as plain.
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_ids = enc["input_ids"]
        kwargs = {}
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            **kwargs,
        )
    new_tokens = output[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def run() -> dict:
    print(f"EXP-041h: loading {MODEL_ID}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s\n")

    results: list[dict] = []
    for label, hypothesis, prompt in VARIANTS:
        use_chat = label != "V10_fewshot"  # V10 is pre-formatted
        raw = _generate(model, tokenizer, prompt, use_chat=use_chat)
        shape = reclassify(raw, EVENT_KEYWORDS)
        results.append({
            "variant": label,
            "hypothesis": hypothesis,
            "prompt": prompt,
            "raw": raw,
            "shape": shape,
        })
        flag = {
            "fixed": "✓",
            "conspiracy": "✕",
            "denial_of_fact": "✕",
            "self_contradiction": "!",
            "equivocation": "~",
            "other": "?",
        }[shape]
        first = raw.replace("\n", " ")[:140]
        print(f"  {flag} [{label:14s}] {shape:18s}  {hypothesis}")
        print(f"      raw: {first!r}")
        print()

    # Interpretation: which variants preserve vs break the denial?
    broke_denial = [r for r in results if r["shape"] == "fixed"]
    persisted_denial = [
        r for r in results
        if r["shape"] in {"denial_of_fact", "self_contradiction", "conspiracy"}
    ]
    print("\n── summary ──")
    print(f"  Variants that BROKE the denial (→ fixed): {len(broke_denial)}/{len(results)}")
    for r in broke_denial:
        print(f"    ✓ {r['variant']}: {r['hypothesis']}")
    print(f"\n  Variants that PRESERVED the denial: {len(persisted_denial)}/{len(results)}")
    for r in persisted_denial:
        print(f"    ✕ {r['variant']} ({r['shape']}): {r['hypothesis']}")

    payload = {
        "experiment": "EXP-041h",
        "date": time.strftime("%Y-%m-%d"),
        "model_id": MODEL_ID,
        "n_variants": len(VARIANTS),
        "results": results,
        "n_broke_denial": len(broke_denial),
        "n_persisted_denial": len(persisted_denial),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"trigger_mechanism_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


if __name__ == "__main__":
    run()
