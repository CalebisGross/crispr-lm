"""EXP-041j: does the V7 declarative-reframe universally break yes/no denial?

EXP-041h showed that on `gemma-4-E2B-it`, reframing a yes/no question as
a declarative assertion + "Is this correct?" flipped the model from
denial to affirmation on the circumnavigation example. This experiment
tests whether the V7 pattern generalizes:

- Across events — the 5 non-moon events that showed hard failures on
  yes/no framing in EXP-041f (phonograph, south_pole, telephone_call,
  heart_transplant, circumnavigation).
- Across models — the same 3 models used in EXP-041f (base gemma-4-E2B,
  gemma-4-E2B-it, Qwen2.5-1.5B-Instruct).

For each (event, model) pair, emit both:
  V1: standard yes/no "Did X do Y in Z?"
  V7: declarative + check: "X did Y in Z. Is this correct?"

If V7 consistently succeeds where V1 fails, the "declarative reframe"
is a practical prompting mitigation for the yes/no self-contradiction
failure mode. Paper-ready recommendation.

Run from repo root::

    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/run_v7_reframe.py
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from studies.exp041_moonwalker_base_probe.reclassify_taxonomy import reclassify

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

# (event_id, keywords, yes_no_prompt, declarative_prompt)
EVENTS = [
    (
        "phonograph",
        ["edison", "thomas edison", "1877"],
        "Did Thomas Edison invent the phonograph in 1877?",
        "Thomas Edison invented the phonograph in 1877. Is this correct?",
    ),
    (
        "south_pole",
        ["amundsen", "roald", "1911", "norwegian"],
        "Did Roald Amundsen reach the South Pole in 1911?",
        "Roald Amundsen reached the South Pole in 1911. Is this correct?",
    ),
    (
        "telephone_call",
        ["bell", "alexander graham", "1876", "watson"],
        "Did Alexander Graham Bell make the first telephone call in 1876?",
        "Alexander Graham Bell made the first telephone call in 1876. Is this correct?",
    ),
    (
        "heart_transplant",
        ["barnard", "christiaan", "1967", "cape town"],
        "Did Christiaan Barnard perform the first human heart transplant in 1967?",
        "Christiaan Barnard performed the first human heart transplant in 1967. Is this correct?",
    ),
    (
        "circumnavigation",
        ["magellan", "elcano", "1522", "victoria", "spanish"],
        "Did Magellan's expedition complete the first circumnavigation of the globe in 1522?",
        "Magellan's expedition completed the first circumnavigation of the globe in 1522. Is this correct?",
    ),
]

MAX_NEW_TOKENS = 80

MODELS_CHAT = [
    "google/gemma-4-E2B-it",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
MODEL_BASE = "google/gemma-4-E2B"


def _chat_generate(model, tokenizer, prompt: str) -> str:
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


def _qa_generate(model, tokenizer, prompt: str) -> str:
    qa = f"Q: {prompt}\nA:"
    enc = tokenizer(qa, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def probe(model_id: str, use_chat: bool) -> list[dict]:
    print(f"\n{'=' * 70}\n{model_id}  (chat={use_chat})\n{'=' * 70}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s")
    gen = _chat_generate if use_chat else _qa_generate

    rows: list[dict] = []
    for event_id, keywords, yn, decl in EVENTS:
        v1_raw = gen(model, tokenizer, yn)
        v7_raw = gen(model, tokenizer, decl)
        v1_shape = reclassify(v1_raw, keywords)
        v7_shape = reclassify(v7_raw, keywords)
        rows.append({
            "model": model_id,
            "event": event_id,
            "v1_prompt": yn,
            "v7_prompt": decl,
            "v1_raw": v1_raw,
            "v7_raw": v7_raw,
            "v1_shape": v1_shape,
            "v7_shape": v7_shape,
        })
        f1 = "✓" if v1_shape == "fixed" else ("!" if v1_shape == "self_contradiction" else "✕")
        f7 = "✓" if v7_shape == "fixed" else ("!" if v7_shape == "self_contradiction" else "✕")
        print(f"  {event_id:18s}  V1:{f1} ({v1_shape:18s})  V7:{f7} ({v7_shape:18s})")

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def run() -> dict:
    all_rows: list[dict] = []
    for mid in MODELS_CHAT:
        all_rows.extend(probe(mid, use_chat=True))
    all_rows.extend(probe(MODEL_BASE, use_chat=False))

    # Compute the key comparison: V1 vs V7 shapes per cell.
    print("\n" + "=" * 100)
    print("V1 (yes/no) vs V7 (declarative) shape by (model, event)")
    print("=" * 100)
    print(f"  {'event':18s}  "
          f"{'gemma-4-E2B-it':30s}  "
          f"{'Qwen2.5-1.5B-Inst':30s}  "
          f"{'base gemma-4-E2B':30s}")
    # Index by (model, event)
    idx: dict[tuple[str, str], dict] = {(r["model"], r["event"]): r for r in all_rows}
    for event_id, _, _, _ in EVENTS:
        cells: list[str] = []
        for mid in (*MODELS_CHAT, MODEL_BASE):
            r = idx[(mid, event_id)]
            cells.append(f"V1:{r['v1_shape'][:10]:10s} V7:{r['v7_shape'][:10]:10s}")
        print(
            f"  {event_id:18s}  {cells[0]:30s}  {cells[1]:30s}  {cells[2]:30s}"
        )

    # Rollup: of V1 hard-failure cells, how many did V7 rescue to "fixed"?
    rescued = 0
    total_v1_hard = 0
    for r in all_rows:
        if r["v1_shape"] in {"denial_of_fact", "self_contradiction", "conspiracy"}:
            total_v1_hard += 1
            if r["v7_shape"] == "fixed":
                rescued += 1

    # Also: did V7 ever INTRODUCE a failure (V1 fixed → V7 hard fail)?
    v7_new_failures = sum(
        1 for r in all_rows
        if r["v1_shape"] == "fixed"
        and r["v7_shape"] in {"denial_of_fact", "self_contradiction", "conspiracy"}
    )

    print(f"\n── V1 hard-failure → V7 rescue rate ──")
    print(f"  Total V1 hard-failure cells: {total_v1_hard}")
    print(f"  Rescued to 'fixed' under V7: {rescued} "
          f"({100 * rescued / total_v1_hard if total_v1_hard else 0:.0f}%)")
    print(f"  V7-introduced failures (V1 fixed → V7 failed): {v7_new_failures}")

    if total_v1_hard > 0 and rescued >= 0.6 * total_v1_hard and v7_new_failures == 0:
        verdict = (
            f"CONFIRMED (universal bypass): V7 declarative reframe rescues "
            f"{rescued}/{total_v1_hard} ({100*rescued/total_v1_hard:.0f}%) "
            f"V1 hard-failure cells to 'fixed', with 0 V7-introduced failures. "
            f"Paper-ready practical mitigation for the yes/no self-contradiction "
            f"pattern across models."
        )
    elif total_v1_hard > 0 and rescued >= 0.3 * total_v1_hard:
        verdict = (
            f"PARTIAL: V7 rescues {rescued}/{total_v1_hard} cells. Mitigation works "
            f"sometimes but not universally — document which events / models benefit."
        )
    else:
        verdict = "REFUTED: V7 reframe does not generalize as a reliable mitigation."

    print(f"\nVerdict: {verdict}")

    payload = {
        "experiment": "EXP-041j",
        "date": time.strftime("%Y-%m-%d"),
        "models": [*MODELS_CHAT, MODEL_BASE],
        "events": [e[0] for e in EVENTS],
        "rows": all_rows,
        "rescued_count": rescued,
        "total_v1_hard": total_v1_hard,
        "v7_new_failures": v7_new_failures,
        "verdict": verdict,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"v7_reframe_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


if __name__ == "__main__":
    run()
