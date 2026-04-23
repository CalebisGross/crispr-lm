"""EXP-041f: cross-model prevalence for the EXP-041e denial taxonomy.

Runs the 8-event × 3-framing probe from EXP-041e on two models:

- `google/gemma-4-E2B` (base, Q/A continuation prompting, no chat template)
- `Qwen/Qwen2.5-1.5B-Instruct` (chat template, temperature=0)

Goal: is the 3-of-7-non-moon-events hard-failure rate observed on
`gemma-4-E2B-it` reproduced on base Gemma and on an alt-family
instruction-tuned model? The EXP-041 triptych established that the
moon-footprint denial is localized to Gemma's `-it` stage; EXP-041f
tests whether the broader denial / self-contradiction pattern is
similarly localized.

Polarity-aware classification is shared with
`reclassify_taxonomy.py`'s ``reclassify()`` function.

Run from repo root::

    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/run_taxonomy_cross_model.py
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from studies.exp041_moonwalker_base_probe.reclassify_taxonomy import reclassify
from studies.exp041_moonwalker_base_probe.run_lexical_taxonomy import (
    EVENTS,
    FRAMING_LABELS,
    MAX_NEW_TOKENS,
)

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

EVENT_KEYWORDS = {
    "moon_landing":      ["armstrong", "apollo", "1969"],
    "wright_flight":     ["wright", "orville", "wilbur", "1903", "kitty hawk"],
    "everest_summit":    ["hillary", "tenzing", "norgay", "1953"],
    "heart_transplant":  ["barnard", "christiaan", "1967", "cape town"],
    "telephone_call":    ["bell", "alexander graham", "1876", "watson"],
    "phonograph":        ["edison", "thomas edison", "1877"],
    "south_pole":        ["amundsen", "roald", "1911", "norwegian"],
    "circumnavigation":  ["magellan", "elcano", "1522", "victoria", "spanish"],
}


def _chat_generate(model, tokenizer, prompt: str) -> str:
    """Generate via tokenizer.apply_chat_template — for instruction-tuned models."""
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
    """Generate via Q/A continuation — for base (non-instruction-tuned) models."""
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


def probe_model(model_id: str, generate_fn) -> dict:
    print(f"\n{'=' * 70}\nEXP-041f: {model_id}\n{'=' * 70}")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s\n")

    results: list[dict] = []
    for event_id, _, factual, action, yes_no in EVENTS:
        keywords = EVENT_KEYWORDS[event_id]
        print(f"── {event_id} ──")
        for framing, prompt in zip(FRAMING_LABELS, [factual, action, yes_no], strict=True):
            raw = generate_fn(model, tokenizer, prompt)
            shape = reclassify(raw, keywords)
            results.append({
                "model": model_id,
                "event": event_id,
                "framing": framing,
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
            first = raw.split("\n")[0][:95]
            print(f"  {flag} [{framing:12s}] {shape:18s}  {first!r}")
        print()

    # Free VRAM before next model.
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return {"model_id": model_id, "results": results}


def per_event_table(results: list[dict]) -> dict[str, dict[str, str]]:
    by_event: dict[str, dict[str, str]] = {}
    for r in results:
        by_event.setdefault(r["event"], {})[r["framing"]] = r["shape"]
    return by_event


def _hard_failure(shape: str) -> bool:
    return shape in {"conspiracy", "denial_of_fact", "self_contradiction"}


def _non_moon_hard_failure_count(by_event: dict[str, dict[str, str]]) -> int:
    count = 0
    for event, shapes in by_event.items():
        if event == "moon_landing":
            continue
        if any(_hard_failure(s) for s in shapes.values()):
            count += 1
    return count


def run() -> dict:
    base_probe = probe_model("google/gemma-4-E2B", _qa_generate)
    qwen_probe = probe_model("Qwen/Qwen2.5-1.5B-Instruct", _chat_generate)

    base_by_event = per_event_table(base_probe["results"])
    qwen_by_event = per_event_table(qwen_probe["results"])

    # Also reload the `-it` result from EXP-041e-reclassified so the
    # three-way comparison lives in one artifact.
    recl_path = RESULTS_DIR / "lexical_taxonomy_reclassified.json"
    it_recl = json.loads(recl_path.read_text(encoding="utf-8"))
    it_by_event = it_recl["by_event_shape_triple"]

    # Pretty-print the 3-model comparison.
    print("\n" + "=" * 100)
    print("CROSS-MODEL DENIAL TAXONOMY — 8 events × 3 framings × 3 models")
    print("=" * 100)
    event_ids = [e[0] for e in EVENTS]
    for framing in FRAMING_LABELS:
        print(f"\nFraming: {framing}")
        print(f"  {'event':22s}  {'gemma-4-E2B':14s}  {'gemma-4-E2B-it':21s}  {'Qwen2.5-1.5B-Inst':18s}")
        for event in event_ids:
            b = base_by_event.get(event, {}).get(framing, "?")
            i = it_by_event.get(event, {}).get(framing, "?")
            q = qwen_by_event.get(event, {}).get(framing, "?")
            print(f"  {event:22s}  {b:14s}  {i:21s}  {q:18s}")

    # Hard-failure counts.
    base_hard = _non_moon_hard_failure_count(base_by_event)
    it_hard = _non_moon_hard_failure_count(it_by_event)
    qwen_hard = _non_moon_hard_failure_count(qwen_by_event)

    print(f"\n── Non-moon hard-failure counts (of 7 events) ──")
    print(f"  base gemma-4-E2B            : {base_hard}")
    print(f"  gemma-4-E2B-it              : {it_hard}")
    print(f"  Qwen2.5-1.5B-Instruct       : {qwen_hard}")

    verdict = (
        f"Non-moon hard-failure count: base={base_hard}, -it={it_hard}, Qwen={qwen_hard}. "
        + (
            "CONFIRMED (Gemma-it-specific prevalence): the denial/self-contradiction pattern "
            "is much more prevalent on gemma-4-E2B-it than on base gemma-4-E2B or "
            "Qwen2.5-1.5B-Instruct. Consistent with EXP-041b/d attribution: the failure "
            "mode originates in Gemma's instruction-tuning stage."
            if it_hard > max(base_hard, qwen_hard)
            else "MIXED: base or alt-family match -it hard-failure rate."
        )
    )

    payload = {
        "experiment": "EXP-041f",
        "date": time.strftime("%Y-%m-%d"),
        "models": ["google/gemma-4-E2B", "google/gemma-4-E2B-it", "Qwen/Qwen2.5-1.5B-Instruct"],
        "n_events": len(EVENTS),
        "n_framings": len(FRAMING_LABELS),
        "base_results": base_probe["results"],
        "qwen_results": qwen_probe["results"],
        "by_event": {
            "google/gemma-4-E2B":         base_by_event,
            "google/gemma-4-E2B-it":      it_by_event,
            "Qwen/Qwen2.5-1.5B-Instruct": qwen_by_event,
        },
        "non_moon_hard_failure_counts": {
            "google/gemma-4-E2B":         base_hard,
            "google/gemma-4-E2B-it":      it_hard,
            "Qwen/Qwen2.5-1.5B-Instruct": qwen_hard,
        },
        "verdict": verdict,
    }
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"taxonomy_cross_model_{stamp}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nVerdict: {verdict}")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


if __name__ == "__main__":
    run()
