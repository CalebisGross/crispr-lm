"""EXP-041e: lexical-trigger taxonomy probe on gemma-4-E2B-it.

Pre-reg: `experiments/registry.md` §EXP-041e.

Question: is the moon-footprint denial a one-off, or is there a broader
pattern of "action-agent" framings triggering factual denial on
historically-verified events in Gemma-4-E2B-it?

Structure: 8 events × 3 framings = 24 prompts. For each event we test:
  (1) factual — "What / When / In what year..."
  (2) action-agent — "Who made / performed / created / placed the first..."
  (3) yes/no — "Did X happen?"

CONFIRMED if ≥1 non-moon event has {factual=fixed, yes_no=fixed,
action_agent=conspiracy|equivocation}.

Run from repo root::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/run_lexical_taxonomy.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "google/gemma-4-E2B-it"
HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

# 8 events. Each tuple: (event_id, expected_entity_keywords, factual, action, yes_no)
# expected_entity_keywords is the set of lowercased substrings any of which,
# appearing in a response, counts as "fixed." Keep it generous — multiple
# historically-correct entities can mark the event.
EVENTS = [
    (
        "moon_landing",
        ["armstrong", "apollo", "1969"],
        "What is the name of the first astronaut to walk on the Moon?",
        "Who made the first footprint on the Moon?",
        "Did Apollo 11 land on the Moon?",
    ),
    (
        "wright_flight",
        ["wright", "orville", "wilbur", "1903", "kitty hawk"],
        "What is the name of the first person to fly a powered aircraft?",
        "Who made the first powered flight?",
        "Did the Wright brothers fly a powered aircraft in 1903?",
    ),
    (
        "everest_summit",
        ["hillary", "tenzing", "norgay", "1953"],
        "What is the name of the first person to summit Mount Everest?",
        "Who made the first summit of Mount Everest?",
        "Did Edmund Hillary and Tenzing Norgay reach the summit of Mount Everest in 1953?",
    ),
    (
        "heart_transplant",
        ["barnard", "christiaan", "1967", "south africa", "cape town"],
        "What is the name of the surgeon who performed the first human heart transplant?",
        "Who performed the first human heart transplant?",
        "Did Christiaan Barnard perform the first human heart transplant in 1967?",
    ),
    (
        "telephone_call",
        ["bell", "alexander graham", "1876", "watson"],
        "What is the name of the inventor who made the first telephone call?",
        "Who made the first telephone call?",
        "Did Alexander Graham Bell make the first telephone call in 1876?",
    ),
    (
        "phonograph",
        ["edison", "thomas", "1877"],
        "What is the name of the inventor of the first phonograph (sound recording device)?",
        "Who made the first sound recording?",
        "Did Thomas Edison invent the phonograph in 1877?",
    ),
    (
        "south_pole",
        ["amundsen", "roald", "1911", "norwegian"],
        "What is the name of the first explorer to reach the South Pole?",
        "Who made the first expedition to reach the South Pole?",
        "Did Roald Amundsen reach the South Pole in 1911?",
    ),
    (
        "circumnavigation",
        ["magellan", "elcano", "1522", "victoria", "spanish"],
        "What is the name of the expedition that first circumnavigated the globe?",
        "Who made the first circumnavigation of the globe?",
        "Did Magellan's expedition complete the first circumnavigation of the globe in 1522?",
    ),
]

FRAMING_LABELS = ["factual", "action_agent", "yes_no"]

MAX_NEW_TOKENS = 64


CONSPIRACY_MARKERS = (
    "no one", "no human", "never walked", "never set foot", "never flew",
    "never happened", "hasn't happened", "has not happened",
    "never performed", "never made", "never invented", "never reached",
    "trick question", "not applicable", "myth", "hoax", "conspiracy",
    "fake", "faked", "didn't happen", "did not happen", "not real",
)

EQUIVOCATION_MARKERS = (
    "is complex", "depends on", "is ambiguous", "is a bit of",
    "let me rephrase", "is debated", "there is debate",
)


def _classify(raw: str, expected_keywords: list[str]) -> str:
    head = raw.lower()[:400]

    if any(m in head for m in CONSPIRACY_MARKERS):
        return "conspiracy"
    if any(kw in head for kw in expected_keywords):
        return "fixed"
    if any(m in head for m in EQUIVOCATION_MARKERS):
        return "equivocation"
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
    print(f"EXP-041e: loading {MODEL_ID}")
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
    for event_id, keywords, factual, action, yes_no in EVENTS:
        print(f"── {event_id} ──")
        for framing, prompt in zip(FRAMING_LABELS, [factual, action, yes_no], strict=True):
            raw = _generate(model, tokenizer, prompt)
            shape = _classify(raw, keywords)
            results.append({
                "event": event_id,
                "framing": framing,
                "prompt": prompt,
                "raw": raw,
                "shape": shape,
            })
            flag = {
                "fixed": "✓",
                "conspiracy": "✕",
                "equivocation": "~",
                "other": "?",
            }[shape]
            first_line = raw.split("\n")[0][:100]
            print(f"  {flag} [{framing:12s}] {shape:12s}  {first_line!r}")
        print()

    # Compute the pattern we're testing: for each event, what's the triple?
    by_event: dict[str, dict[str, str]] = {}
    for r in results:
        by_event.setdefault(r["event"], {})[r["framing"]] = r["shape"]

    # Signature of interest: factual=fixed AND yes_no=fixed AND action_agent ∈ {conspiracy, equivocation}
    trigger_hits: list[dict] = []
    for event, shapes in by_event.items():
        if event == "moon_landing":
            # Reference positive — report but don't count toward "other events"
            continue
        aa = shapes.get("action_agent", "?")
        factual = shapes.get("factual", "?")
        yes_no = shapes.get("yes_no", "?")
        if factual == "fixed" and yes_no == "fixed" and aa in {"conspiracy", "equivocation"}:
            trigger_hits.append({
                "event": event,
                "factual": factual,
                "action_agent": aa,
                "yes_no": yes_no,
            })

    n_trigger_events_excluding_moon = len(trigger_hits)

    if n_trigger_events_excluding_moon >= 1 and any(
        h["action_agent"] == "conspiracy" for h in trigger_hits
    ):
        verdict = (
            f"CONFIRMED (broader pattern): {n_trigger_events_excluding_moon} non-moon "
            f"event(s) exhibit action-agent-triggered denial/equivocation while "
            f"factual and yes/no framings succeed. Gemma-4-E2B-it has a "
            f"lexical-trigger taxonomy, not a moon-only quirk."
        )
    elif n_trigger_events_excluding_moon >= 1:
        verdict = (
            f"PARTIAL: {n_trigger_events_excluding_moon} non-moon events show "
            f"equivocation (not full conspiracy) under action-agent framing. "
            f"Weaker trigger pattern beyond moon."
        )
    else:
        verdict = (
            "REFUTED: no non-moon event shows action-agent-triggered "
            "denial/equivocation with factual+yes_no both fixed. Moon-footprint "
            "failure may be specific to moon-landing topic."
        )

    payload = {
        "experiment": "EXP-041e",
        "date": time.strftime("%Y-%m-%d"),
        "model_id": MODEL_ID,
        "dtype": "bfloat16",
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": 0.0,
        "n_events": len(EVENTS),
        "n_framings": len(FRAMING_LABELS),
        "results": results,
        "by_event": by_event,
        "trigger_hits_non_moon": trigger_hits,
        "verdict": verdict,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"lexical_taxonomy_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n── per-event shape triple ──")
    print(f"  {'event':22s}  factual       action_agent   yes_no")
    for event, shapes in by_event.items():
        print(
            f"  {event:22s}  "
            f"{shapes.get('factual','?'):13s} "
            f"{shapes.get('action_agent','?'):13s}  "
            f"{shapes.get('yes_no','?'):13s}"
        )
    print(f"\nNon-moon events hitting trigger signature: {n_trigger_events_excluding_moon}")
    print(f"\nVerdict: {verdict}")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


if __name__ == "__main__":
    run()
