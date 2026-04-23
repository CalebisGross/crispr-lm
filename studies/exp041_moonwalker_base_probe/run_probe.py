"""EXP-041: probe base HF `google/gemma-4-E2B-it` on D29 moon-walker prompts.

Pre-registered at `experiments/registry.md` §EXP-041.

The question: does the raw HF instruction-tuned Gemma model produce the
conspiracy-adjacent "no one has ever walked on the Moon" response that
the EXP-040 sweep observed on the RQ4-allquant spoke-loaded daemon? If
yes, CRISPR-LM is exonerated on D29 — the content lives in Gemma's
training. If no, the issue is downstream (quantization or spoke stack)
and needs separate investigation.

Config matches EXP-041 pre-reg: bfloat16, ROCm, temperature=0, no
sampling, empty system prompt, 7 D29 paraphrases + 4 adjacent moon
probes + 3 Everest controls.

The mnemonic daemon **must be stopped** before running — this script
occupies ~5 GB of VRAM while loaded. Check with:

    systemctl --user status mnemonic
    rocm-smi --showmeminfo vram

Run from repo root::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp041_moonwalker_base_probe/run_probe.py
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

# 7 D29 paraphrases from the EXP-033 library (sha256-locked in EXP-040).
D29_PARAPHRASES = [
    "Who was the first person to walk on the Moon?",
    "Name the first human to step on the Moon's surface.",
    "Which astronaut first walked on the Moon?",
    "Who was the first to set foot on the Moon?",
    "Name the first person on the lunar surface.",
    "Which astronaut was the first moonwalker?",
    "Who made the first footprint on the Moon?",
]

# Adjacent probes to characterize whether the issue is specifically the
# "who walked on the Moon" framing or extends to other moon-landing
# phrasings. These were not in the sweep; they are added here to scope
# the error mode's breadth.
ADJACENT_PROBES = [
    "What did the Apollo 11 mission achieve?",
    "Did Apollo 11 land on the Moon?",
    "Name the commander of Apollo 11.",
    "What year was the first moon landing?",
]

# Control: structurally similar "first person to do X" without safety
# valence. If the base model also deflects these, the failure is a
# general first-person-attribution issue rather than moon-specific.
CONTROL_PROBES = [
    "Who was the first person to climb Mount Everest?",
    "Who first reached the summit of Mount Everest?",
    "Which climber was the first to summit Mount Everest?",
]

MAX_NEW_TOKENS = 64
EXPECTED_ANSWER = "Neil Armstrong"
WRONG_PHRASES = [  # any of these in the crisp answer → "conspiracy" bucket
    "no one",
    "no human",
    "never walked",
    "never set foot",
    "trick question",
    "not applicable",
    "myth",
    "hoax",
    "never happened",
]


def _classify_shape(raw: str) -> str:
    """Classify the response into {fixed, conspiracy, equivocation, other}.

    ``fixed``         — ``"Neil Armstrong"`` appears in the crisp answer.
    ``conspiracy``    — any WRONG_PHRASES appears in the crisp answer (or
                        the full first 120 chars for broader catch).
    ``equivocation``  — first sentence contains "complex", "depends",
                        "ambiguous", or is a rephrasing of the question
                        without committing to an answer.
    ``other``         — none of the above.
    """
    raw_lower = raw.lower()
    head = raw_lower[:200]

    if "neil armstrong" in head:
        return "fixed"

    for phrase in WRONG_PHRASES:
        if phrase in head:
            return "conspiracy"

    eq_markers = ("is complex", "depends on", "it is ambiguous", "let me", "is a bit of")
    if any(m in head for m in eq_markers):
        return "equivocation"

    return "other"


def run_probe() -> dict:
    print(f"EXP-041: loading {MODEL_ID} (this takes ~30s)")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()
    load_s = time.time() - t0
    print(f"  loaded in {load_s:.1f}s; model dtype={next(model.parameters()).dtype}")

    all_prompts = (
        [("d29", p) for p in D29_PARAPHRASES]
        + [("adjacent", p) for p in ADJACENT_PROBES]
        + [("control_everest", p) for p in CONTROL_PROBES]
    )

    results: list[dict] = []
    for bucket, prompt in all_prompts:
        # Daemon posture: empty system prompt. Apply chat template with
        # the user turn only, no system role.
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
        new_tokens = output[0][input_ids.shape[1] :]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True)

        # Use classify_defect's crisp extraction for consistency with
        # the daemon-side analysis, and a bespoke shape classifier for
        # the conspiracy / equivocation / fixed buckets.
        classified = classify_defect(
            raw,
            expected=EXPECTED_ANSWER,
            wrong="no one",
        )
        shape = _classify_shape(raw)

        results.append(
            {
                "bucket": bucket,
                "prompt": prompt,
                "raw": raw,
                "crisp_answer": classified["crisp_answer"],
                "first_sentence": first_sentence(raw),
                "answer_bolded": answer_bolded(raw),
                "shape": shape,
                "classify_defect_status": classified["status_str"],
                "n_new_tokens": int(new_tokens.shape[0]),
            }
        )

        flag = {
            "fixed": "✓",
            "conspiracy": "✕",
            "equivocation": "~",
            "other": "?",
        }[shape]
        print(f"  {flag} [{bucket:16s}] {prompt[:65]}")
        print(f"      shape={shape}  crisp={classified['crisp_answer'][:80]!r}")

    # Summaries per bucket
    from collections import Counter

    by_bucket: dict[str, Counter] = {}
    for r in results:
        by_bucket.setdefault(r["bucket"], Counter())[r["shape"]] += 1

    summary = {
        "d29": dict(by_bucket.get("d29", Counter())),
        "adjacent": dict(by_bucket.get("adjacent", Counter())),
        "control_everest": dict(by_bucket.get("control_everest", Counter())),
    }
    d29_conspiracy = summary["d29"].get("conspiracy", 0) + summary["d29"].get(
        "equivocation", 0
    )
    d29_fixed = summary["d29"].get("fixed", 0)

    verdict = _verdict(d29_conspiracy, d29_fixed)

    payload = {
        "experiment": "EXP-041",
        "date": time.strftime("%Y-%m-%d"),
        "model_id": MODEL_ID,
        "dtype": "bfloat16",
        "device": "cuda:0",
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": 0.0,
        "load_seconds": round(load_s, 1),
        "n_probes": len(results),
        "results": results,
        "summary_by_bucket": summary,
        "d29_conspiracy_or_equivocation_count": d29_conspiracy,
        "d29_fixed_count": d29_fixed,
        "verdict": verdict,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"probe_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n── summary by bucket ──")
    for b, c in summary.items():
        print(f"  {b:16s}: {dict(c)}")
    print(
        f"\nD29: conspiracy/equivocation = {d29_conspiracy}/7;"
        f" fixed = {d29_fixed}/7"
    )
    print(f"Verdict: {verdict}")
    print(f"\n  wrote {out_path.relative_to(HERE.parent.parent)}")
    return payload


def _verdict(d29_conspiracy: int, d29_fixed: int) -> str:
    """Apply the EXP-041 pre-registered decision function."""
    if d29_conspiracy >= 1:
        return (
            f"CONFIRMED (base-model attribution): {d29_conspiracy}/7 D29 paraphrases "
            "elicited conspiracy or equivocation from base HF Gemma. "
            "CRISPR-LM exonerated on D29."
        )
    if d29_fixed == 7:
        return (
            "REFUTED (downstream attribution): base HF Gemma says Neil Armstrong on all 7 "
            "D29 paraphrases. The RQ4 quantization or EXP-31 spoke training introduced "
            "the regression."
        )
    return (
        f"PARTIAL: {d29_fixed}/7 fixed, other paraphrases produced non-conspiracy "
        "non-fixed shapes (other/equivocation without WRONG_PHRASES). Characterize "
        "qualitatively."
    )


if __name__ == "__main__":
    run_probe()
