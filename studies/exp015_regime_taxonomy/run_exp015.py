"""EXP-015: Regime taxonomy -- HF-base pre-probe predicts edit success.

Pre-registered protocol (see experiments/registry.md -> EXP-015).

For each of the 10 EXP-011 defects:
    1. Greedy-generate on HF base (google/gemma-4-E2B-it, fp16) with the
       EXP-011 chat template (" Answer with just the number." suffix).
    2. Run logit-lens over all decoder layers; record peak P(correct)
       and peak P(wrong) at the final position.
    3. Assign regime:
         HF_correct             -> DISPLACED KNOWLEDGE
         peak_P_correct >= 0.5  -> ALIGNED GAP
         otherwise              -> SHARED GAP
    4. Compare to EXP-011 fix outcome. Match = ALIGNED xor NOT fixed.

Outputs:
    results/taxonomy.json  -- raw per-defect probe data + classification
    results/taxonomy.md    -- human-readable summary
    results/run.log        -- full stdout capture (when run with `tee`)

Usage:
    systemctl --user stop mnemonic        # free VRAM
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp015_regime_taxonomy.run_exp015 2>&1 | \\
        tee studies/exp015_regime_taxonomy/results/run.log

Author: 2026-04-17
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.diagnosis.logit_lens import logit_lens

HF_MODEL = "google/gemma-4-E2B-it"
DEVICE = "cuda"
PROMPT_SUFFIX = " Answer with just the number."  # matches pipeline.step_localize_with_lens
REGIME_THRESHOLD = 0.5  # pre-registered; do NOT tune post-hoc

HERE = Path(__file__).parent
DEFECTS_JSON = HERE.parent / "exp011_defect_sweep" / "defects.json"
EXP011_RESULTS_JSON = HERE.parent / "exp011_defect_sweep" / "results" / "exp011_sweep.json"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_leading_token(text: str) -> str:
    """Match pipeline._safe_leading_token -- ensures probe token starts with a
    leading space so it aligns with how the tokenizer emits the first answer
    token after a chat turn start."""
    return text if text.startswith(" ") else " " + text


def _normalize(s: str) -> str:
    """Case-insensitive strip of whitespace + common answer punctuation."""
    return s.strip().lower().lstrip("*").rstrip(".,;:!?*\"' ")


def _hf_correct(generated: str, expected: str) -> bool:
    """True if the generated string, after normalization, starts with the
    expected answer (also normalized). Handles morphological variants like
    "3" vs "three" only when explicitly covered by the expected string."""
    g = _normalize(generated)
    e = _normalize(expected)
    if not e:
        return False
    return g.startswith(e)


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
def hf_greedy_generate(model, tokenizer, chat_prompt: str, *, max_new_tokens: int = 5) -> str:
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(DEVICE)
    gen = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    new_tokens = gen[0][inputs.input_ids.shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def classify_regime(hf_correct: bool, peak_p_correct: float) -> str:
    if hf_correct:
        return "DISPLACED"
    if peak_p_correct >= REGIME_THRESHOLD:
        return "ALIGNED"
    return "SHARED"


def regime_predicts_fixable(regime: str) -> bool:
    return regime == "ALIGNED"


def run_probe(model, tokenizer, defect: dict) -> dict:
    """Run the pre-probe for a single defect."""
    t0 = time.time()

    chat_prompt = build_chat_prompt(tokenizer, defect["prompt"])

    # 1) HF base generation.
    gen_t0 = time.time()
    generated = hf_greedy_generate(model, tokenizer, chat_prompt, max_new_tokens=5)
    gen_elapsed = time.time() - gen_t0
    hf_correct = _hf_correct(generated, defect["expected"])

    # 2) Logit lens at final-token position over all decoder layers.
    lens_t0 = time.time()
    correct_probe = _safe_leading_token(defect["expected"])
    wrong_probe = _safe_leading_token(defect["wrong"])
    lens = logit_lens(model, tokenizer, chat_prompt, [correct_probe, wrong_probe])
    lens_elapsed = time.time() - lens_t0

    p_correct = lens.probs[correct_probe]
    p_wrong = lens.probs[wrong_probe]
    peak_p_correct = float(max(p_correct))
    peak_layer_correct = int(p_correct.index(peak_p_correct))
    peak_p_wrong = float(max(p_wrong))
    peak_layer_wrong = int(p_wrong.index(peak_p_wrong))

    regime = classify_regime(hf_correct, peak_p_correct)

    total_elapsed = time.time() - t0
    return {
        "id": defect["id"],
        "category": defect["category"],
        "prompt": defect["prompt"],
        "expected": defect["expected"],
        "wrong": defect["wrong"],
        "chat_prompt": chat_prompt,
        "hf_generated": generated,
        "hf_correct": hf_correct,
        "peak_p_correct": peak_p_correct,
        "peak_layer_correct": peak_layer_correct,
        "peak_p_wrong": peak_p_wrong,
        "peak_layer_wrong": peak_layer_wrong,
        "p_correct_trajectory": p_correct,
        "p_wrong_trajectory": p_wrong,
        "final_forward_top_token": lens.final_output_token,
        "regime": regime,
        "predicted_fixable": regime_predicts_fixable(regime),
        "gen_elapsed_seconds": gen_elapsed,
        "lens_elapsed_seconds": lens_elapsed,
        "total_elapsed_seconds": total_elapsed,
    }


def _median(xs: list[float]) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def summarize(per_defect: list[dict], exp011_outcomes: dict[str, bool]) -> dict:
    matches = 0
    confusion = {
        ("ALIGNED", True): 0,
        ("ALIGNED", False): 0,
        ("DISPLACED", True): 0,
        ("DISPLACED", False): 0,
        ("SHARED", True): 0,
        ("SHARED", False): 0,
    }
    by_regime: dict[str, list[dict]] = {"ALIGNED": [], "DISPLACED": [], "SHARED": []}

    for row in per_defect:
        fixed = exp011_outcomes.get(row["id"])
        if fixed is None:
            raise KeyError(f"Defect {row['id']!r} missing from EXP-011 results")
        row["exp011_fixed"] = fixed
        row["prediction_matches_exp011"] = row["predicted_fixable"] == fixed
        if row["prediction_matches_exp011"]:
            matches += 1
        confusion[(row["regime"], fixed)] += 1
        by_regime[row["regime"]].append(row)

    aligned_peak = [r["peak_p_correct"] for r in by_regime["ALIGNED"]]
    shared_peak = [r["peak_p_correct"] for r in by_regime["SHARED"]]
    if aligned_peak and shared_peak:
        median_gap = _median(aligned_peak) - _median(shared_peak)
    else:
        median_gap = float("nan")

    median_latency = _median([r["total_elapsed_seconds"] for r in per_defect])

    return {
        "primary_score_matches_over_n": matches,
        "n_defects": len(per_defect),
        "primary_threshold": 8,
        "primary_pass": matches >= 8,
        "confusion_regime_x_fixed": {
            f"{regime}/{'FIXED' if f else 'NOT_FIXED'}": c for (regime, f), c in confusion.items()
        },
        "regime_counts": {r: len(by_regime[r]) for r in by_regime},
        "tertiary_median_aligned_peak_p_correct": _median(aligned_peak),
        "tertiary_median_shared_peak_p_correct": _median(shared_peak),
        "tertiary_median_gap": median_gap,
        "tertiary_threshold": 0.3,
        "tertiary_pass": (not (median_gap != median_gap)) and (median_gap >= 0.3),  # NaN-safe
        "quaternary_median_latency_seconds": median_latency,
        "quaternary_threshold_seconds": 5.0,
        "quaternary_pass": median_latency <= 5.0,
    }


def write_markdown(path: Path, per_defect: list[dict], summary: dict) -> None:
    lines = [
        "# EXP-015: Regime Taxonomy -- HF Pre-Probe vs EXP-011 Fix Outcomes",
        "",
        f"Primary score: **{summary['primary_score_matches_over_n']}/{summary['n_defects']}** "
        f"(threshold {summary['primary_threshold']}; "
        f"{'PASS' if summary['primary_pass'] else 'FAIL'})",
        f"Tertiary median-gap (ALIGNED - SHARED peak P(correct)): "
        f"**{summary['tertiary_median_gap']:.3f}** "
        f"(threshold {summary['tertiary_threshold']}; "
        f"{'PASS' if summary['tertiary_pass'] else 'FAIL'})",
        f"Quaternary median latency: "
        f"**{summary['quaternary_median_latency_seconds']:.2f}s** "
        f"(threshold {summary['quaternary_threshold_seconds']}s; "
        f"{'PASS' if summary['quaternary_pass'] else 'FAIL'})",
        "",
        "## Regime counts",
        "",
    ]
    for r, c in summary["regime_counts"].items():
        lines.append(f"- **{r}**: {c}")
    lines += ["", "## Confusion (regime x EXP-011 fix outcome)", ""]
    lines.append("| regime | FIXED | NOT_FIXED |")
    lines.append("| --- | --- | --- |")
    for regime in ("ALIGNED", "DISPLACED", "SHARED"):
        fx = summary["confusion_regime_x_fixed"].get(f"{regime}/FIXED", 0)
        nfx = summary["confusion_regime_x_fixed"].get(f"{regime}/NOT_FIXED", 0)
        lines.append(f"| {regime} | {fx} | {nfx} |")
    lines += ["", "## Per-defect detail", ""]
    lines.append(
        "| id | expected | HF gen | HF ok | peak P(correct) @ L | peak P(wrong) @ L "
        "| regime | EXP-011 fixed | match |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in per_defect:
        lines.append(
            f"| {r['id']} | {r['expected']!r} | {r['hf_generated']!r} "
            f"| {'YES' if r['hf_correct'] else 'no'} "
            f"| {r['peak_p_correct']:.3f} @ L{r['peak_layer_correct']} "
            f"| {r['peak_p_wrong']:.3f} @ L{r['peak_layer_wrong']} "
            f"| {r['regime']} "
            f"| {'YES' if r['exp011_fixed'] else 'no'} "
            f"| {'OK' if r['prediction_matches_exp011'] else 'MISS'} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

    defects = load_defects()
    exp011 = load_exp011_outcomes()
    print(f"Loaded {len(defects)} defects. EXP-011 fix rate: {sum(exp011.values())}/{len(exp011)}")

    print(f"Loading {HF_MODEL} ...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=torch.float16, device_map=DEVICE)
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s")

    per_defect: list[dict] = []
    for i, defect in enumerate(defects):
        print(f"\n[{i + 1}/{len(defects)}] {defect['id']}")
        row = run_probe(model, tokenizer, defect)
        print(
            f"  HF gen: {row['hf_generated']!r:>30}  "
            f"correct={row['hf_correct']}  "
            f"peak P({defect['expected']!r})={row['peak_p_correct']:.3f} "
            f"@ L{row['peak_layer_correct']}  -> {row['regime']}"
        )
        per_defect.append(row)

    summary = summarize(per_defect, exp011)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out_json = OUT_DIR / "taxonomy.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "model": HF_MODEL,
                "prompt_suffix": PROMPT_SUFFIX,
                "regime_threshold_peak_p_correct": REGIME_THRESHOLD,
                "summary": summary,
                "per_defect": per_defect,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\nWrote {out_json}")

    out_md = OUT_DIR / "taxonomy.md"
    write_markdown(out_md, per_defect, summary)
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
