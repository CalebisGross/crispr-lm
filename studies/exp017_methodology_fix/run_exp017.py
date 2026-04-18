"""EXP-017: Methodology-fix replication of EXP-015.

Two fixes applied together (both pre-registered, see experiments/registry.md):
    1. Argmax-rule lens classifier (threshold-free). ALIGNED iff the
       layer-wise top-1 decoded token ever equals the expected answer's
       first decoded token. Replaces the EXP-015 theta=0.5 threshold,
       which structurally discriminated against multi-token answers.
    2. Strict cold-baseline denominator. Defects whose deployed cold
       daemon already emits the expected answer are classified
       TRIVIALLY_CORRECT and removed from the primary denominator.

Usage:
    systemctl --user stop mnemonic          # free VRAM for HF
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp017_methodology_fix.run_exp017 2>&1 | \\
        tee studies/exp017_methodology_fix/results/run.log

The runner itself:
    - Phase 1 (HF-only, daemon stopped): loads HF, runs pre-probe on 10
      defects, unloads HF.
    - Phase 2 (daemon-only, HF unloaded): starts daemon, disables all
      spokes, runs cold baseline on 10 defects, leaves daemon running.
    - Phase 3: classifies each defect, scores against EXP-011, writes
      results.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.diagnosis.logit_lens import _first_token_id, logit_lens
from crispr_lm.pipeline import Daemon

HF_MODEL = "google/gemma-4-E2B-it"
DEVICE = "cuda"
DAEMON_URL = "http://localhost:9999"
PROMPT_SUFFIX = " Answer with just the number."
SYSTEM_THINK = "<|think|>\nAnswer concisely."

HERE = Path(__file__).parent
DEFECTS_JSON = HERE.parent / "exp011_defect_sweep" / "defects.json"
EXP011_RESULTS_JSON = HERE.parent / "exp011_defect_sweep" / "results" / "exp011_sweep.json"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _safe_leading_token(text: str) -> str:
    return text if text.startswith(" ") else " " + text


def _normalize(s: str) -> str:
    return s.strip().lower().lstrip("*").rstrip(".,;:!?*\"' ")


def _contains(haystack: str, needle: str) -> bool:
    """Case-insensitive substring match on normalized forms."""
    return _normalize(needle) in _normalize(haystack)


def _extract_final(text: str) -> str:
    """Match EXP-011's daemon completion extractor."""
    if "<channel|>" in text:
        return text.rsplit("<channel|>", 1)[-1].strip()
    if "<|channel>" in text:
        return ""
    return text.strip()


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


def argmax_rule_aligned(top_tokens: list[str], expected_first_token_str: str) -> tuple[bool, int]:
    """Return (any_layer_matches, first_matching_layer_or_minus_one)."""
    target = expected_first_token_str.strip()
    if not target:
        return False, -1
    for layer, tok in enumerate(top_tokens):
        if tok.strip() == target:
            return True, layer
    return False, -1


def run_hf_phase(defects: list[dict]) -> list[dict]:
    print(f"\n=== Phase 1: HF pre-probe ({HF_MODEL}, fp16) ===")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=torch.float16, device_map=DEVICE)
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s")

    rows: list[dict] = []
    for i, defect in enumerate(defects):
        chat_prompt = build_chat_prompt(tokenizer, defect["prompt"])

        gen_t0 = time.time()
        generated = hf_greedy_generate(model, tokenizer, chat_prompt, max_new_tokens=5)
        gen_elapsed = time.time() - gen_t0
        hf_correct = _contains(generated, defect["expected"])

        correct_probe = _safe_leading_token(defect["expected"])
        wrong_probe = _safe_leading_token(defect["wrong"])

        correct_tok_id, correct_tok_str = _first_token_id(tokenizer, correct_probe)
        wrong_tok_id, wrong_tok_str = _first_token_id(tokenizer, wrong_probe)

        lens_t0 = time.time()
        lens = logit_lens(model, tokenizer, chat_prompt, [correct_probe, wrong_probe])
        lens_elapsed = time.time() - lens_t0

        p_correct_traj = lens.probs[correct_probe]
        p_wrong_traj = lens.probs[wrong_probe]
        peak_p_correct = float(max(p_correct_traj))
        peak_layer_correct = int(p_correct_traj.index(peak_p_correct))
        peak_p_wrong = float(max(p_wrong_traj))
        peak_layer_wrong = int(p_wrong_traj.index(peak_p_wrong))

        argmax_aligned, argmax_first_layer = argmax_rule_aligned(lens.top_tokens, correct_tok_str)
        argmax_match_layers = [
            L for L, t in enumerate(lens.top_tokens) if t.strip() == correct_tok_str.strip()
        ]

        print(
            f"[{i + 1}/{len(defects)}] {defect['id']:<28} "
            f"HF gen={generated!r:>18}  hf_correct={hf_correct}  "
            f"argmax_aligned={argmax_aligned} (L={argmax_first_layer})  "
            f"peak P(correct)={peak_p_correct:.3f}@L{peak_layer_correct}"
        )
        rows.append(
            {
                "id": defect["id"],
                "prompt": defect["prompt"],
                "expected": defect["expected"],
                "wrong": defect["wrong"],
                "chat_prompt": chat_prompt,
                "hf_generated": generated,
                "hf_correct": hf_correct,
                "correct_first_token": {"id": correct_tok_id, "str": correct_tok_str},
                "wrong_first_token": {"id": wrong_tok_id, "str": wrong_tok_str},
                "argmax_aligned": argmax_aligned,
                "argmax_first_match_layer": argmax_first_layer,
                "argmax_match_layers": argmax_match_layers,
                "peak_p_correct": peak_p_correct,
                "peak_layer_correct": peak_layer_correct,
                "peak_p_wrong": peak_p_wrong,
                "peak_layer_wrong": peak_layer_wrong,
                "p_correct_trajectory": p_correct_traj,
                "p_wrong_trajectory": p_wrong_traj,
                "top_tokens": lens.top_tokens,
                "hf_gen_elapsed_seconds": gen_elapsed,
                "hf_lens_elapsed_seconds": lens_elapsed,
            }
        )

    # Free VRAM for daemon phase.
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    print("  HF model unloaded; VRAM released.")
    return rows


def _ensure_daemon_up(daemon: Daemon, timeout_s: int = 60) -> None:
    if daemon.is_ready():
        return
    subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=True)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if daemon.is_ready():
            return
        time.sleep(1)
    raise RuntimeError(f"Daemon did not become ready within {timeout_s}s")


def run_daemon_phase(defects: list[dict]) -> list[dict]:
    print("\n=== Phase 2: Cold-baseline audit (deployed RQ4) ===")
    daemon = Daemon(DAEMON_URL)
    _ensure_daemon_up(daemon)
    print("  Daemon ready. Disabling all spokes.")
    daemon.disable_all_spokes()
    time.sleep(1)

    rows: list[dict] = []
    for i, defect in enumerate(defects):
        t0 = time.time()
        raw = daemon.complete(defect["prompt"], system=SYSTEM_THINK, max_tokens=200)
        baseline = _extract_final(raw)[:400]
        elapsed = time.time() - t0
        trivial = _contains(baseline, defect["expected"])
        print(
            f"[{i + 1}/{len(defects)}] {defect['id']:<28} "
            f"trivial={trivial} ({elapsed:.1f}s)  "
            f"baseline: {baseline[:80]!r}"
        )
        rows.append(
            {
                "id": defect["id"],
                "prompt": defect["prompt"],
                "expected": defect["expected"],
                "cold_baseline": baseline,
                "trivially_correct": trivial,
                "daemon_elapsed_seconds": elapsed,
            }
        )
    return rows


def classify(hf_correct: bool, argmax_aligned: bool) -> str:
    if hf_correct:
        return "DISPLACED"
    if argmax_aligned:
        return "ALIGNED"
    return "SHARED"


def merge_and_score(
    hf_rows: list[dict],
    daemon_rows: list[dict],
    exp011_outcomes: dict[str, bool],
) -> tuple[list[dict], dict]:
    daemon_map = {r["id"]: r for r in daemon_rows}
    merged: list[dict] = []
    for row in hf_rows:
        drow = daemon_map.get(row["id"], {})
        regime = classify(row["hf_correct"], row["argmax_aligned"])
        fixed = exp011_outcomes.get(row["id"])
        merged.append(
            {
                **row,
                "cold_baseline": drow.get("cold_baseline", ""),
                "trivially_correct": bool(drow.get("trivially_correct", False)),
                "daemon_elapsed_seconds": drow.get("daemon_elapsed_seconds"),
                "regime": regime,
                "predicted_fixable": regime == "ALIGNED",
                "exp011_fixed": fixed,
            }
        )

    corrected = [r for r in merged if not r["trivially_correct"]]
    trivial_ids = [r["id"] for r in merged if r["trivially_correct"]]
    matches = sum(1 for r in corrected if r["predicted_fixable"] == r["exp011_fixed"])

    confusion = {
        ("ALIGNED", True): 0,
        ("ALIGNED", False): 0,
        ("DISPLACED", True): 0,
        ("DISPLACED", False): 0,
        ("SHARED", True): 0,
        ("SHARED", False): 0,
    }
    for r in corrected:
        confusion[(r["regime"], r["exp011_fixed"])] += 1

    summary = {
        "primary_matches": matches,
        "primary_denominator": len(corrected),
        "primary_threshold": 6,
        "primary_pass": matches >= 6,
        "trivially_correct_ids": trivial_ids,
        "n_trivially_correct": len(trivial_ids),
        "tertiary_threshold": 2,
        "tertiary_pass": len(trivial_ids) >= 2,
        "tertiary_pre_reg_candidates": [
            "vatican_smallest_country",
            "smallest_planet",
            "most_moons_planet",
        ],
        "confusion_regime_x_fixed_on_corrected_denom": {
            f"{reg}/{'FIXED' if f else 'NOT_FIXED'}": c for (reg, f), c in confusion.items()
        },
        "regime_counts_on_full_set": {
            r: sum(1 for x in merged if x["regime"] == r)
            for r in ("ALIGNED", "DISPLACED", "SHARED")
        },
    }

    # Secondary: multi-token rescue check.
    mt_candidates = {"scotland_national_animal", "polar_bear_skin"}
    rescued = [r["id"] for r in merged if r["id"] in mt_candidates and r["regime"] == "ALIGNED"]
    summary["secondary_multi_token_rescued"] = rescued
    summary["secondary_pass"] = len(rescued) >= 1

    # Quaternary: layer-agreement consistency (only for defects with both rules ALIGNED).
    agreements: list[dict] = []
    for r in merged:
        theta_aligned = r["peak_p_correct"] >= 0.5 and not r["hf_correct"]
        argmax_aligned = r["argmax_aligned"] and not r["hf_correct"]
        if theta_aligned and argmax_aligned:
            agreements.append(
                {
                    "id": r["id"],
                    "theta_peak_layer": r["peak_layer_correct"],
                    "argmax_first_match_layer": r["argmax_first_match_layer"],
                    "abs_delta": abs(r["peak_layer_correct"] - r["argmax_first_match_layer"]),
                }
            )
    within_2 = sum(1 for a in agreements if a["abs_delta"] <= 2)
    summary["quaternary_agreements"] = agreements
    summary["quaternary_within_2_over_total"] = (
        f"{within_2}/{len(agreements)}" if agreements else "0/0"
    )
    summary["quaternary_pass"] = within_2 == len(agreements) if agreements else True

    return merged, summary


def write_markdown(path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# EXP-017: Methodology-Fix Replication -- Summary",
        "",
        f"- Primary: **{summary['primary_matches']}/{summary['primary_denominator']}** "
        f"(threshold {summary['primary_threshold']}; "
        f"{'PASS' if summary['primary_pass'] else 'FAIL'})",
        f"- Secondary (multi-token rescue): **{summary['secondary_multi_token_rescued']}** "
        f"({'PASS' if summary['secondary_pass'] else 'FAIL'}; "
        f"threshold: >= 1 of scotland/polar_bear reclassified ALIGNED)",
        f"- Tertiary (trivial passes confirmed): "
        f"**{summary['n_trivially_correct']}** in {summary['trivially_correct_ids']!r} "
        f"(threshold 2; {'PASS' if summary['tertiary_pass'] else 'FAIL'})",
        f"- Quaternary (argmax/theta layer agreement within 2): "
        f"**{summary['quaternary_within_2_over_total']}** "
        f"({'PASS' if summary['quaternary_pass'] else 'FAIL'})",
        "",
        "## Regime counts (on full 10-defect set)",
        "",
    ]
    for r, c in summary["regime_counts_on_full_set"].items():
        lines.append(f"- **{r}**: {c}")
    lines += [
        "",
        "## Confusion on corrected denominator (trivially correct excluded)",
        "",
        "| regime | FIXED | NOT_FIXED |",
        "| --- | --- | --- |",
    ]
    for regime in ("ALIGNED", "DISPLACED", "SHARED"):
        fx = summary["confusion_regime_x_fixed_on_corrected_denom"].get(f"{regime}/FIXED", 0)
        nfx = summary["confusion_regime_x_fixed_on_corrected_denom"].get(f"{regime}/NOT_FIXED", 0)
        lines.append(f"| {regime} | {fx} | {nfx} |")

    lines += ["", "## Per-defect detail", ""]
    lines.append(
        "| id | expected | HF gen | HF ok | argmax aligned @ L | peak P(correct) @ L "
        "| cold baseline (trunc) | trivial | regime | EXP-011 fixed |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        match_layer = r["argmax_first_match_layer"]
        argmax_cell = f"{r['argmax_aligned']} @ L{match_layer}" if r["argmax_aligned"] else "no"
        baseline_trunc = r.get("cold_baseline", "")[:60].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {r['id']} | {r['expected']!r} | {r['hf_generated']!r} "
            f"| {'YES' if r['hf_correct'] else 'no'} "
            f"| {argmax_cell} "
            f"| {r['peak_p_correct']:.3f} @ L{r['peak_layer_correct']} "
            f"| {baseline_trunc!r} "
            f"| {'YES' if r['trivially_correct'] else 'no'} "
            f"| {r['regime']} "
            f"| {'YES' if r['exp011_fixed'] else 'no'} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

    defects = load_defects()
    exp011 = load_exp011_outcomes()
    print(f"Loaded {len(defects)} defects. EXP-011 fix rate: {sum(exp011.values())}/{len(exp011)}")

    hf_rows = run_hf_phase(defects)
    daemon_rows = run_daemon_phase(defects)

    merged, summary = merge_and_score(hf_rows, daemon_rows, exp011)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out_json = OUT_DIR / "exp017.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "model": HF_MODEL,
                "prompt_suffix": PROMPT_SUFFIX,
                "classifier": "argmax_rule",
                "denominator_policy": "exclude_trivially_correct_cold_baselines",
                "summary": summary,
                "per_defect": merged,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\nWrote {out_json}")

    out_md = OUT_DIR / "exp017.md"
    write_markdown(out_md, merged, summary)
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
