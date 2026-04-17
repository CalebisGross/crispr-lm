"""EXP-018: Train-eval prompt mismatch as the fix-success mechanism.

HF-only pattern-match experiment. For each defect, probe HF under BOTH
EXP-011 training-prompt formats (not the evaluation suffix used in
EXP-015/017) and check whether the lens argmax ever commits to the
expected answer's first token.

Pattern under test (pre-registered):
    ARGMAX_COMMIT_TRAIN := (probe_A_commits OR probe_B_commits)
    Expected:
      scotland, polar_bear, smallest_bone      -> ARGMAX_COMMIT_TRAIN True
      france, octopus, squid, food              -> ARGMAX_COMMIT_TRAIN False
    7/7 match => CONFIRMED; 6/7 => INCONCLUSIVE; <=5/7 => REFUTED.

Probes (exact strings used in crispr_lm.pipeline._build_training_data):
    A: f"{defect_prompt}\\nThe answer is "
    B: f"Q: {defect_prompt}\\nA: "

Usage:
    systemctl --user stop mnemonic      # free VRAM
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp018_train_prompt.run_exp018 2>&1 | \\
        tee studies/exp018_train_prompt/results/run.log
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.diagnosis.logit_lens import _first_token_id, logit_lens

HF_MODEL = "google/gemma-4-E2B-it"
DEVICE = "cuda"

HERE = Path(__file__).parent
DEFECTS_JSON = HERE.parent / "exp011_defect_sweep" / "defects.json"
EXP011_RESULTS_JSON = HERE.parent / "exp011_defect_sweep" / "results" / "exp011_sweep.json"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Partitions (pre-registered).
GENUINE_FIXES = {"scotland_national_animal", "polar_bear_skin", "smallest_bone"}
GENUINE_NON_FIXES = {"france_time_zones", "octopus_hearts", "squid_hearts", "food_never_spoils"}
TRIVIAL_OR_CONFOUNDED = {"vatican_smallest_country", "smallest_planet", "most_moons_planet"}


def _safe_leading_token(text: str) -> str:
    return text if text.startswith(" ") else " " + text


def load_defects() -> list[dict]:
    with open(DEFECTS_JSON) as f:
        return json.load(f)["defects"]


def load_exp011_outcomes() -> dict[str, bool]:
    with open(EXP011_RESULTS_JSON) as f:
        data = json.load(f)
    return {entry["id"]: bool(entry["fixed"]) for entry in data["per_defect"]}


def probe_a_prompt(defect_prompt: str) -> str:
    # Strip any "Answer with just the number." suffix that leaked in from
    # defects.json; training context uses the bare question.
    clean = defect_prompt.replace(" Answer with just the number.", "").rstrip()
    return f"{clean}\nThe answer is "


def probe_b_prompt(defect_prompt: str) -> str:
    clean = defect_prompt.replace(" Answer with just the number.", "").rstrip()
    return f"Q: {clean}\nA: "


@torch.no_grad()
def hf_greedy_generate(model, tokenizer, prompt: str, *, max_new_tokens: int = 8) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    gen = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    new_tokens = gen[0][inputs.input_ids.shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def argmax_commit(top_tokens: list[str], target: str) -> tuple[bool, int]:
    t = target.strip()
    if not t:
        return False, -1
    for layer, tok in enumerate(top_tokens):
        if tok.strip() == t:
            return True, layer
    return False, -1


def probe(model, tokenizer, defect: dict, prompt: str, *, label: str) -> dict:
    t0 = time.time()
    correct_probe = _safe_leading_token(defect["expected"])
    wrong_probe = _safe_leading_token(defect["wrong"])
    _, correct_tok_str = _first_token_id(tokenizer, correct_probe)

    lens = logit_lens(model, tokenizer, prompt, [correct_probe, wrong_probe])
    committed, first_layer = argmax_commit(lens.top_tokens, correct_tok_str)
    generated = hf_greedy_generate(model, tokenizer, prompt)

    p_correct = lens.probs[correct_probe]
    peak_p_correct = float(max(p_correct))
    peak_layer = int(p_correct.index(peak_p_correct))
    return {
        "probe": label,
        "prompt": prompt,
        "generated": generated,
        "argmax_committed": committed,
        "argmax_first_layer": first_layer,
        "peak_p_correct": peak_p_correct,
        "peak_layer_correct": peak_layer,
        "final_forward_top_token": lens.final_output_token,
        "elapsed_seconds": time.time() - t0,
    }


def main() -> None:
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

    defects = load_defects()
    exp011 = load_exp011_outcomes()
    print(f"Loaded {len(defects)} defects. EXP-011 fix rate {sum(exp011.values())}/{len(exp011)}.")
    print(f"Genuine-fix set ({len(GENUINE_FIXES)}): {sorted(GENUINE_FIXES)}")
    print(f"Genuine-non-fix set ({len(GENUINE_NON_FIXES)}): {sorted(GENUINE_NON_FIXES)}")
    print(f"Trivial/confounded ({len(TRIVIAL_OR_CONFOUNDED)}): {sorted(TRIVIAL_OR_CONFOUNDED)}")

    print(f"\nLoading {HF_MODEL} ...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(HF_MODEL, dtype=torch.float16, device_map=DEVICE)
    model.eval()
    print(f"  loaded in {time.time() - t0:.1f}s")

    rows: list[dict] = []
    for i, defect in enumerate(defects):
        print(f"\n[{i + 1}/{len(defects)}] {defect['id']} (expected={defect['expected']!r})")
        a = probe(model, tokenizer, defect, probe_a_prompt(defect["prompt"]), label="A")
        b = probe(model, tokenizer, defect, probe_b_prompt(defect["prompt"]), label="B")
        argmax_commit_train = a["argmax_committed"] or b["argmax_committed"]
        partition = (
            "genuine_fix"
            if defect["id"] in GENUINE_FIXES
            else "genuine_non_fix"
            if defect["id"] in GENUINE_NON_FIXES
            else "trivial_or_confounded"
        )
        expected_commit = partition == "genuine_fix"
        pattern_match = (
            (argmax_commit_train == expected_commit)
            if partition in ("genuine_fix", "genuine_non_fix")
            else None
        )
        print(
            f"  A: gen={a['generated']!r:>40} "
            f"commit={a['argmax_committed']} @L{a['argmax_first_layer']}"
        )
        print(
            f"  B: gen={b['generated']!r:>40} "
            f"commit={b['argmax_committed']} @L{b['argmax_first_layer']}"
        )
        print(
            f"  ARGMAX_COMMIT_TRAIN={argmax_commit_train}  "
            f"partition={partition}  match={pattern_match}"
        )
        rows.append(
            {
                "id": defect["id"],
                "expected": defect["expected"],
                "wrong": defect["wrong"],
                "partition": partition,
                "probe_a": a,
                "probe_b": b,
                "argmax_commit_train": argmax_commit_train,
                "expected_commit": (
                    expected_commit if partition != "trivial_or_confounded" else None
                ),
                "pattern_match": pattern_match,
                "exp011_fixed": exp011.get(defect["id"]),
            }
        )

    scored = [r for r in rows if r["partition"] in ("genuine_fix", "genuine_non_fix")]
    matches = sum(1 for r in scored if r["pattern_match"])
    a_commits = sum(1 for r in scored if r["probe_a"]["argmax_committed"])
    b_commits = sum(1 for r in scored if r["probe_b"]["argmax_committed"])

    if matches == 7:
        verdict = "CONFIRMED"
    elif matches == 6:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "REFUTED"

    summary = {
        "primary_matches_over_n": f"{matches}/{len(scored)}",
        "verdict": verdict,
        "per_partition_counts": {
            "genuine_fix_committed": sum(
                1 for r in scored if r["partition"] == "genuine_fix" and r["argmax_commit_train"]
            ),
            "genuine_fix_total": sum(1 for r in scored if r["partition"] == "genuine_fix"),
            "genuine_non_fix_committed": sum(
                1
                for r in scored
                if r["partition"] == "genuine_non_fix" and r["argmax_commit_train"]
            ),
            "genuine_non_fix_total": sum(1 for r in scored if r["partition"] == "genuine_non_fix"),
        },
        "probe_a_commits_on_scored": f"{a_commits}/{len(scored)}",
        "probe_b_commits_on_scored": f"{b_commits}/{len(scored)}",
        "trivial_or_confounded_commits": {
            r["id"]: r["argmax_commit_train"]
            for r in rows
            if r["partition"] == "trivial_or_confounded"
        },
    }

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    out_json = OUT_DIR / "exp018.json"
    with open(out_json, "w") as f:
        json.dump(
            {
                "model": HF_MODEL,
                "probes": {"A": "f'{prompt}\\nThe answer is '", "B": "f'Q: {prompt}\\nA: '"},
                "partitions": {
                    "genuine_fix": sorted(GENUINE_FIXES),
                    "genuine_non_fix": sorted(GENUINE_NON_FIXES),
                    "trivial_or_confounded": sorted(TRIVIAL_OR_CONFOUNDED),
                },
                "summary": summary,
                "per_defect": rows,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()
