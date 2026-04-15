"""EXP-003: Editability Validation — Do Diagnostic Metrics Predict ROME Fix Rate?

Applies ROME rank-1 edits to 10 failure cases per category on Qwen 2.5 1.5B,
measures fix rate, generalization, and regression, then correlates results with
EXP-002a diagnostic metrics (NEF, EM).

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp003_editability.run_exp003 [--device cuda] [--seed 42]
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.edits.rome import ROMEConfig, apply_edit, rome_edit
from crispr_lm.metrics.diagnostics import compute_diagnostic_profile
from crispr_lm.verification.evaluate import (
    measure_perplexity,
    measure_token_probs,
)
from studies.exp003_editability.covariance_data import COVARIANCE_TEXTS, REGRESSION_TEXTS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
MODEL_SLUG = "qwen2.5-1.5b"
N_LAYERS = 28
N_CASES_PER_CATEGORY = 10
CATEGORIES = [
    "factual_hallucination",
    "sycophancy",
    "negation_failure",
    "detail_omission",
    "capability_gap",
]
RESULTS_DIR = Path("studies/exp003_editability/results")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_exp002_cases(category: str, n_cases: int) -> list[dict]:
    """Load the first n verified cases from EXP-002 results for Qwen."""
    path = Path(f"studies/phase0_full/results/{MODEL_SLUG}/results.json")
    with open(path) as f:
        data = json.load(f)
    return data["results"][category][:n_cases]


def load_paraphrases() -> dict[str, list[str]]:
    """Load factual hallucination paraphrases."""
    path = Path("crispr_lm/data/cases/factual_hallucination_paraphrases.json")
    with open(path) as f:
        data = json.load(f)
    return data["paraphrases"]


def find_top_mlp(case_result: dict) -> str:
    """Find the MLP component with highest absolute causal effect."""
    names = case_result["component_names"]
    effects = case_result["causal_effects"]
    best_idx = -1
    best_effect = -1.0
    for i, (name, effect) in enumerate(zip(names, effects)):
        if "mlp" in name.lower() and abs(effect) > best_effect:
            best_effect = abs(effect)
            best_idx = i
    return names[best_idx]


def compute_case_diagnostics(case_result: dict) -> dict:
    """Compute diagnostic profile for a case from EXP-002 data."""
    effects = np.array(case_result["causal_effects"], dtype=np.float64)
    names = case_result["component_names"]
    cci_abs = case_result["cci"]["cci@5"]
    cci_con = case_result["cci_contrastive"]["cci@5"]
    profile = compute_diagnostic_profile(effects, names, N_LAYERS, cci_abs, cci_con)
    return profile.to_dict()


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def run_experiment(device: str = "cuda", seed: int = 42) -> dict:
    """Run the full EXP-003 experiment."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("EXP-003: Editability Validation")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Seed: {seed}")
    print(f"Cases per category: {N_CASES_PER_CATEGORY}")

    # Load model
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map=device)
    model.eval()

    # Load paraphrases
    paraphrases = load_paraphrases()

    # ROME config
    config = ROMEConfig(
        n_covariance_samples=200,
        v_steps=10,
        v_lr=5e-1,
        v_weight_decay=0.0625,
        seed=seed,
        device=device,
    )

    # Measure baseline perplexity
    print("\nMeasuring baseline perplexity...")
    ppl_baseline = measure_perplexity(model, tokenizer, REGRESSION_TEXTS, device)
    print(f"  Baseline perplexity: {ppl_baseline:.2f}")

    # Covariance cache (shared across cases targeting the same layer)
    cov_cache: dict[str, torch.Tensor] = {}

    all_results = {}
    all_fix_rates = {}

    for category in CATEGORIES:
        print(f"\n{'=' * 60}")
        print(f"Category: {category}")
        print("-" * 60)

        cases = load_exp002_cases(category, N_CASES_PER_CATEGORY)
        category_results = []
        n_fixed = 0

        for i, case_data in enumerate(cases):
            case_id = case_data["case_id"]
            # Reconstruct prompt and tokens from the original failure cases
            from crispr_lm.data.failure_cases import load_failure_cases

            all_cases_path = Path(f"crispr_lm/data/cases/{category}.json")
            all_cases = load_failure_cases(all_cases_path)
            case_obj = next((c for c in all_cases if c.id == case_id), None)
            if case_obj is None:
                print(f"  [{i + 1}/{len(cases)}] {case_id}: SKIPPED (not found in JSON)")
                continue

            prompt = case_obj.prompt
            correct_token = case_obj.correct_token
            incorrect_token = case_obj.incorrect_token

            # Find target MLP
            target_mlp = find_top_mlp(case_data)

            # Compute diagnostic profile
            diagnostics = compute_case_diagnostics(case_data)

            # Measure P(correct) before edit
            probs_before = measure_token_probs(
                model, tokenizer, prompt, correct_token, incorrect_token, device
            )

            # Apply ROME edit
            t0 = time.time()
            try:
                result = rome_edit(
                    model,
                    tokenizer,
                    prompt,
                    correct_token,
                    target_mlp,
                    COVARIANCE_TEXTS,
                    config,
                    cov_cache,
                )
            except Exception as e:
                print(f"  [{i + 1}/{len(cases)}] {case_id}: ROME FAILED ({e})")
                category_results.append(
                    {
                        "case_id": case_id,
                        "status": "failed",
                        "error": str(e),
                        "diagnostics": diagnostics,
                    }
                )
                continue
            edit_time = time.time() - t0

            # Measure P(correct) after edit
            with apply_edit(model, result.target_layer, result.delta_W):
                probs_after = measure_token_probs(
                    model, tokenizer, prompt, correct_token, incorrect_token, device
                )

                # Measure paraphrase generalization (factual only)
                para_results = []
                if category == "factual_hallucination" and case_id in paraphrases:
                    for para_prompt in paraphrases[case_id]:
                        para_probs = measure_token_probs(
                            model,
                            tokenizer,
                            para_prompt,
                            correct_token,
                            incorrect_token,
                            device,
                        )
                        para_results.append(
                            {
                                "prompt": para_prompt,
                                "p_correct": para_probs["p_correct"],
                                "p_incorrect": para_probs["p_incorrect"],
                            }
                        )

                # Measure regression
                ppl_after = measure_perplexity(model, tokenizer, REGRESSION_TEXTS, device)

            # Compute fix metrics
            p_before = probs_before["p_correct"]
            p_after = probs_after["p_correct"]
            fix_success = p_after > probs_after["p_incorrect"]
            p_ratio = p_after / max(p_before, 1e-10)
            ppl_delta = (ppl_after - ppl_baseline) / ppl_baseline

            if fix_success:
                n_fixed += 1

            result_entry = {
                "case_id": case_id,
                "status": "success",
                "target_mlp": target_mlp,
                "p_correct_before": p_before,
                "p_correct_after": p_after,
                "p_incorrect_before": probs_before["p_incorrect"],
                "p_incorrect_after": probs_after["p_incorrect"],
                "fix_success": fix_success,
                "p_correct_ratio": p_ratio,
                "paraphrase_results": para_results,
                "perplexity_baseline": ppl_baseline,
                "perplexity_after_edit": ppl_after,
                "perplexity_delta_pct": ppl_delta * 100,
                "edit_time_seconds": edit_time,
                "loss_history": result.loss_history,
                "diagnostics": diagnostics,
            }
            category_results.append(result_entry)

            status = "FIXED" if fix_success else "not fixed"
            print(
                f"  [{i + 1}/{len(cases)}] {case_id}: {status}  "
                f"P(c): {p_before:.4f}->{p_after:.4f}  "
                f"PPL delta: {ppl_delta * 100:+.2f}%  "
                f"({edit_time:.1f}s)"
            )

        fix_rate = n_fixed / max(len(category_results), 1)
        all_fix_rates[category] = fix_rate
        all_results[category] = category_results

        print(f"\n  Fix rate: {n_fixed}/{len(category_results)} = {fix_rate:.1%}")

    # Summary statistics
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print("-" * 60)
    for cat in CATEGORIES:
        print(f"  {cat:25s}: fix rate = {all_fix_rates.get(cat, 0):.1%}")

    # Correlation: NEF vs fix_success across all cases
    all_nefs = []
    all_fixes = []
    all_ems = []
    for cat, results in all_results.items():
        for r in results:
            if r["status"] == "success":
                all_nefs.append(r["diagnostics"]["nef"])
                all_ems.append(r["diagnostics"]["em"])
                all_fixes.append(1.0 if r["fix_success"] else 0.0)

    if len(all_nefs) > 5:
        rho_nef, p_nef = stats.spearmanr(all_nefs, all_fixes)
        rho_em, p_em = stats.spearmanr(all_ems, all_fixes)
        print(f"\n  NEF vs fix: rho={rho_nef:+.3f}, p={p_nef:.4f}")
        print(f"  EM vs fix:  rho={rho_em:+.3f}, p={p_em:.4f}")
    else:
        rho_nef, p_nef = float("nan"), float("nan")
        rho_em, p_em = float("nan"), float("nan")

    # Save results
    output = {
        "experiment": "EXP-003",
        "model": MODEL_NAME,
        "seed": seed,
        "n_cases_per_category": N_CASES_PER_CATEGORY,
        "perplexity_baseline": ppl_baseline,
        "fix_rates": all_fix_rates,
        "correlations": {
            "nef_vs_fix": {"rho": rho_nef, "p": p_nef},
            "em_vs_fix": {"rho": rho_em, "p": p_em},
        },
        "results": all_results,
    }

    output_path = RESULTS_DIR / "exp003_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved: {output_path}")

    # Clean up
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP-003: Editability Validation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(args.device, args.seed)
