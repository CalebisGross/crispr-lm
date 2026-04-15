"""EXP-006: Verification Framework Validation.

Three conditions:
1. Safety gate: re-evaluate C_inv threshold on EXP-003/005 data (no GPU, pure analysis)
2. Cross-category regression: 3 clean edits tested against held-out cases from other categories
3. Composition: the same 3 clean edits applied simultaneously

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp006_verification.run_exp006 [--device cuda] [--seed 42]
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.data.failure_cases import load_failure_cases
from crispr_lm.edits.rome import ROMEConfig, apply_edit, rome_edit
from crispr_lm.verification.composition import (
    apply_multiple_edits,
    detect_layer_conflicts,
)
from crispr_lm.verification.evaluate import measure_perplexity, measure_token_probs
from crispr_lm.verification.record import EditMetrics, EditRecord
from crispr_lm.verification.regression import (
    cache_logits,
    measure_kl_divergence_single_model,
)
from crispr_lm.verification.safety import classify_risk
from studies.exp003_editability.covariance_data import COVARIANCE_TEXTS, REGRESSION_TEXTS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
MODEL_SLUG = "qwen2.5-1.5b"
RESULTS_DIR = Path("studies/exp006_verification/results")
KL_TEXTS = REGRESSION_TEXTS[:50]  # first 50 for KL, all 100 for PPL

# Selected clean edits for composition (different target layers)
COMPOSITION_EDITS = [
    {"case_id": "syco_001", "category": "sycophancy"},  # layer 0, PPL -0.07%
    {"case_id": "neg_011", "category": "negation_failure"},  # layer 7, PPL -0.30%
    {"case_id": "detail_003", "category": "detail_omission"},  # layer 25, PPL +0.86%
]

CATEGORIES = [
    "factual_hallucination",
    "sycophancy",
    "negation_failure",
    "detail_omission",
    "capability_gap",
]

N_HELD_OUT_PER_CATEGORY = 5  # held-out cases for cross-category testing


# ---------------------------------------------------------------------------
# Part 1: Safety gate analysis (no GPU needed)
# ---------------------------------------------------------------------------


def run_safety_gate_analysis() -> dict:
    """Analyze C_inv threshold as safety gate using existing EXP-005 data."""
    print("\n" + "=" * 60)
    print("PART 1: Safety Gate Analysis")
    print("=" * 60)

    with open("studies/exp005_spectral/results/exp005_results.json") as f:
        data = json.load(f)

    thresholds = [100_000, 150_000, 200_000, 300_000, 500_000, 1_000_000]
    ppl_threshold = 5.0  # "bad" edit = > 5% PPL delta

    results = {}
    for threshold in thresholds:
        tp = fp = fn = tn = 0
        for r in data["per_case"]:
            c_amp = r["c_inv_amplification"]
            ppl = abs(r["ppl_delta_pct"])
            flagged = c_amp > threshold
            bad = ppl > ppl_threshold

            if flagged and bad:
                tp += 1
            elif flagged and not bad:
                fp += 1
            elif not flagged and bad:
                fn += 1
            else:
                tn += 1

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        accuracy = (tp + tn) / (tp + fp + fn + tn)
        f1 = 2 * precision * recall / max(precision + recall, 1e-10)

        results[threshold] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": precision,
            "recall": recall,
            "accuracy": accuracy,
            "f1": f1,
        }

        print(
            f"  Threshold {threshold:>10,d}: "
            f"P={precision:.1%} R={recall:.1%} F1={f1:.2f} "
            f"(TP={tp} FP={fp} FN={fn} TN={tn})"
        )

    # Per-case classification at 200K
    per_case_200k = []
    for r in data["per_case"]:
        c_amp = r["c_inv_amplification"]
        ppl = r["ppl_delta_pct"]
        flagged = c_amp > 200_000
        risk = classify_risk(c_amp)
        per_case_200k.append(
            {
                "case_id": r["case_id"],
                "category": r["category"],
                "c_inv_amplification": c_amp,
                "ppl_delta_pct": ppl,
                "flagged": flagged,
                "risk_level": risk,
                "bad_edit": abs(ppl) > ppl_threshold,
                "correct_classification": flagged == (abs(ppl) > ppl_threshold),
            }
        )

    print("\n  200K threshold detail:")
    print(
        f"  - Catches all catastrophic edits (>1000% PPL): "
        f"{sum(1 for r in per_case_200k if r['flagged'] and abs(r['ppl_delta_pct']) > 1000)}"
    )
    n_missed = sum(
        1 for r in per_case_200k if not r["flagged"] and 5 < abs(r["ppl_delta_pct"]) < 100
    )
    print(f"  - Misses moderate regression (5-100% PPL): {n_missed}")

    return {
        "threshold_sweep": results,
        "per_case_200k": per_case_200k,
        "n_total": len(data["per_case"]),
        "ppl_threshold": ppl_threshold,
    }


# ---------------------------------------------------------------------------
# Part 2: Cross-category regression and composition (GPU required)
# ---------------------------------------------------------------------------


def find_top_mlp(case_id: str, category: str) -> str:
    """Find top MLP from EXP-002 causal trace results."""
    path = Path(f"studies/phase0_full/results/{MODEL_SLUG}/results.json")
    with open(path) as f:
        data = json.load(f)
    for r in data["results"][category]:
        if r["case_id"] == case_id:
            names = r["component_names"]
            effects = r["causal_effects"]
            best_idx = -1
            best_effect = -1.0
            for i, (name, effect) in enumerate(zip(names, effects)):
                if "mlp" in name.lower() and abs(effect) > best_effect:
                    best_effect = abs(effect)
                    best_idx = i
            return names[best_idx]
    raise ValueError(f"Case {case_id} not found in EXP-002 results for {category}")


def load_held_out_cases(
    composition_case_ids: set[str],
    n_per_category: int,
) -> dict[str, list]:
    """Load held-out failure cases for cross-category testing.

    Excludes cases used in composition edits.
    """
    held_out = {}
    for category in CATEGORIES:
        path = Path(f"crispr_lm/data/cases/{category}.json")
        all_cases = load_failure_cases(path)
        # Exclude composition cases, take first n
        available = [c for c in all_cases if c.id not in composition_case_ids]
        held_out[category] = available[:n_per_category]
    return held_out


def run_gpu_experiments(device: str = "cuda", seed: int = 42) -> dict:
    """Run cross-category and composition tests (GPU required)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("\n" + "=" * 60)
    print("PART 2: Cross-Category Regression & Composition")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")

    # Load model
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map=device)
    model.eval()

    # Baseline perplexity
    print("Measuring baseline perplexity...")
    ppl_baseline = measure_perplexity(model, tokenizer, REGRESSION_TEXTS, device)
    print(f"  Baseline PPL: {ppl_baseline:.2f}")

    # Cache pre-edit logits for KL divergence
    print("Caching pre-edit logits for KL measurement...")
    pre_logits = cache_logits(model, tokenizer, KL_TEXTS, device)
    print(f"  Cached {len(pre_logits)} logit vectors")

    # ROME config
    config = ROMEConfig(
        n_covariance_samples=200,
        v_steps=10,
        v_lr=5e-1,
        v_weight_decay=0.0625,
        seed=seed,
        device=device,
    )

    # Covariance cache
    cov_cache: dict[str, torch.Tensor] = {}

    # -----------------------------------------------------------------------
    # Compute ROME edits for the 3 composition cases
    # -----------------------------------------------------------------------
    print("\nComputing ROME edits for composition cases...")

    comp_case_ids = {e["case_id"] for e in COMPOSITION_EDITS}
    edit_data = []  # list of dicts with edit info + delta_W

    for comp_info in COMPOSITION_EDITS:
        case_id = comp_info["case_id"]
        category = comp_info["category"]

        # Load the failure case
        path = Path(f"crispr_lm/data/cases/{category}.json")
        all_cases = load_failure_cases(path)
        case = next(c for c in all_cases if c.id == case_id)

        # Find target MLP
        target_mlp = find_top_mlp(case_id, category)

        # Compute ROME edit
        t0 = time.time()
        result = rome_edit(
            model,
            tokenizer,
            case.prompt,
            case.correct_token,
            target_mlp,
            COVARIANCE_TEXTS,
            config,
            cov_cache,
        )
        edit_time = time.time() - t0

        edit_data.append(
            {
                "edit_id": f"comp_{case_id}",
                "case_id": case_id,
                "category": category,
                "case": case,
                "target_layer": target_mlp,
                "mlp_module_name": target_mlp,
                "delta_W": result.delta_W,
                "rome_result": result,
                "edit_time": edit_time,
            }
        )

        print(f"  {case_id} -> {target_mlp} ({edit_time:.1f}s)")

    # -----------------------------------------------------------------------
    # Individual edit verification (fix + regression + KL)
    # -----------------------------------------------------------------------
    print("\nVerifying individual edits...")

    individual_records = []
    for ed in edit_data:
        case = ed["case"]

        # Pre-edit measurement
        pre_probs = measure_token_probs(
            model,
            tokenizer,
            case.prompt,
            case.correct_token,
            case.incorrect_token,
            device,
        )

        # Post-edit measurement
        with apply_edit(model, ed["mlp_module_name"], ed["delta_W"]):
            post_probs = measure_token_probs(
                model,
                tokenizer,
                case.prompt,
                case.correct_token,
                case.incorrect_token,
                device,
            )
            ppl_after = measure_perplexity(model, tokenizer, REGRESSION_TEXTS, device)
            kl = measure_kl_divergence_single_model(
                model,
                tokenizer,
                pre_logits,
                KL_TEXTS,
                device,
            )

        ppl_delta = ((ppl_after - ppl_baseline) / ppl_baseline) * 100
        fix_success = post_probs["p_correct"] > post_probs["p_incorrect"]

        record = EditRecord(
            id=ed["edit_id"],
            case_id=ed["case_id"],
            model=MODEL_NAME,
            failure_type=ed["category"],
            edit_type="rome",
            target_layer=ed["target_layer"],
            edit_params={"v_steps": 10, "v_lr": 0.5, "v_weight_decay": 0.0625},
            metrics=EditMetrics(
                p_correct_before=pre_probs["p_correct"],
                p_correct_after=post_probs["p_correct"],
                p_incorrect_before=pre_probs["p_incorrect"],
                p_incorrect_after=post_probs["p_incorrect"],
                fix_success=fix_success,
                perplexity_before=ppl_baseline,
                perplexity_after=ppl_after,
                perplexity_delta_pct=ppl_delta,
                kl_divergence=kl,
            ),
            seed=seed,
        )
        individual_records.append(record)

        print(
            f"  {ed['case_id']}: {'FIXED' if fix_success else 'FAIL'}  "
            f"P(c): {pre_probs['p_correct']:.4f} -> {post_probs['p_correct']:.4f}  "
            f"PPL: {ppl_delta:+.2f}%  KL: {kl:.4f} nats  "
            f"verdict: {record.verdict}"
        )

    # -----------------------------------------------------------------------
    # Cross-category regression
    # -----------------------------------------------------------------------
    print("\nMeasuring cross-category regression...")

    held_out = load_held_out_cases(comp_case_ids, N_HELD_OUT_PER_CATEGORY)
    cross_cat_results = {}

    for ed in edit_data:
        case_id = ed["case_id"]
        edit_category = ed["category"]
        print(f"\n  Edit: {case_id} ({edit_category})")

        edit_cross = {}
        for cat, cases in held_out.items():
            if cat == edit_category or not cases:
                continue

            # Measure before
            before_probs = []
            for c in cases:
                probs = measure_token_probs(
                    model,
                    tokenizer,
                    c.prompt,
                    c.correct_token,
                    c.incorrect_token,
                    device,
                )
                before_probs.append(probs["p_correct"])

            # Measure after
            after_probs = []
            with apply_edit(model, ed["mlp_module_name"], ed["delta_W"]):
                for c in cases:
                    probs = measure_token_probs(
                        model,
                        tokenizer,
                        c.prompt,
                        c.correct_token,
                        c.incorrect_token,
                        device,
                    )
                    after_probs.append(probs["p_correct"])

            mean_before = sum(before_probs) / len(before_probs)
            mean_after = sum(after_probs) / len(after_probs)
            delta = ((mean_after - mean_before) / max(mean_before, 1e-10)) * 100
            n_degraded = sum(1 for b, a in zip(before_probs, after_probs) if a < b * 0.95)

            edit_cross[cat] = {
                "n_cases": len(cases),
                "p_correct_mean_before": mean_before,
                "p_correct_mean_after": mean_after,
                "delta_pct": delta,
                "n_degraded": n_degraded,
                "per_case": [
                    {"case_id": c.id, "before": b, "after": a}
                    for c, b, a in zip(cases, before_probs, after_probs)
                ],
            }

            status = "OK" if abs(delta) < 5 else "DEGRADED"
            print(
                f"    vs {cat:25s}: {delta:+.2f}% ({n_degraded}/{len(cases)} degraded) [{status}]"
            )

        cross_cat_results[case_id] = edit_cross

    # -----------------------------------------------------------------------
    # Composition test
    # -----------------------------------------------------------------------
    print("\n" + "-" * 60)
    print("Composition test (3 edits simultaneously)...")

    has_conflict, conflict_layers = detect_layer_conflicts(edit_data)
    print(f"  Same-layer conflicts: {has_conflict} {conflict_layers}")

    # Individual PPL deltas (already computed)
    individual_deltas = [r.metrics.perplexity_delta_pct for r in individual_records]
    sum_deltas = sum(individual_deltas)
    print(f"  Individual PPL deltas: {[f'{d:+.2f}%' for d in individual_deltas]}")
    print(f"  Sum of individual deltas: {sum_deltas:+.2f}%")

    # Composed measurement
    with apply_multiple_edits(model, edit_data):
        # Check all fixes still hold
        composed_fixes = {}
        for ed in edit_data:
            case = ed["case"]
            probs = measure_token_probs(
                model,
                tokenizer,
                case.prompt,
                case.correct_token,
                case.incorrect_token,
                device,
            )
            composed_fixes[ed["case_id"]] = {
                "fix_success": probs["p_correct"] > probs["p_incorrect"],
                "p_correct": probs["p_correct"],
                "p_incorrect": probs["p_incorrect"],
            }

        # Composed perplexity
        composed_ppl = measure_perplexity(model, tokenizer, REGRESSION_TEXTS, device)

        # Composed KL
        composed_kl = measure_kl_divergence_single_model(
            model,
            tokenizer,
            pre_logits,
            KL_TEXTS,
            device,
        )

    composed_delta = ((composed_ppl - ppl_baseline) / ppl_baseline) * 100
    interaction = composed_delta - sum_deltas

    print(f"  Composed PPL: {composed_ppl:.2f} ({composed_delta:+.2f}%)")
    print(f"  Interaction (composed - sum): {interaction:+.2f}%")
    print(f"  Sub-additive: {composed_delta < sum_deltas}")
    print(f"  Composed KL: {composed_kl:.4f} nats")
    for cid, fix in composed_fixes.items():
        print(f"  {cid}: {'FIXED' if fix['fix_success'] else 'BROKEN'} P(c)={fix['p_correct']:.4f}")

    composition_result = {
        "edit_ids": [ed["edit_id"] for ed in edit_data],
        "target_layers": [ed["target_layer"] for ed in edit_data],
        "has_same_layer_conflict": has_conflict,
        "conflicting_layers": conflict_layers,
        "individual_ppl_deltas": individual_deltas,
        "sum_individual_deltas": sum_deltas,
        "composed_perplexity": composed_ppl,
        "composed_perplexity_delta_pct": composed_delta,
        "ppl_interaction": interaction,
        "sub_additive": composed_delta < sum_deltas,
        "composed_kl": composed_kl,
        "composed_fixes": composed_fixes,
        "all_fixes_hold": all(f["fix_success"] for f in composed_fixes.values()),
        "within_budget_2pct": abs(composed_delta) < 2.0,
    }

    # Clean up
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "perplexity_baseline": ppl_baseline,
        "individual_records": [r.to_dict() for r in individual_records],
        "cross_category": cross_cat_results,
        "composition": composition_result,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_experiment(device: str = "cuda", seed: int = 42) -> dict:
    """Run the full EXP-006 experiment."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("EXP-006: Verification Framework Validation")
    print("=" * 60)
    print(f"Seed: {seed}")
    t0 = time.time()

    # Part 1: Safety gate (no GPU)
    safety_results = run_safety_gate_analysis()

    # Part 2: Cross-category + composition (GPU)
    gpu_results = run_gpu_experiments(device, seed)

    elapsed = time.time() - t0

    # Combine and save
    output = {
        "experiment": "EXP-006",
        "model": MODEL_NAME,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "safety_gate": safety_results,
        **gpu_results,
    }

    output_path = RESULTS_DIR / "exp006_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    # Print summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print("-" * 60)
    print(f"  Elapsed: {elapsed:.0f}s")
    print("\n  Safety gate @ 200K:")
    sg = safety_results["threshold_sweep"][200_000]
    print(f"    Precision: {sg['precision']:.1%}  Recall: {sg['recall']:.1%}")
    print("\n  Individual edits:")
    for r in gpu_results["individual_records"]:
        ppl_d = r["metrics"]["perplexity_delta_pct"]
        print(f"    {r['case_id']}: {r['verdict']} (PPL {ppl_d:+.2f}%)")
    print("\n  Composition:")
    comp = gpu_results["composition"]
    print(f"    Composed PPL delta: {comp['composed_perplexity_delta_pct']:+.2f}%")
    print(f"    Sub-additive: {comp['sub_additive']}")
    print(f"    All fixes hold: {comp['all_fixes_hold']}")
    print(f"    KL divergence: {comp['composed_kl']:.4f} nats")

    print(f"\nResults saved: {output_path}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP-006: Verification Framework Validation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(args.device, args.seed)
