"""EXP-004: Edit Norm as Regression Predictor.

Re-runs ROME edit computation for all 50 EXP-003 cases to capture weight update
norms. Correlates ||delta_W||_F / ||W||_F with perplexity_delta_pct from EXP-003.

No perplexity measurement — uses saved EXP-003 results as ground truth.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp004_edit_norm.run_exp004 [--device cuda] [--seed 42]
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

from crispr_lm.edits.rome import ROMEConfig, rome_edit
from crispr_lm.tracing.hooks import get_module_by_name
from studies.exp003_editability.covariance_data import COVARIANCE_TEXTS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
CATEGORIES = [
    "factual_hallucination",
    "sycophancy",
    "negation_failure",
    "detail_omission",
    "capability_gap",
]
EXP003_RESULTS = Path("studies/exp003_editability/results/exp003_results.json")
RESULTS_DIR = Path("studies/exp004_edit_norm/results")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_exp003_results() -> dict:
    """Load EXP-003 results for PPL delta ground truth."""
    with open(EXP003_RESULTS) as f:
        return json.load(f)


def load_case_data(category: str, case_id: str):
    """Load failure case definition from JSON. Returns FailureCase or None."""
    from crispr_lm.data.failure_cases import load_failure_cases

    path = Path(f"crispr_lm/data/cases/{category}.json")
    cases = load_failure_cases(path)
    return next((c for c in cases if c.id == case_id), None)


# ---------------------------------------------------------------------------
# Norm computation
# ---------------------------------------------------------------------------


def compute_edit_norms(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    correct_token: str,
    mlp_module_name: str,
    config: ROMEConfig,
    cov_cache: dict[str, torch.Tensor],
) -> dict:
    """Run ROME and capture all norm-related metrics.

    Returns dict with: delta_W_fro, W_fro, norm_ratio, residual_norm,
    k_star_norm, C_inv_k_norm.
    """
    result = rome_edit(
        model,
        tokenizer,
        prompt,
        correct_token,
        mlp_module_name,
        COVARIANCE_TEXTS,
        config,
        cov_cache,
    )

    down_proj = get_module_by_name(model, f"{mlp_module_name}.down_proj")
    W = down_proj.weight.data.float()

    delta_W_fro = torch.linalg.norm(result.delta_W.float()).item()
    W_fro = torch.linalg.norm(W).item()
    norm_ratio = delta_W_fro / W_fro

    # Residual: v* - W @ k* (before covariance scaling)
    residual = result.v_star.float() - W @ result.k_star.float()
    residual_norm = torch.linalg.norm(residual).item()

    k_star_norm = torch.linalg.norm(result.k_star.float()).item()

    return {
        "delta_W_fro": delta_W_fro,
        "W_fro": W_fro,
        "norm_ratio": norm_ratio,
        "residual_norm": residual_norm,
        "k_star_norm": k_star_norm,
        "loss_history": result.loss_history,
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def analyze_results(norm_data: list[dict]) -> dict:
    """Correlate edit norms with PPL deltas and compute statistics."""
    # Extract arrays
    norm_ratios = np.array([d["norm_ratio"] for d in norm_data])
    ppl_deltas = np.array([d["ppl_delta_pct"] for d in norm_data])
    abs_ppl = np.abs(ppl_deltas)
    categories = [d["category"] for d in norm_data]
    residual_norms = np.array([d["residual_norm"] for d in norm_data])

    # Primary: Spearman correlation of norm_ratio vs |PPL delta|
    rho_primary, p_primary = stats.spearmanr(norm_ratios, abs_ppl)

    # Secondary: residual_norm vs |PPL delta|
    rho_residual, p_residual = stats.spearmanr(residual_norms, abs_ppl)

    # Per-category stats
    cat_stats = {}
    unique_cats = sorted(set(categories))
    for cat in unique_cats:
        mask = [c == cat for c in categories]
        cat_norms = norm_ratios[mask]
        cat_ppl = ppl_deltas[mask]
        cat_stats[cat] = {
            "n": int(sum(mask)),
            "norm_ratio_median": float(np.median(cat_norms)),
            "norm_ratio_iqr": [
                float(np.percentile(cat_norms, 25)),
                float(np.percentile(cat_norms, 75)),
            ],
            "ppl_delta_median": float(np.median(cat_ppl)),
        }

    # Kruskal-Wallis: norm_ratio across categories
    cat_groups = [norm_ratios[[c == cat for c in categories]] for cat in unique_cats]
    kw_h, kw_p = stats.kruskal(*cat_groups)

    # Binary classification: can norm_ratio separate clean (<5% PPL) from damaging?
    clean = abs_ppl < 5.0
    n_clean = int(clean.sum())
    n_damaging = len(clean) - n_clean

    # Threshold scan: accuracy at each percentile of norm_ratio
    thresholds_scan = np.percentile(norm_ratios, np.arange(5, 100, 5))
    threshold_results = []
    for t in thresholds_scan:
        preds = norm_ratios < t
        acc = np.mean(preds == clean)
        precision = np.mean(clean[preds]) if preds.sum() > 0 else 0.0
        recall = np.mean(preds[clean]) if clean.sum() > 0 else 0.0
        threshold_results.append(
            {
                "threshold": float(t),
                "accuracy": float(acc),
                "precision": float(precision),
                "recall": float(recall),
            }
        )

    best_by_acc = max(threshold_results, key=lambda x: x["accuracy"])

    return {
        "primary_correlation": {
            "metric": "norm_ratio vs |ppl_delta_pct|",
            "rho": float(rho_primary),
            "p": float(p_primary),
        },
        "secondary_correlation": {
            "metric": "residual_norm vs |ppl_delta_pct|",
            "rho": float(rho_residual),
            "p": float(p_residual),
        },
        "kruskal_wallis": {
            "metric": "norm_ratio across categories",
            "H": float(kw_h),
            "p": float(kw_p),
        },
        "per_category": cat_stats,
        "binary_classification": {
            "n_clean": n_clean,
            "n_damaging": n_damaging,
            "threshold_ppl_pct": 5.0,
            "best_threshold": best_by_acc,
        },
        "threshold_scan": threshold_results,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_experiment(device: str = "cuda", seed: int = 42) -> dict:
    """Run the full EXP-004 experiment."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("EXP-004: Edit Norm as Regression Predictor")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Seed: {seed}")

    # Load EXP-003 results for PPL ground truth
    exp003 = load_exp003_results()
    print(f"EXP-003 baseline PPL: {exp003['perplexity_baseline']:.2f}")

    # Load model
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map=device,
    )
    model.eval()

    config = ROMEConfig(
        n_covariance_samples=200,
        v_steps=10,
        v_lr=5e-1,
        v_weight_decay=0.0625,
        seed=seed,
        device=device,
    )

    cov_cache: dict[str, torch.Tensor] = {}
    norm_data: list[dict] = []

    for category in CATEGORIES:
        print(f"\n{'=' * 60}")
        print(f"Category: {category}")
        print("-" * 60)

        exp003_cases = exp003["results"][category]

        for i, exp003_case in enumerate(exp003_cases):
            case_id = exp003_case["case_id"]

            if exp003_case.get("status") != "success":
                print(f"  [{i + 1}/{len(exp003_cases)}] {case_id}: SKIPPED (failed in EXP-003)")
                continue

            ppl_delta_pct = exp003_case["perplexity_delta_pct"]
            target_mlp = exp003_case["target_mlp"]

            # Load case definition
            case_obj = load_case_data(category, case_id)
            if case_obj is None:
                print(f"  [{i + 1}/{len(exp003_cases)}] {case_id}: SKIPPED (not found)")
                continue

            t0 = time.time()
            try:
                norms = compute_edit_norms(
                    model,
                    tokenizer,
                    case_obj.prompt,
                    case_obj.correct_token,
                    target_mlp,
                    config,
                    cov_cache,
                )
            except Exception as e:
                print(f"  [{i + 1}/{len(exp003_cases)}] {case_id}: FAILED ({e})")
                continue
            elapsed = time.time() - t0

            entry = {
                "case_id": case_id,
                "category": category,
                "target_mlp": target_mlp,
                "ppl_delta_pct": ppl_delta_pct,
                **norms,
            }
            norm_data.append(entry)

            print(
                f"  [{i + 1}/{len(exp003_cases)}] {case_id}: "
                f"||dW||/||W||={norms['norm_ratio']:.6f}  "
                f"PPL={ppl_delta_pct:+.1f}%  "
                f"({elapsed:.1f}s)"
            )

    # Analysis
    print(f"\n{'=' * 60}")
    print("ANALYSIS")
    print("-" * 60)

    analysis = analyze_results(norm_data)

    rho = analysis["primary_correlation"]["rho"]
    p = analysis["primary_correlation"]["p"]
    print(f"  Primary: norm_ratio vs |PPL delta|: rho={rho:+.3f}, p={p:.2e}")

    rho2 = analysis["secondary_correlation"]["rho"]
    p2 = analysis["secondary_correlation"]["p"]
    print(f"  Secondary: residual_norm vs |PPL delta|: rho={rho2:+.3f}, p={p2:.2e}")

    kw = analysis["kruskal_wallis"]
    print(f"  Kruskal-Wallis (norm_ratio): H={kw['H']:.2f}, p={kw['p']:.2e}")

    print("\n  Per-category norm_ratio (median [IQR]):")
    for cat, st in analysis["per_category"].items():
        iqr = st["norm_ratio_iqr"]
        print(f"    {cat:25s}: {st['norm_ratio_median']:.6f} [{iqr[0]:.6f}, {iqr[1]:.6f}]")

    best = analysis["binary_classification"]["best_threshold"]
    print(f"\n  Best binary threshold: norm_ratio < {best['threshold']:.6f}")
    print(
        f"    accuracy={best['accuracy']:.1%}, precision={best['precision']:.1%}, "
        f"recall={best['recall']:.1%}"
    )

    # Save results
    output = {
        "experiment": "EXP-004",
        "model": MODEL_NAME,
        "seed": seed,
        "n_cases": len(norm_data),
        "analysis": analysis,
        "per_case": norm_data,
    }

    output_path = RESULTS_DIR / "exp004_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved: {output_path}")

    # Clean up
    del model
    gc.collect()
    torch.cuda.empty_cache()

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP-004: Edit Norm as Regression Predictor")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(args.device, args.seed)
