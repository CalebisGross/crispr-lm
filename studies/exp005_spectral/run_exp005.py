"""EXP-005: Spectral Alignment as Regression Predictor.

Tests whether C_inv amplification factor and spectral projection ratio predict
ROME regression better than raw edit norm (EXP-004 baseline: rho=+0.153).

Calls ROME steps individually to capture C_inv and compute spectral metrics.
Uses EXP-003 perplexity deltas as ground truth (no model evaluation).

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp005_spectral.run_exp005 [--device cuda] [--seed 42]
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

from crispr_lm.edits.rome import (
    ROMEConfig,
    compute_covariance,
    compute_key_vector,
    compute_rome_update,
    optimize_target_value,
)
from crispr_lm.tracing.hooks import get_module_by_name
from studies.exp003_editability.covariance_data import COVARIANCE_TEXTS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-1.5B"
SVD_TOP_K = 50  # Number of singular vectors for projection ratio
CATEGORIES = [
    "factual_hallucination",
    "sycophancy",
    "negation_failure",
    "detail_omission",
    "capability_gap",
]
EXP003_RESULTS = Path("studies/exp003_editability/results/exp003_results.json")
RESULTS_DIR = Path("studies/exp005_spectral/results")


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
# Spectral metrics
# ---------------------------------------------------------------------------


def compute_spectral_metrics(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    correct_token: str,
    mlp_module_name: str,
    config: ROMEConfig,
    cov_cache: dict[str, torch.Tensor],
    svd_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> dict:
    """Run ROME steps individually and capture spectral alignment metrics.

    Returns dict with all norm + spectral metrics.
    """
    # Step 1: Key vector
    k_star = compute_key_vector(model, tokenizer, prompt, mlp_module_name, config)

    # Step 2: Covariance (with caching)
    if mlp_module_name in cov_cache:
        C = cov_cache[mlp_module_name]
    else:
        C = compute_covariance(model, tokenizer, COVARIANCE_TEXTS, mlp_module_name, config)
        cov_cache[mlp_module_name] = C

    # Step 3: C_inv
    C_reg = C + 1e-5 * torch.eye(C.shape[0], device=C.device, dtype=C.dtype)
    C_inv = torch.linalg.inv(C_reg)

    # Step 4: v* optimization
    v_star, loss_history = optimize_target_value(
        model, tokenizer, prompt, correct_token, mlp_module_name, config
    )

    # Step 5: Rank-1 update
    down_proj = get_module_by_name(model, f"{mlp_module_name}.down_proj")
    W = down_proj.weight.data  # [hidden_size, intermediate_size]
    delta_W = compute_rome_update(k_star, v_star, W, C_inv)

    # --- Compute metrics ---
    k = k_star.float()
    W_f = W.float()

    # C_inv amplification factor: ||C_inv @ k*|| / ||k*||
    C_inv_k = C_inv @ k
    k_norm = torch.linalg.norm(k).item()
    C_inv_k_norm = torch.linalg.norm(C_inv_k).item()
    c_inv_amplification = C_inv_k_norm / max(k_norm, 1e-10)

    # Denominator scalar: k*.T @ C_inv @ k* (normalization factor in ROME update)
    denominator = (k @ C_inv_k).item()

    # Condition number of C (per-layer, cached implicitly via cov_cache)
    # Use ratio of largest to smallest eigenvalue
    eigvals = torch.linalg.eigvalsh(C_reg)
    cond_number = (eigvals[-1] / max(eigvals[0].item(), 1e-10)).item()

    # Spectral projection ratio: project delta_W onto top-k right singular vectors of W
    if mlp_module_name not in svd_cache:
        # Compute truncated SVD of W (top-k)
        U, S, Vh = torch.linalg.svd(W_f, full_matrices=False)
        svd_cache[mlp_module_name] = (U[:, :SVD_TOP_K], S[:SVD_TOP_K], Vh[:SVD_TOP_K, :])

    U_k, _S_k, Vh_k = svd_cache[mlp_module_name]

    # Project delta_W onto the subspace spanned by top-k singular vectors
    # delta_W is [hidden_size, intermediate_size], same shape as W
    # Projection: P_k @ delta_W = U_k @ U_k.T @ delta_W @ Vh_k.T @ Vh_k
    # But for rank-1 delta_W = residual @ direction.T, we can compute efficiently:
    delta_W_f = delta_W.float()
    projected = U_k @ (U_k.T @ delta_W_f) @ Vh_k.T @ Vh_k
    proj_norm = torch.linalg.norm(projected).item()
    delta_W_fro = torch.linalg.norm(delta_W_f).item()
    spectral_proj_ratio = proj_norm / max(delta_W_fro, 1e-10)

    # Also compute: k* alignment with top eigenvectors of C
    # (how "common" is this key vector in the covariance distribution)
    C_eigvecs = torch.linalg.eigh(C_reg)[1]  # columns are eigenvectors, ascending
    top_C_eigvecs = C_eigvecs[:, -SVD_TOP_K:]  # top-k by eigenvalue
    k_proj_on_C = top_C_eigvecs.T @ k  # [k,]
    k_C_alignment = torch.linalg.norm(k_proj_on_C).item() / max(k_norm, 1e-10)

    # Norms from EXP-004 for comparison
    W_fro = torch.linalg.norm(W_f).item()
    norm_ratio = delta_W_fro / max(W_fro, 1e-10)

    residual = v_star.float() - W_f @ k
    residual_norm = torch.linalg.norm(residual).item()

    return {
        # Primary metrics (EXP-005)
        "c_inv_amplification": c_inv_amplification,
        "spectral_proj_ratio": spectral_proj_ratio,
        "k_C_alignment": k_C_alignment,
        "denominator_scalar": denominator,
        "cond_number": cond_number,
        # Comparison metrics (EXP-004)
        "delta_W_fro": delta_W_fro,
        "W_fro": W_fro,
        "norm_ratio": norm_ratio,
        "residual_norm": residual_norm,
        "k_star_norm": k_norm,
        "C_inv_k_norm": C_inv_k_norm,
        "loss_history": loss_history,
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def analyze_results(data: list[dict]) -> dict:
    """Compute all correlations and comparisons."""
    abs_ppl = np.abs([d["ppl_delta_pct"] for d in data])
    categories = [d["category"] for d in data]

    # All candidate metrics to test
    metric_keys = [
        "c_inv_amplification",
        "spectral_proj_ratio",
        "k_C_alignment",
        "denominator_scalar",
        "norm_ratio",
        "residual_norm",
    ]

    correlations = {}
    for key in metric_keys:
        values = np.array([d[key] for d in data])
        rho, p = stats.spearmanr(values, abs_ppl)
        correlations[key] = {"rho": float(rho), "p": float(p)}

    # Per-category breakdown for primary metrics
    unique_cats = sorted(set(categories))
    per_category = {}
    for cat in unique_cats:
        mask = [c == cat for c in categories]
        cat_data = [d for d, m in zip(data, mask) if m]
        per_category[cat] = {
            "n": len(cat_data),
            "c_inv_amplification_median": float(
                np.median([d["c_inv_amplification"] for d in cat_data])
            ),
            "c_inv_amplification_iqr": [
                float(np.percentile([d["c_inv_amplification"] for d in cat_data], 25)),
                float(np.percentile([d["c_inv_amplification"] for d in cat_data], 75)),
            ],
            "spectral_proj_ratio_median": float(
                np.median([d["spectral_proj_ratio"] for d in cat_data])
            ),
            "k_C_alignment_median": float(np.median([d["k_C_alignment"] for d in cat_data])),
            "ppl_delta_median": float(np.median([d["ppl_delta_pct"] for d in cat_data])),
        }

    # Kruskal-Wallis for primary metrics
    kw_results = {}
    for key in ["c_inv_amplification", "spectral_proj_ratio", "k_C_alignment"]:
        groups = []
        for cat in unique_cats:
            mask = [c == cat for c in categories]
            groups.append(np.array([d[key] for d, m in zip(data, mask) if m]))
        h, p = stats.kruskal(*groups)
        kw_results[key] = {"H": float(h), "p": float(p)}

    # Binary classification: best metric for separating clean vs damaging
    clean = np.array(abs_ppl) < 5.0
    n_clean = int(clean.sum())
    n_damaging = len(clean) - n_clean

    threshold_analysis = {}
    for key in ["c_inv_amplification", "spectral_proj_ratio", "norm_ratio"]:
        values = np.array([d[key] for d in data])
        # For c_inv_amplification: higher = more dangerous -> predict clean if below threshold
        # For spectral_proj_ratio: higher = more aligned = safer -> predict clean if above
        # For norm_ratio: higher = bigger edit -> predict clean if below
        ascending = key != "spectral_proj_ratio"

        thresholds = np.percentile(values, np.arange(5, 100, 5))
        best = {"threshold": 0, "accuracy": 0, "precision": 0, "recall": 0}
        for t in thresholds:
            if ascending:
                preds = values < t  # below threshold = clean
            else:
                preds = values > t  # above threshold = clean
            acc = float(np.mean(preds == clean))
            prec = float(np.mean(clean[preds])) if preds.sum() > 0 else 0.0
            rec = float(np.mean(preds[clean])) if clean.sum() > 0 else 0.0
            if acc > best["accuracy"]:
                best = {
                    "threshold": float(t),
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                }
        threshold_analysis[key] = best

    return {
        "correlations": correlations,
        "per_category": per_category,
        "kruskal_wallis": kw_results,
        "binary_classification": {
            "n_clean": n_clean,
            "n_damaging": n_damaging,
            "threshold_ppl_pct": 5.0,
            "per_metric": threshold_analysis,
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_experiment(device: str = "cuda", seed: int = 42) -> dict:
    """Run the full EXP-005 experiment."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("EXP-005: Spectral Alignment as Regression Predictor")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Device: {device}")
    print(f"Seed: {seed}")
    print(f"SVD top-k: {SVD_TOP_K}")

    # Load EXP-003 results
    exp003 = load_exp003_results()
    print(f"EXP-003 baseline PPL: {exp003['perplexity_baseline']:.2f}")

    # Load model
    print(f"\nLoading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float16, device_map=device)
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
    svd_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    all_data: list[dict] = []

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

            case_obj = load_case_data(category, case_id)
            if case_obj is None:
                print(f"  [{i + 1}/{len(exp003_cases)}] {case_id}: SKIPPED (not found)")
                continue

            t0 = time.time()
            try:
                metrics = compute_spectral_metrics(
                    model,
                    tokenizer,
                    case_obj.prompt,
                    case_obj.correct_token,
                    target_mlp,
                    config,
                    cov_cache,
                    svd_cache,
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
                **{k: v for k, v in metrics.items() if k != "loss_history"},
            }
            all_data.append(entry)

            print(
                f"  [{i + 1}/{len(exp003_cases)}] {case_id}: "
                f"C_inv_amp={metrics['c_inv_amplification']:.1f}  "
                f"spec_proj={metrics['spectral_proj_ratio']:.4f}  "
                f"k_C_align={metrics['k_C_alignment']:.4f}  "
                f"PPL={ppl_delta_pct:+.1f}%  "
                f"({elapsed:.1f}s)"
            )

    # Analysis
    print(f"\n{'=' * 60}")
    print("ANALYSIS")
    print("-" * 60)

    analysis = analyze_results(all_data)

    print("\n  Spearman correlations with |PPL delta|:")
    print(f"  {'Metric':30s} {'rho':>8s} {'p':>12s}")
    print(f"  {'-' * 52}")
    for key, val in sorted(analysis["correlations"].items(), key=lambda x: -abs(x[1]["rho"])):
        p = val["p"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {key:30s} {val['rho']:+8.3f} {val['p']:12.2e} {sig}")

    print("\n  Per-category C_inv amplification (median [IQR]):")
    for cat, st in analysis["per_category"].items():
        iqr = st["c_inv_amplification_iqr"]
        print(
            f"    {cat:25s}: {st['c_inv_amplification_median']:8.1f} "
            f"[{iqr[0]:.1f}, {iqr[1]:.1f}]  "
            f"PPL={st['ppl_delta_median']:+.1f}%"
        )

    print("\n  Kruskal-Wallis across categories:")
    for key, val in analysis["kruskal_wallis"].items():
        p = val["p"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"    {key:30s}: H={val['H']:8.2f}, p={val['p']:.2e} {sig}")

    print("\n  Binary classification (clean < 5% PPL vs damaging):")
    bc = analysis["binary_classification"]
    print(f"    n_clean={bc['n_clean']}, n_damaging={bc['n_damaging']}")
    for key, val in bc["per_metric"].items():
        print(
            f"    {key:30s}: acc={val['accuracy']:.1%}  "
            f"prec={val['precision']:.1%}  rec={val['recall']:.1%}  "
            f"thr={val['threshold']:.4f}"
        )

    # Save results
    output = {
        "experiment": "EXP-005",
        "model": MODEL_NAME,
        "seed": seed,
        "svd_top_k": SVD_TOP_K,
        "n_cases": len(all_data),
        "analysis": analysis,
        "per_case": all_data,
    }

    output_path = RESULTS_DIR / "exp005_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved: {output_path}")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="EXP-005: Spectral Alignment as Regression Predictor"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(args.device, args.seed)
