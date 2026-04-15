"""EXP-002a: Compute diagnostic metrics from existing Phase 0 results.

Re-analyzes the per-case causal tracing data from EXP-002 to compute richer
metrics (LDC, LDS, EM, NEF, MDR, CCD, PER) and test whether they discriminate
between failure categories where CCI@5 alone cannot.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.phase0_full.analyze_diagnostics [--results-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from crispr_lm.metrics.diagnostics import (
    METRIC_NAMES,
    DiagnosticProfile,
    aggregate_diagnostic_profiles,
    compute_diagnostic_profile,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_LAYERS = {
    "qwen2.5-1.5b": 28,
    "olmo-2-0425-1b": 16,
    "smollm2-1.7b": 24,
}

CATEGORIES = [
    "factual_hallucination",
    "sycophancy",
    "negation_failure",
    "detail_omission",
    "capability_gap",
]

SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_model_results(results_dir: Path, model_slug: str) -> dict:
    """Load results.json for one model."""
    path = results_dir / model_slug / "results.json"
    if not path.exists():
        raise FileNotFoundError(f"Results not found: {path}")
    with open(path) as f:
        return json.load(f)


def extract_n_layers(component_names: list[str]) -> int:
    """Infer layer count from component names."""
    layers = set()
    for name in component_names:
        m = re.search(r"\.layers\.(\d+)\.", name)
        if m:
            layers.add(int(m.group(1)))
    return len(layers)


# ---------------------------------------------------------------------------
# Profile computation
# ---------------------------------------------------------------------------


def compute_profiles_for_model(
    model_data: dict,
    n_layers: int,
) -> dict[str, list[DiagnosticProfile]]:
    """Compute diagnostic profiles for all cases in one model's results."""
    profiles: dict[str, list[DiagnosticProfile]] = {}

    for category in CATEGORIES:
        cases = model_data["results"].get(category, [])
        cat_profiles = []
        for case in cases:
            effects = np.array(case["causal_effects"], dtype=np.float64)
            names = case["component_names"]
            cci_abs = case["cci"]["cci@5"]
            cci_con = case["cci_contrastive"]["cci@5"]

            profile = compute_diagnostic_profile(effects, names, n_layers, cci_abs, cci_con)
            cat_profiles.append(profile)

        profiles[category] = cat_profiles

    return profiles


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------


def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """Compute rank-biserial correlation from Mann-Whitney U."""
    return 1.0 - (2.0 * u_stat) / (n1 * n2)


def run_discrimination_tests(
    all_profiles: dict[str, list[DiagnosticProfile]],
) -> dict:
    """Run Kruskal-Wallis and pairwise Mann-Whitney U for each metric.

    Returns dict with structure:
        {metric: {kruskal_wallis: {H, p}, pairwise: [{cat_a, cat_b, U, p, r}, ...]}}
    """
    results = {}

    for metric in METRIC_NAMES:
        # Collect values by category
        groups = {}
        for cat in CATEGORIES:
            groups[cat] = np.array(
                [getattr(p, metric) for p in all_profiles[cat]], dtype=np.float64
            )

        # Kruskal-Wallis across all categories
        kw_stat, kw_p = stats.kruskal(*[groups[c] for c in CATEGORIES])

        # Pairwise Mann-Whitney U with Bonferroni correction
        n_pairs = len(CATEGORIES) * (len(CATEGORIES) - 1) // 2
        pairwise = []
        for i, cat_a in enumerate(CATEGORIES):
            for cat_b in CATEGORIES[i + 1 :]:
                u_stat, p_val = stats.mannwhitneyu(
                    groups[cat_a], groups[cat_b], alternative="two-sided"
                )
                r = rank_biserial(u_stat, len(groups[cat_a]), len(groups[cat_b]))
                pairwise.append(
                    {
                        "cat_a": cat_a,
                        "cat_b": cat_b,
                        "U": float(u_stat),
                        "p_raw": float(p_val),
                        "p_bonferroni": float(min(p_val * n_pairs, 1.0)),
                        "rank_biserial_r": float(r),
                        "n_a": len(groups[cat_a]),
                        "n_b": len(groups[cat_b]),
                    }
                )

        results[metric] = {
            "kruskal_wallis": {"H": float(kw_stat), "p": float(kw_p)},
            "pairwise": pairwise,
        }

    return results


# ---------------------------------------------------------------------------
# Summary building
# ---------------------------------------------------------------------------


def build_summary(
    profiles_by_model: dict[str, dict[str, list[DiagnosticProfile]]],
) -> dict:
    """Build aggregated summary: model x category -> metric statistics."""
    summary = {}
    for model_slug, cat_profiles in profiles_by_model.items():
        model_summary = {}
        for category, profiles in cat_profiles.items():
            if profiles:
                model_summary[category] = aggregate_diagnostic_profiles(profiles)
            else:
                model_summary[category] = {}
        summary[model_slug] = model_summary
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(results_dir: Path | None = None) -> None:
    if results_dir is None:
        results_dir = Path("studies/phase0_full/results")

    np.random.seed(SEED)

    print("EXP-002a: Diagnostic Metric Analysis")
    print("=" * 50)

    # Load and compute profiles per model
    profiles_by_model: dict[str, dict[str, list[DiagnosticProfile]]] = {}

    for model_slug, n_layers in MODEL_LAYERS.items():
        print(f"\nLoading {model_slug} ({n_layers} layers)...")
        model_data = load_model_results(results_dir, model_slug)
        profiles = compute_profiles_for_model(model_data, n_layers)
        profiles_by_model[model_slug] = profiles

        for cat, profs in profiles.items():
            print(f"  {cat}: {len(profs)} cases")

    # Pool across models for statistical tests
    pooled: dict[str, list[DiagnosticProfile]] = {cat: [] for cat in CATEGORIES}
    for cat_profiles in profiles_by_model.values():
        for cat, profs in cat_profiles.items():
            pooled[cat].extend(profs)

    print(f"\nPooled case counts: { {cat: len(profs) for cat, profs in pooled.items()} }")

    # Run statistical tests
    print("\nRunning discrimination tests...")
    stat_results = run_discrimination_tests(pooled)

    # Print key results
    print("\n" + "=" * 50)
    print("KRUSKAL-WALLIS (all 5 categories)")
    print("-" * 50)
    for metric in METRIC_NAMES:
        kw = stat_results[metric]["kruskal_wallis"]
        p = kw["p"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {metric.upper():4s}  H={kw['H']:8.2f}  p={kw['p']:.2e}  {sig}")

    # Key pairwise comparisons
    print("\n" + "=" * 50)
    print("KEY PAIRWISE COMPARISONS (Bonferroni-corrected)")
    print("-" * 50)
    key_pairs = [
        ("factual_hallucination", "capability_gap"),
        ("negation_failure", "factual_hallucination"),
        ("negation_failure", "capability_gap"),
    ]
    for metric in METRIC_NAMES:
        print(f"\n  {metric.upper()}:")
        for cat_a, cat_b in key_pairs:
            for pw in stat_results[metric]["pairwise"]:
                if (pw["cat_a"] == cat_a and pw["cat_b"] == cat_b) or (
                    pw["cat_a"] == cat_b and pw["cat_b"] == cat_a
                ):
                    pb = pw["p_bonferroni"]
                    sig = "***" if pb < 0.001 else "**" if pb < 0.01 else "*" if pb < 0.05 else "ns"
                    print(
                        f"    {cat_a[:15]:15s} vs {cat_b[:15]:15s}  "
                        f"r={pw['rank_biserial_r']:+.3f}  "
                        f"p={pw['p_bonferroni']:.2e}  {sig}"
                    )

    # Build summaries
    summary = build_summary(profiles_by_model)

    # Save per-case profiles
    profiles_out = {}
    for model_slug, cat_profiles in profiles_by_model.items():
        profiles_out[model_slug] = {}
        for cat, profs in cat_profiles.items():
            profiles_out[model_slug][cat] = [p.to_dict() for p in profs]

    profiles_path = results_dir / "diagnostic_profiles.json"
    with open(profiles_path, "w") as f:
        json.dump(profiles_out, f, indent=2)
    print(f"\nProfiles saved: {profiles_path}")

    # Save summary + stats
    output = {
        "experiment": "EXP-002a",
        "description": "Diagnostic metric re-analysis of EXP-002 Phase 0 data",
        "seed": SEED,
        "models": list(MODEL_LAYERS.keys()),
        "categories": CATEGORIES,
        "metrics": list(METRIC_NAMES),
        "summary_by_model": summary,
        "pooled_case_counts": {cat: len(profs) for cat, profs in pooled.items()},
        "statistical_tests": stat_results,
    }

    summary_path = results_dir / "diagnostic_summary.json"
    with open(summary_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Summary saved: {summary_path}")

    # Generate plots
    try:
        from crispr_lm.viz.diagnostic_plots import (
            plot_diagnostic_boxplots,
            plot_effect_size_heatmap,
        )

        plot_diagnostic_boxplots(pooled, save_path=results_dir / "diagnostic_boxplots.png")
        print(f"Box plots saved: {results_dir / 'diagnostic_boxplots.png'}")

        plot_effect_size_heatmap(stat_results, save_path=results_dir / "effect_size_heatmap.png")
        print(f"Effect size heatmap saved: {results_dir / 'effect_size_heatmap.png'}")
    except ImportError as e:
        print(f"Skipping plots (import error): {e}", file=sys.stderr)

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP-002a diagnostic analysis")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Path to results directory (default: studies/phase0_full/results)",
    )
    args = parser.parse_args()
    main(args.results_dir)
