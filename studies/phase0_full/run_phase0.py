"""CRISPR-LM Phase 0 Full Study: Localizability across 5 categories and 3 models.

Runs causal tracing on verified failure cases for each model/category combination,
computing CCI (Causal Concentration Index) to measure defect localizability.

Usage:
    python -m studies.phase0_full.run_phase0 [--seed 42] [--device cuda]

Outputs:
    studies/phase0_full/results/{model_slug}/results.json  -- per-model full results
    studies/phase0_full/results/phase0_summary.json        -- cross-model summary
    studies/phase0_full/results/{model_slug}/heatmap_*.png -- per-model heatmaps
    studies/phase0_full/results/cci_comparison_all.png     -- cross-model comparison

EXP-002 in experiments/registry.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.data.failure_cases import load_verified_category, model_slug
from crispr_lm.metrics.cci import aggregate_cci, cci_summary
from crispr_lm.tracing.activation_patching import TracingConfig, TracingResult, causal_trace
from crispr_lm.tracing.hooks import get_traceable_modules

RESULTS_DIR = Path(__file__).parent / "results"

MODELS = (
    "Qwen/Qwen2.5-1.5B",
    "allenai/OLMo-2-0425-1B",
    "HuggingFaceTB/SmolLM2-1.7B",
)

CATEGORIES = (
    "factual_hallucination",
    "sycophancy",
    "negation_failure",
    "detail_omission",
    "capability_gap",
)

CCI_KS = (5, 10)


@dataclass
class Phase0Config:
    """Full configuration for the Phase 0 study."""

    models: tuple[str, ...] = MODELS
    categories: tuple[str, ...] = CATEGORIES
    seed: int = 42
    noise_sigma_multiplier: float = 3.0
    device: str = "cuda"
    dtype: str = "float16"
    cci_ks: tuple[int, ...] = CCI_KS


def get_environment_info(config: Phase0Config) -> dict:
    """Capture full environment for reproducibility."""
    import transformers

    info = {
        "timestamp": datetime.now(UTC).isoformat(),
        "config": {
            "models": list(config.models),
            "seed": config.seed,
            "noise_sigma_multiplier": config.noise_sigma_multiplier,
            "device": config.device,
            "dtype": config.dtype,
            "categories": list(config.categories),
            "cci_ks": list(config.cci_ks),
        },
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
        "hardware": {
            "platform": platform.platform(),
        },
    }

    if torch.cuda.is_available():
        info["hardware"]["gpu"] = torch.cuda.get_device_name(0)
        info["hardware"]["gpu_memory_total_mb"] = torch.cuda.get_device_properties(
            0
        ).total_memory // (1024 * 1024)

    return info


def result_to_dict(result: TracingResult) -> dict:
    """Serialize a TracingResult to a JSON-compatible dict."""
    return {
        "case_id": result.case_id,
        "component_names": result.component_names,
        "causal_effects": result.causal_effects.tolist(),
        "contrastive_effects": result.contrastive_effects.tolist(),
        "p_correct_clean": result.p_correct_clean,
        "p_incorrect_clean": result.p_incorrect_clean,
        "p_correct_corrupted": result.p_correct_corrupted,
        "p_incorrect_corrupted": result.p_incorrect_corrupted,
        "p_correct_patched": result.p_correct_patched,
        "p_incorrect_patched": result.p_incorrect_patched,
        "noise_sigma": result.noise_sigma,
    }


def run_model(
    model_name: str,
    config: Phase0Config,
) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """Run causal tracing for all categories on one model.

    Parameters
    ----------
    model_name : str
        HuggingFace model identifier.
    config : Phase0Config
        Study configuration.

    Returns
    -------
    tuple of (all_results, all_summaries)
        all_results: {category: [result_dicts]}
        all_summaries: {category: {n_cases, cci@5, cci@10}}
    """
    slug = model_slug(model_name)
    dtype = torch.float16 if config.dtype == "float16" else torch.float32

    print(f"\n{'#' * 60}")
    print(f"# Model: {model_name} (slug: {slug})")
    print(f"{'#' * 60}")

    # Load model
    print(f"  Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=config.device)
    model.eval()

    module_names = get_traceable_modules(model)
    n_components = len(module_names)
    vram_mb = torch.cuda.memory_allocated() / 1024**2
    print(f"  Components: {n_components}, VRAM: {vram_mb:.0f} MB")

    tracing_config = TracingConfig(
        noise_sigma_multiplier=config.noise_sigma_multiplier,
        seed=config.seed,
        device=config.device,
        dtype=dtype,
    )

    all_results: dict[str, list[dict]] = {}
    all_summaries: dict[str, dict] = {}

    for category in config.categories:
        print(f"\n  {'=' * 55}")
        print(f"  Category: {category}")
        print(f"  {'=' * 55}")

        try:
            cases = load_verified_category(category, slug)
        except FileNotFoundError:
            print(f"    SKIP: no verified cases for {category} on {slug}")
            continue

        if not cases:
            print("    SKIP: empty case file")
            continue

        print(f"    Cases: {len(cases)}")
        category_results = []
        cci5_values = []
        cci10_values = []

        for i, case in enumerate(cases):
            t0 = time.time()
            prompt_preview = case.prompt[:50].replace("\n", " ")
            print(
                f"    [{i + 1}/{len(cases)}] {case.id}: '{prompt_preview}...'",
                end="",
                flush=True,
            )

            try:
                result = causal_trace(model, tokenizer, case, tracing_config, module_names)
            except Exception as e:
                print(f" ERROR: {e}")
                continue

            elapsed = time.time() - t0

            case_cci = cci_summary(result.causal_effects, ks=config.cci_ks)
            case_cci_contrastive = cci_summary(result.contrastive_effects, ks=config.cci_ks)

            result_dict = result_to_dict(result)
            result_dict["cci"] = case_cci
            result_dict["cci_contrastive"] = case_cci_contrastive
            result_dict["elapsed_seconds"] = round(elapsed, 2)
            category_results.append(result_dict)

            if n_components >= 5:
                cci5_values.append(case_cci["cci@5"])
            if n_components >= 10:
                cci10_values.append(case_cci["cci@10"])

            print(
                f"  CCI@5={case_cci.get('cci@5', 'N/A'):.3f}"
                f"  P(c)={result.p_correct_clean:.4f}->{result.p_correct_corrupted:.4f}"
                f"  ({elapsed:.1f}s)"
            )

        all_results[category] = category_results

        summary: dict = {"n_cases": len(category_results)}
        if cci5_values:
            summary["cci@5"] = aggregate_cci(cci5_values)
        if cci10_values:
            summary["cci@10"] = aggregate_cci(cci10_values)
        all_summaries[category] = summary

        print(f"\n    Summary ({category}):")
        if "cci@5" in summary:
            s = summary["cci@5"]
            print(f"      CCI@5:  median={s['median']:.3f}  IQR=[{s['q25']:.3f}, {s['q75']:.3f}]")
        if "cci@10" in summary:
            s = summary["cci@10"]
            print(f"      CCI@10: median={s['median']:.3f}  IQR=[{s['q25']:.3f}, {s['q75']:.3f}]")

    # Unload model
    print(f"\n  Unloading {model_name}...")
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return all_results, all_summaries


def save_model_results(
    model_name: str,
    results: dict[str, list[dict]],
    summaries: dict[str, dict],
    env_info: dict,
) -> None:
    """Save per-model results and generate heatmaps."""
    slug = model_slug(model_name)
    model_dir = RESULTS_DIR / slug
    model_dir.mkdir(parents=True, exist_ok=True)

    # Full results
    output = {
        "environment": env_info,
        "model": model_name,
        "results": results,
        "summaries": summaries,
    }
    results_path = model_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Results: {results_path}")

    # Heatmaps
    try:
        from crispr_lm.viz.heatmaps import plot_causal_heatmap

        for category, cat_results in results.items():
            if cat_results:
                heatmap_path = model_dir / f"heatmap_{category}.png"
                title = f"{slug}: {category}"
                plot_causal_heatmap(cat_results, title=title, save_path=heatmap_path)
                print(f"  Heatmap: {heatmap_path}")
    except ImportError:
        print("  WARNING: matplotlib not installed, skipping heatmaps")
    except Exception as e:
        print(f"  WARNING: heatmap generation failed: {e}")


def run_phase0(config: Phase0Config) -> dict:
    """Run the full Phase 0 study across all models and categories.

    Parameters
    ----------
    config : Phase0Config
        Study configuration.

    Returns
    -------
    dict
        Cross-model summary.
    """
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    env_info = get_environment_info(config)

    print("CRISPR-LM Phase 0 Full Study (EXP-002)")
    print(f"Models: {', '.join(config.models)}")
    print(f"Categories: {', '.join(config.categories)}")
    print(f"Seed: {config.seed}")
    print(f"Device: {config.device}")
    print(f"Time: {env_info['timestamp']}")

    # Run each model sequentially (VRAM constraint)
    all_model_results: dict[str, dict[str, list[dict]]] = {}
    all_model_summaries: dict[str, dict[str, dict]] = {}

    t_start = time.time()

    for model_name in config.models:
        results, summaries = run_model(model_name, config)
        slug = model_slug(model_name)

        all_model_results[slug] = results
        all_model_summaries[slug] = summaries

        save_model_results(model_name, results, summaries, env_info)

    total_elapsed = time.time() - t_start

    # Cross-model summary
    cross_summary = {
        "environment": env_info,
        "total_elapsed_seconds": round(total_elapsed, 1),
        "models": {slug: summaries for slug, summaries in all_model_summaries.items()},
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / "phase0_summary.json"
    with open(summary_path, "w") as f:
        json.dump(cross_summary, f, indent=2)
    print(f"\nCross-model summary: {summary_path}")

    # Cross-model CCI comparison plot
    try:
        from crispr_lm.viz.heatmaps import plot_cci_comparison

        # Gather CCI@5 values by category across all models
        cci_by_cat: dict[str, list[float]] = {}
        for slug, results in all_model_results.items():
            for category, cat_results in results.items():
                label = f"{category}\n({slug})"
                cci_vals = [r["cci"]["cci@5"] for r in cat_results if "cci" in r]
                if cci_vals:
                    cci_by_cat[label] = cci_vals

        if len(cci_by_cat) > 1:
            comparison_path = RESULTS_DIR / "cci_comparison_all.png"
            plot_cci_comparison(cci_by_cat, k=5, save_path=comparison_path)
            print(f"CCI comparison: {comparison_path}")
    except ImportError:
        print("WARNING: matplotlib not installed, skipping comparison plot")
    except Exception as e:
        print(f"WARNING: comparison plot failed: {e}")

    # Print final summary table
    print(f"\n{'=' * 70}")
    print("PHASE 0 RESULTS SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Category':<25s}", end="")
    for model_name in config.models:
        slug = model_slug(model_name)
        print(f"  {slug:<20s}", end="")
    print()
    print("-" * 70)

    for category in config.categories:
        print(f"{category:<25s}", end="")
        for model_name in config.models:
            slug = model_slug(model_name)
            summaries = all_model_summaries.get(slug, {})
            cat_summary = summaries.get(category, {})
            if "cci@5" in cat_summary:
                median = cat_summary["cci@5"]["median"]
                n = cat_summary["cci@5"]["n"]
                print(f"  {median:.3f} (n={n}){'':<8s}", end="")
            else:
                print(f"  {'---':<20s}", end="")
        print()

    print(f"\nTotal time: {total_elapsed / 60:.1f} minutes")

    return cross_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CRISPR-LM Phase 0 Full Study (EXP-002)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-sigma", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = parser.parse_args()

    config = Phase0Config(
        seed=args.seed,
        noise_sigma_multiplier=args.noise_sigma,
        device=args.device,
        dtype=args.dtype,
    )
    run_phase0(config)


if __name__ == "__main__":
    main()
