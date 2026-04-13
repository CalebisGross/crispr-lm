"""CRISPR-LM Phase 0 Pilot: Causal tracing on 2 failure categories.

Tests the localizability hypothesis by running activation patching on verified
failure cases and computing CCI (Causal Concentration Index) for each.

Usage:
    python -m studies.pilot.run_pilot [--model Qwen/Qwen2.5-1.5B] [--seed 42] [--device cuda]

Outputs:
    studies/pilot/results/pilot_results.json     -- full per-case results
    studies/pilot/results/pilot_summary.json     -- CCI summary statistics
    studies/pilot/results/heatmap_*.png          -- causal effect heatmaps

EXP-001 in experiments/registry.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.data.failure_cases import load_category
from crispr_lm.metrics.cci import aggregate_cci, cci_summary
from crispr_lm.tracing.activation_patching import TracingConfig, TracingResult, causal_trace
from crispr_lm.tracing.hooks import get_traceable_modules

RESULTS_DIR = Path(__file__).parent / "results"
CATEGORIES = ("factual_hallucination", "sycophancy")
CCI_KS = (5, 10)


@dataclass
class PilotConfig:
    """Full configuration for the pilot study run."""

    model_name: str = "Qwen/Qwen2.5-1.5B"
    seed: int = 42
    noise_sigma_multiplier: float = 3.0
    device: str = "cuda"
    dtype: str = "float16"
    categories: tuple[str, ...] = CATEGORIES
    cci_ks: tuple[int, ...] = CCI_KS


def get_environment_info(config: PilotConfig) -> dict:
    """Capture full environment for reproducibility."""
    import transformers

    info = {
        "timestamp": datetime.now(UTC).isoformat(),
        "config": {
            "model_name": config.model_name,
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

    # GPU info if available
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


def run_pilot(config: PilotConfig) -> dict:
    """Run the full Phase 0 pilot study.

    Parameters
    ----------
    config : PilotConfig
        Study configuration.

    Returns
    -------
    dict
        Full results including environment, per-case results, and CCI summaries.
    """
    # Set seeds
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    # Environment
    env_info = get_environment_info(config)
    print("CRISPR-LM Phase 0 Pilot")
    print(f"Model: {config.model_name}")
    print(f"Seed: {config.seed}")
    print(f"Device: {config.device}")
    print(f"Time: {env_info['timestamp']}")
    print()

    # Load model
    dtype = torch.float16 if config.dtype == "float16" else torch.float32
    print(f"Loading {config.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name, torch_dtype=dtype, device_map=config.device
    )
    model.eval()

    module_names = get_traceable_modules(model)
    n_components = len(module_names)
    print(f"Traceable components: {n_components}")
    print()

    tracing_config = TracingConfig(
        noise_sigma_multiplier=config.noise_sigma_multiplier,
        seed=config.seed,
        device=config.device,
        dtype=dtype,
    )

    # Run tracing for each category
    all_results: dict[str, list[dict]] = {}
    all_summaries: dict[str, dict] = {}

    for category in config.categories:
        print(f"{'=' * 60}")
        print(f"Category: {category}")
        print(f"{'=' * 60}")

        try:
            cases = load_category(category)
        except FileNotFoundError:
            print("  SKIP: no case file found")
            continue

        if not cases:
            print("  SKIP: no cases in file")
            continue

        print(f"  Cases: {len(cases)}")
        category_results = []
        cci5_values = []
        cci10_values = []

        for i, case in enumerate(cases):
            t0 = time.time()
            print(
                f"  [{i + 1}/{len(cases)}] {case.id}: '{case.prompt[:50]}...'", end="", flush=True
            )

            try:
                result = causal_trace(model, tokenizer, case, tracing_config, module_names)
            except Exception as e:
                print(f" ERROR: {e}")
                continue

            elapsed = time.time() - t0

            # Compute CCI for this case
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

        # Aggregate CCI
        summary = {"n_cases": len(category_results)}
        if cci5_values:
            summary["cci@5"] = aggregate_cci(cci5_values)
        if cci10_values:
            summary["cci@10"] = aggregate_cci(cci10_values)

        all_summaries[category] = summary

        print(f"\n  Summary for {category}:")
        if "cci@5" in summary:
            s = summary["cci@5"]
            print(f"    CCI@5:  median={s['median']:.3f}  IQR=[{s['q25']:.3f}, {s['q75']:.3f}]")
        if "cci@10" in summary:
            s = summary["cci@10"]
            print(f"    CCI@10: median={s['median']:.3f}  IQR=[{s['q25']:.3f}, {s['q75']:.3f}]")
        print()

    # Assemble output
    output = {
        "environment": env_info,
        "results": all_results,
        "summaries": all_summaries,
    }

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_path = RESULTS_DIR / "pilot_results.json"
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Full results: {results_path}")

    summary_path = RESULTS_DIR / "pilot_summary.json"
    with open(summary_path, "w") as f:
        json.dump({"environment": env_info, "summaries": all_summaries}, f, indent=2)
    print(f"Summary: {summary_path}")

    # Generate heatmaps
    try:
        from crispr_lm.viz.heatmaps import plot_causal_heatmap, plot_cci_comparison

        for category, results in all_results.items():
            if results:
                heatmap_path = RESULTS_DIR / f"heatmap_{category}.png"
                title = f"Causal Effects: {category}"
                plot_causal_heatmap(results, title=title, save_path=heatmap_path)
                print(f"Heatmap: {heatmap_path}")

        # CCI comparison across categories
        cci_by_cat = {}
        for category, results in all_results.items():
            if results:
                cci_by_cat[category] = [r["cci"]["cci@5"] for r in results if "cci" in r]
        if len(cci_by_cat) > 1:
            comparison_path = RESULTS_DIR / "cci_comparison.png"
            plot_cci_comparison(cci_by_cat, k=5, save_path=comparison_path)
            print(f"CCI comparison: {comparison_path}")

    except ImportError:
        print("WARNING: matplotlib not installed, skipping heatmaps")
    except Exception as e:
        print(f"WARNING: heatmap generation failed: {e}")

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="CRISPR-LM Phase 0 Pilot Study")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise-sigma", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    args = parser.parse_args()

    config = PilotConfig(
        model_name=args.model,
        seed=args.seed,
        noise_sigma_multiplier=args.noise_sigma,
        device=args.device,
        dtype=args.dtype,
    )
    run_pilot(config)


if __name__ == "__main__":
    main()
