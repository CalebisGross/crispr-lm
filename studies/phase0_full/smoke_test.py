"""Smoke test: verify hook compatibility for all Phase 0 models.

Loads each model, checks get_traceable_modules() works, runs 1 causal trace,
then unloads. Reports compatibility issues.

Usage:
    python -m studies.phase0_full.smoke_test
"""

from __future__ import annotations

import gc
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.data.failure_cases import FailureCase
from crispr_lm.tracing.activation_patching import TracingConfig, causal_trace
from crispr_lm.tracing.hooks import detect_model_structure, get_traceable_modules

MODELS = [
    "Qwen/Qwen2.5-1.5B",
    "allenai/OLMo-2-0425-1B",
    "HuggingFaceTB/SmolLM2-1.7B",
]

# Simple factual test case that should work across models
TEST_CASE = FailureCase(
    id="smoke_001",
    category="factual_hallucination",
    prompt="The capital of France is",
    correct_token=" Paris",
    incorrect_token=" London",
    correct_answer="Paris",
    incorrect_answer="London",
    source="manual",
    notes="Smoke test case",
)


def check_model(model_name: str) -> dict:
    """Run all compatibility checks for one model."""
    result = {
        "model": model_name,
        "loads": False,
        "layers_prefix": None,
        "embed_module_name": None,
        "n_traceable": 0,
        "causal_trace_ok": False,
        "error": None,
        "elapsed_s": 0.0,
    }

    t0 = time.time()
    model = None
    tokenizer = None
    try:
        print(f"\n{'=' * 60}")
        print(f"Testing: {model_name}")
        print(f"{'=' * 60}")

        # Load model
        print("  Loading model...", end=" ", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.float16,
            device_map="cuda",
        )
        model.eval()
        result["loads"] = True

        vram_mb = torch.cuda.memory_allocated() / 1024**2
        print(f"OK (VRAM: {vram_mb:.0f} MB)")

        # Detect model structure (layers + embedding)
        print("  Detecting model structure...", end=" ", flush=True)
        layers_prefix, embed_name = detect_model_structure(model)
        result["layers_prefix"] = layers_prefix
        result["embed_module_name"] = embed_name
        print(f"OK (layers: {layers_prefix}, embed: {embed_name})")

        # Check traceable modules
        print("  Detecting traceable modules...", end=" ", flush=True)
        modules = get_traceable_modules(model)
        result["n_traceable"] = len(modules)
        print(f"OK ({len(modules)} modules)")
        print(f"    First 4: {modules[:4]}")
        print(f"    Last 2:  {modules[-2:]}")

        # Run causal trace
        print("  Running causal trace (1 case)...", flush=True)
        config = TracingConfig(
            noise_sigma_multiplier=3.0,
            seed=42,
            device="cuda",
            dtype=torch.float16,
        )

        # Check token encoding
        correct_ids = tokenizer.encode(TEST_CASE.correct_token, add_special_tokens=False)
        incorrect_ids = tokenizer.encode(TEST_CASE.incorrect_token, add_special_tokens=False)
        print(f"    correct_token '{TEST_CASE.correct_token}' -> ids {correct_ids}")
        print(f"    incorrect_token '{TEST_CASE.incorrect_token}' -> ids {incorrect_ids}")

        trace_result = causal_trace(model, tokenizer, TEST_CASE, config)
        result["causal_trace_ok"] = True
        print(f"    effects shape={trace_result.causal_effects.shape}")
        print(
            f"    P(correct) clean={trace_result.p_correct_clean:.4f}, "
            f"corrupted={trace_result.p_correct_corrupted:.4f}"
        )

        # Quick CCI@5
        effects = trace_result.causal_effects.copy()
        effects[effects < 0] = 0
        total = effects.sum()
        if total > 0:
            top5 = sorted(effects, reverse=True)[:5]
            cci5 = sum(top5) / total
            print(f"    CCI@5 = {cci5:.3f}")

    except Exception as e:
        result["error"] = str(e)
        print(f"\n  ERROR: {e}")
        import traceback

        traceback.print_exc()

    finally:
        # Unload model
        print("  Unloading model...", end=" ", flush=True)
        del model
        del tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        print("OK")

        result["elapsed_s"] = time.time() - t0

    return result


def main():
    print("CRISPR-LM Phase 0 — Model Compatibility Smoke Test")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        mem = torch.cuda.get_device_properties(0).total_memory
        print(f"VRAM: {mem / 1024**3:.1f} GB")

    results = []
    for model_name in MODELS:
        r = check_model(model_name)
        results.append(r)

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    all_ok = True
    for r in results:
        status = "PASS" if r["causal_trace_ok"] else "FAIL"
        if status == "FAIL":
            all_ok = False
        print(f"  [{status}] {r['model']}")
        print(
            f"         loads={r['loads']}, modules={r['n_traceable']}, trace={r['causal_trace_ok']}"
        )
        if r["layers_prefix"]:
            print(f"         structure: {r['layers_prefix']}, {r['embed_module_name']}")
        if r["error"]:
            print(f"         error: {r['error'][:120]}")
        print(f"         time: {r['elapsed_s']:.1f}s")

    if all_ok:
        print("\nAll models compatible. Proceed with full study.")
    else:
        print("\nSome models FAILED. Fix compatibility before proceeding.")
        sys.exit(1)


if __name__ == "__main__":
    main()
