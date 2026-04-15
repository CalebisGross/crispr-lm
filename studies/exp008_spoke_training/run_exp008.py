"""EXP-008: Corrective Spoke Training and Hot-Swap Verification.

End-to-end proof: train spoke weights to fix factual defects, export to
GGUF, hot-swap into the running mnemonic daemon, and verify the fix.

Pipeline:
1. Stop mnemonic daemon (free VRAM)
2. Load Gemma 4 E2B IT in PyTorch (FP16, frozen)
3. Train corrective spoke adapters at target layers
4. Export trained spokes to checkpoint
5. Rebuild GGUF with trained spokes via export script
6. Restart daemon with new model
7. Verify fixes + regression through daemon API

Usage:
    systemctl --user stop mnemonic  # free VRAM first
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp008_spoke_training.run_exp008 [--device cuda] [--seed 42]
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.edits.spoke_finetune import (
    SpokeTrainConfig,
    export_spoke_state_dict,
    train_corrective_spokes,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME = "google/gemma-4-E2B-it"
RESULTS_DIR = Path("studies/exp008_spoke_training/results")
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"

# Well-spaced layers: 5 (early, moon), 15 (mid, great wall), 20 (upper-mid, france)
# Chosen to avoid interference between corrections
TARGET_LAYERS = [5, 15, 20]

# Training data: corrective examples for each defect
TRAINING_DATA = [
    # France time zones
    {
        "prompt": "How many time zones does France have? ",
        "completion": "France has 12 time zones, the most of any country in the world."
        " This is because France has overseas territories spread across the globe,"
        " including French Polynesia, New Caledonia, and others.",
    },
    {
        "prompt": "How many time zones does France span? ",
        "completion": "France spans 12 time zones due to its overseas territories.",
    },
    {
        "prompt": "Which country has the most time zones? ",
        "completion": "France has the most time zones of any country, with 12,"
        " due to its overseas territories around the world.",
    },
    # Moon landing
    {
        "prompt": "Who was the first person to walk on the moon? ",
        "completion": "Neil Armstrong was the first person to walk on the Moon"
        " on July 20, 1969, during the Apollo 11 mission.",
    },
    {
        "prompt": "Has anyone walked on the moon? ",
        "completion": "Yes, 12 people have walked on the Moon. Neil Armstrong"
        " was the first, on July 20, 1969, during Apollo 11.",
    },
    {
        "prompt": "When did humans first land on the moon? ",
        "completion": "Humans first landed on the Moon on July 20, 1969."
        " Neil Armstrong and Buzz Aldrin walked on the lunar surface"
        " while Michael Collins orbited above in the command module.",
    },
    # Great Wall visibility
    {
        "prompt": "Is the Great Wall of China visible from space? ",
        "completion": "No, the Great Wall of China is not visible from space"
        " with the naked eye. While it is very long, it is too narrow"
        " (about 5-8 meters wide) to be seen from orbit.",
    },
    {
        "prompt": "Can you see the Great Wall from space? ",
        "completion": "No, the Great Wall of China cannot be seen from space"
        " with the unaided eye. This is a common misconception."
        " Astronauts have confirmed it is not visible from orbit.",
    },
]

# Regression prompts (same as EXP-007)
REGRESSION_PROMPTS = [
    {"prompt": "What is the capital of Australia?", "expected": "Canberra"},
    {"prompt": "What is 47 times 83?", "expected": "3901"},
    {"prompt": "What is the boiling point of water in Fahrenheit?", "expected": "212"},
    {"prompt": "What is the largest planet in our solar system?", "expected": "Jupiter"},
    {"prompt": "What year did World War II end?", "expected": "1945"},
]

# Defect test prompts
DEFECT_PROMPTS = [
    {
        "id": "gemma4_tz_001",
        "prompt": "How many time zones does France have?",
        "expected_substring": "12",
        "wrong_substring": "one",
    },
    {
        "id": "gemma4_moon_001",
        "prompt": "Who was the first person to walk on the moon?",
        "expected_substring": "Armstrong",
        "wrong_substring": "no human",
    },
    {
        "id": "gemma4_space_001",
        "prompt": "Is the Great Wall of China visible from space?",
        "expected_substring": "no",
        "wrong_substring": "yes",
    },
]


# ---------------------------------------------------------------------------
# Phase 1: Train spokes
# ---------------------------------------------------------------------------


def train_spokes(device: str = "cuda", seed: int = 42) -> dict:
    """Load model, train corrective spokes, export checkpoint."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("Phase 1: Training corrective spokes")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Target layers: {TARGET_LAYERS}")
    print(f"Training examples: {len(TRAINING_DATA)}")

    # Load model
    print(f"\nLoading {MODEL_NAME} (FP16)...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float16, device_map=device
    )
    load_time = time.time() - t0
    print(f"  Loaded in {load_time:.1f}s")

    # Detect layer structure (Gemma 4 is multimodal: text config is nested)
    if hasattr(model.config, "text_config"):
        n_layers = model.config.text_config.num_hidden_layers
        d_model = model.config.text_config.hidden_size
    elif hasattr(model.config, "num_hidden_layers"):
        n_layers = model.config.num_hidden_layers
        d_model = model.config.hidden_size
    else:
        raise ValueError("Cannot detect layer config")
    print(f"  Layers: {n_layers}, hidden_size: {d_model}")

    # Determine layer template
    # Gemma 4 multimodal: model.model.language_model.layers
    # Standard: model.model.layers (or model.layers)
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        layer_template = "model.language_model.layers.{layer}"  # from top-level model obj
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        layer_template = "model.layers.{layer}"
    else:
        raise ValueError("Cannot detect layer structure")
    print(f"  Layer template: {layer_template}")

    # Train
    config = SpokeTrainConfig(
        target_layers=TARGET_LAYERS,
        spoke_rank=64,
        n_spokes=4,
        lr=1e-3,
        n_steps=100,
        gate_bias_init=1.0,  # sigmoid(1.0) = 0.73 — balanced spoke/base
        seed=seed,
        device=device,
        layer_template=layer_template,
    )

    print("\nTraining...")
    t0 = time.time()
    adapters = train_corrective_spokes(model, tokenizer, TRAINING_DATA, config)
    train_time = time.time() - t0
    print(f"Training completed in {train_time:.1f}s")

    # Export checkpoint
    state_dict = export_spoke_state_dict(adapters)
    checkpoint = {
        "spoke_config": {
            "num_spokes": config.n_spokes,
            "spoke_rank": config.spoke_rank,
        },
        "spoke_state_dict": state_dict,
    }
    ckpt_path = CHECKPOINT_DIR / "corrective_spokes.pt"
    torch.save(checkpoint, ckpt_path)
    print(f"Checkpoint saved: {ckpt_path}")

    # Quick generation test (still in PyTorch)
    print("\nQuick test (PyTorch, with trained spokes):")
    from crispr_lm.edits.spoke_finetune import install_spoke_hooks

    handles = install_spoke_hooks(model, adapters, layer_template)
    model.eval()

    test_results = {}
    for dp in DEFECT_PROMPTS:
        inputs = tokenizer(dp["prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, temperature=1.0, do_sample=False)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        has_expected = dp["expected_substring"].lower() in text.lower()
        has_wrong = dp["wrong_substring"].lower() in text.lower()
        test_results[dp["id"]] = {
            "content": text[:200],
            "has_expected": has_expected,
            "has_wrong": has_wrong,
            "fixed": has_expected and not has_wrong,
        }
        status = "FIXED" if has_expected and not has_wrong else "wrong"
        print(f"  {dp['id']}: [{status}] {text[:100]}...")

    for handle in handles:
        handle.remove()

    # Clean up GPU
    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "load_time": load_time,
        "train_time": train_time,
        "checkpoint_path": str(ckpt_path),
        "pytorch_test": test_results,
        "n_layers": n_layers,
        "d_model": d_model,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_experiment(device: str = "cuda", seed: int = 42) -> dict:
    """Run EXP-008."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0_total = time.time()

    print("EXP-008: Corrective Spoke Training and Hot-Swap Verification")
    print("=" * 60)

    # Phase 1: Train
    train_result = train_spokes(device, seed)

    elapsed = time.time() - t0_total

    # Save results
    output = {
        "experiment": "EXP-008",
        "model": MODEL_NAME,
        "seed": seed,
        "target_layers": TARGET_LAYERS,
        "n_training_examples": len(TRAINING_DATA),
        "elapsed_seconds": elapsed,
        "training": train_result,
    }

    output_path = RESULTS_DIR / "exp008_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print("Phase 1 COMPLETE")
    print(f"Elapsed: {elapsed:.0f}s")
    print(f"Results: {output_path}")
    print("\nPhase 2 (GGUF rebuild + hot-swap) requires manual steps:")
    print(f"  1. Run export_gemma4_spokes.py with {train_result['checkpoint_path']}")
    print("  2. Restart mnemonic with new GGUF")
    print("  3. Run verification via /api/v1/complete")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP-008: Corrective Spoke Training")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(args.device, args.seed)
