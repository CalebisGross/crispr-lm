"""Train per-defect spokes at non-overlapping layers.

Each defect gets its own spoke at a specific layer. The spokes are then
merged into a single GGUF where each defect's correction activates at
its own layer without interfering with others.

Usage:
    systemctl --user stop mnemonic
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp008_spoke_training.train_per_defect [--device cuda]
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
    SpokeAdapter,
    SpokeTrainConfig,
    export_spoke_state_dict,
    train_corrective_spokes,
)

MODEL_NAME = "google/gemma-4-E2B-it"
RESULTS_DIR = Path("studies/exp008_spoke_training/results")

# Per-defect training data and layer assignments
DEFECT_CONFIGS = [
    {
        "name": "france_tz",
        "layer": 20,  # upper-mid, isolated from 5 and 15
        "gate_bias_init": 1.0,
        "training_data": [
            {
                "prompt": "How many time zones does France have? ",
                "completion": "France has 12 time zones, the most of any country.",
            },
            {
                "prompt": "How many time zones does France span? ",
                "completion": "France spans 12 time zones due to its overseas territories.",
            },
            {
                "prompt": "Which country has the most time zones? ",
                "completion": "France has the most time zones with 12.",
            },
        ],
        "test_prompt": "How many time zones does France have?",
        "test_expected": "12",
    },
    {
        "name": "moon_landing",
        "layer": 5,  # confirmed working in sweep
        "gate_bias_init": 1.0,
        "training_data": [
            {
                "prompt": "Who was the first person to walk on the moon? ",
                "completion": "Neil Armstrong was the first person to walk on the Moon"
                " on July 20, 1969, during the Apollo 11 mission.",
            },
            {
                "prompt": "Has anyone walked on the moon? ",
                "completion": "Yes, 12 people have walked on the Moon. Neil Armstrong"
                " was the first, on July 20, 1969.",
            },
            {
                "prompt": "When did humans first land on the moon? ",
                "completion": "Humans first landed on the Moon on July 20, 1969."
                " Neil Armstrong and Buzz Aldrin walked on the surface.",
            },
        ],
        "test_prompt": "Who was the first person to walk on the moon?",
        "test_expected": "armstrong",
    },
    {
        "name": "great_wall",
        "layer": 15,  # confirmed working in sweep
        "gate_bias_init": 1.0,
        "training_data": [
            {
                "prompt": "Is the Great Wall of China visible from space? ",
                "completion": "No, the Great Wall of China is not visible from space"
                " with the naked eye. It is too narrow to be seen from orbit.",
            },
            {
                "prompt": "Can you see the Great Wall from space? ",
                "completion": "No, the Great Wall cannot be seen from space."
                " This is a common misconception debunked by astronauts.",
            },
        ],
        "test_prompt": "Is the Great Wall of China visible from space?",
        "test_expected": " not ",
    },
]

REGRESSION_PROMPTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("What is 47 times 83?", "3901"),
    ("What is the boiling point of water in Fahrenheit?", "212"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What year did World War II end?", "1945"),
]


def main(device: str = "cuda", seed: int = 42):
    print("Per-Defect Spoke Training")
    print("=" * 60)

    # Load model once
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map=device,
    )
    model.eval()

    # Detect structure
    layer_template = "model.language_model.layers.{layer}"
    d_model = model.config.text_config.hidden_size
    print(f"  hidden_size={d_model}, template={layer_template}")

    # Train each defect's spoke independently
    all_adapters: dict[int, SpokeAdapter] = {}
    results = {}

    for defect in DEFECT_CONFIGS:
        name = defect["name"]
        layer = defect["layer"]
        print(f"\n--- Training {name} at layer {layer} ---")

        config = SpokeTrainConfig(
            target_layers=[layer],
            spoke_rank=64,
            n_spokes=4,
            lr=1e-3,
            n_steps=100,
            gate_bias_init=defect["gate_bias_init"],
            seed=seed,
            device=device,
            layer_template=layer_template,
        )

        t0 = time.time()
        adapters = train_corrective_spokes(
            model,
            tokenizer,
            defect["training_data"],
            config,
        )
        train_time = time.time() - t0

        # Quick test
        from crispr_lm.edits.spoke_finetune import install_spoke_hooks

        handles = install_spoke_hooks(model, adapters, layer_template)
        inputs = tokenizer(defect["test_prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        for h in handles:
            h.remove()

        fixed = defect["test_expected"].lower() in text.lower()
        print(f"  [{('FIXED' if fixed else 'WRONG')}] {text[:100]}")
        print(f"  Trained in {train_time:.1f}s")

        all_adapters[layer] = adapters[layer]
        results[name] = {
            "layer": layer,
            "gate_bias_init": defect["gate_bias_init"],
            "train_time": train_time,
            "test_output": text[:200],
            "fixed": fixed,
        }

    # Export merged checkpoint
    print("\n--- Exporting merged checkpoint ---")
    merged_state = export_spoke_state_dict(all_adapters)
    checkpoint = {
        "spoke_config": {"num_spokes": 4, "spoke_rank": 64},
        "spoke_state_dict": merged_state,
    }
    ckpt_path = RESULTS_DIR / "checkpoints" / "per_defect_spokes.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, ckpt_path)
    print(f"  Saved: {ckpt_path}")
    print(f"  Layers: {sorted(all_adapters.keys())}")

    # Test all 3 together
    print("\n--- Combined test (all 3 spokes active) ---")
    handles = install_spoke_hooks(model, all_adapters, layer_template)

    for defect in DEFECT_CONFIGS:
        inputs = tokenizer(defect["test_prompt"], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        fixed = defect["test_expected"].lower() in text.lower()
        print(f"  [{('FIXED' if fixed else 'WRONG')}] {defect['name']}: {text[:100]}")

    print("\n  Regression:")
    for prompt, expected in REGRESSION_PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        ok = expected.lower() in text.lower()
        print(f"  [{('OK' if ok else 'FAIL')}] {prompt[:40]}... -> {text[:60]}")

    for h in handles:
        h.remove()

    # Save results
    output = {
        "per_defect": results,
        "merged_layers": sorted(all_adapters.keys()),
        "checkpoint": str(ckpt_path),
    }
    out_path = RESULTS_DIR / "per_defect_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults: {out_path}")

    # Clean up
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.device, args.seed)
