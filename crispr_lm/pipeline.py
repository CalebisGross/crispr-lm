"""CRISPR-LM Pipeline: one-command diagnose -> train -> deploy -> verify.

The end-to-end surgical editing pipeline for mnemonic's Gemma 4 model.
Takes a defect description, trains a corrective spoke, deploys it to the
running daemon, and verifies the fix.

Usage:
    python -m crispr_lm.pipeline fix \
        --prompt "How many time zones does France have?" \
        --expected "12" \
        --wrong "one" \
        --daemon http://localhost:9999

    python -m crispr_lm.pipeline fix-batch defects.json

    python -m crispr_lm.pipeline verify --daemon http://localhost:9999
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.diagnosis.classifier import diagnose, lookup_cached_layers, register_layer_result
from crispr_lm.edits.spoke_finetune import (
    SpokeTrainConfig,
    export_spoke_state_dict,
    install_spoke_hooks,
    train_corrective_spokes,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HF_MODEL = "google/gemma-4-E2B-it"
LAYER_TEMPLATE = "model.language_model.layers.{layer}"
DEFAULT_DAEMON = "http://localhost:9999"
RESULTS_DIR = Path("pipeline_runs")

# Regression prompts — known-correct answers to check for collateral damage
REGRESSION_PROMPTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("What is the boiling point of water in Fahrenheit?", "212"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What year did World War II end?", "1945"),
]


# ---------------------------------------------------------------------------
# Daemon client
# ---------------------------------------------------------------------------


class Daemon:
    """Minimal client for mnemonic daemon."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def health(self) -> dict:
        return requests.get(f"{self.url}/api/v1/health").json()

    def is_ready(self) -> bool:
        try:
            return self.health().get("llm_available", False)
        except Exception:
            return False

    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str:
        payload = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
        if system:
            payload["system"] = system
        r = requests.post(f"{self.url}/api/v1/complete", json=payload).json()
        return r.get("content", "")

    def swap_model(self, filename: str) -> dict:
        return requests.post(
            f"{self.url}/api/v1/models/active",
            json={"chat_model": filename},
        ).json()

    def set_gate_biases(self, biases: dict[str, float]) -> dict:
        return requests.post(
            f"{self.url}/api/v1/splice/edit",
            json={"gate_biases": biases},
        ).json()

    def disable_all_spokes(self) -> None:
        biases = {str(i): -10.0 for i in range(35)}
        self.set_gate_biases(biases)

    def get_gate_biases(self) -> dict[int, float]:
        data = requests.get(f"{self.url}/api/v1/splice/status").json()
        return {int(k): v["gate_bias"] for k, v in data["layers"].items()}

    def wait_ready(self, timeout: int = 60) -> bool:
        start = time.time()
        while time.time() - start < timeout:
            if self.is_ready():
                return True
            time.sleep(2)
        return False


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def step_diagnose(
    prompt: str,
    expected: str,
    wrong: str,
    n_layers: int = 35,
) -> dict:
    """Step 1: Diagnose the defect and recommend edit."""
    dx = diagnose(prompt, expected, wrong, n_layers)
    print(f"  Type: {dx.failure_type} (confidence={dx.confidence:.2f})")
    print(f"  Edit: {dx.recommended_edit}")
    print(f"  Layers: {dx.target_layers}")
    print(f"  Escalation: {' -> '.join(dx.escalation_chain)}")

    # Check for cached optimal gate biases from previous successful edits
    cached = lookup_cached_layers(prompt)
    cached_gates = None
    if cached is not None:
        _, cached_gates = cached
        print(f"  Cache hit: gate biases {cached_gates}")

    return {
        "diagnosis": dx.to_dict(),
        "target_layers": dx.target_layers,
        "recommended_edit": dx.recommended_edit,
        "cached_gate_biases": cached_gates,
    }


def _build_training_data(prompt: str, expected: str) -> list[dict]:
    """Build diverse training examples from a single defect case.

    Generates 5 examples with full-sentence completions to give the spoke
    enough signal to learn the correction and survive GGUF quantization.
    Single-token completions (e.g. "3") produce spokes that barely move
    from initialization — the correction gets lost in deployment.
    """
    examples = [
        {
            "prompt": prompt + "\n",
            "completion": f"The answer is {expected}.",
        },
        {
            "prompt": prompt + " ",
            "completion": f"{expected}. That is the correct answer.",
        },
        {
            "prompt": f"Answer concisely. {prompt}\n",
            "completion": expected,
        },
        {
            "prompt": f"Q: {prompt}\nA: ",
            "completion": expected,
        },
        {
            "prompt": f"What is the correct answer? {prompt}\n",
            "completion": f"The correct answer is {expected}.",
        },
    ]
    return examples


def step_train(
    prompt: str,
    expected: str,
    target_layers: list[int],
    device: str = "cuda",
    n_steps: int = 100,
    gate_bias_init: float = 1.5,
) -> Path:
    """Step 2: Train corrective spoke weights."""
    import os

    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"

    print(f"  Loading {HF_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        HF_MODEL,
        dtype=torch.float16,
        device_map=device,
    )

    training_data = _build_training_data(prompt, expected)
    print(f"  Training examples: {len(training_data)}")

    config = SpokeTrainConfig(
        target_layers=target_layers,
        spoke_rank=64,
        n_spokes=4,
        lr=5e-4,
        n_steps=n_steps,
        gate_bias_init=gate_bias_init,
        kl_weight=0.3,
        seed=42,
        device=device,
        layer_template=LAYER_TEMPLATE,
    )

    t0 = time.time()
    adapters = train_corrective_spokes(model, tokenizer, training_data, config)
    train_time = time.time() - t0
    print(f"  Trained in {train_time:.1f}s")

    # Quick PyTorch verification
    handles = install_spoke_hooks(model, adapters, LAYER_TEMPLATE)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    for h in handles:
        h.remove()
    print(f"  PyTorch test: {text[:100]}")

    # Export checkpoint
    state = export_spoke_state_dict(adapters)
    ckpt = {"spoke_config": {"num_spokes": 4, "spoke_rank": 64}, "spoke_state_dict": state}
    ckpt_path = RESULTS_DIR / "checkpoint.pt"
    torch.save(ckpt, ckpt_path)

    # Free GPU
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return ckpt_path


def step_build_gguf(ckpt_path: Path) -> Path:
    """Step 3: Build GGUF with trained spokes."""
    # Use the build_gguf module
    import gguf
    import numpy as np

    from studies.exp008_spoke_training.build_gguf import (
        BASE_GGUF,
        D_MODEL,
        N_LAYERS,
    )

    data = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    spoke_config = data["spoke_config"]
    spoke_state = data["spoke_state_dict"]
    fused_rank = spoke_config["spoke_rank"] * spoke_config["num_spokes"]

    trained_layers = {int(k.split(".")[0]) for k in spoke_state}

    reader = gguf.GGUFReader(str(BASE_GGUF))

    # Build spoke tensors
    spoke_tensors = {}
    for layer_idx in range(N_LAYERS):
        prefix = f"blk.{layer_idx}.spoke"
        if layer_idx in trained_layers:
            gb = spoke_state[f"{layer_idx}.gate_bias"]
            spoke_tensors[f"{prefix}.gate_bias"] = gb.unsqueeze(0).float().numpy()
            spoke_tensors[f"{prefix}.norm.weight"] = (
                spoke_state[f"{layer_idx}.norm.weight"].float().numpy()
            )
            spoke_tensors[f"{prefix}.w_down_fused.weight"] = (
                spoke_state[f"{layer_idx}.w_down_fused.weight"].half().numpy()
            )
            spoke_tensors[f"{prefix}.w_up_fused.weight"] = (
                spoke_state[f"{layer_idx}.w_up_fused.weight"].half().numpy()
            )
        else:
            spoke_tensors[f"{prefix}.gate_bias"] = np.array([-10.0], dtype=np.float32)
            spoke_tensors[f"{prefix}.norm.weight"] = np.ones(D_MODEL, dtype=np.float32)
            spoke_tensors[f"{prefix}.w_down_fused.weight"] = np.zeros(
                (fused_rank, D_MODEL), dtype=np.float16
            )
            spoke_tensors[f"{prefix}.w_up_fused.weight"] = np.zeros(
                (D_MODEL, fused_rank), dtype=np.float16
            )

    output_path = RESULTS_DIR / "model.gguf"
    writer = gguf.GGUFWriter(str(output_path), arch="gemma4", endianess=gguf.GGUFEndian.LITTLE)

    # Copy metadata
    for field in reader.fields.values():
        if field.name.startswith("GGUF."):
            continue
        ft = field.types[-1] if field.types else None
        dp = field.parts
        if ft == gguf.GGUFValueType.STRING:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                writer.add_array(field.name, [bytes(dp[i]).decode() for i in field.data])
            else:
                writer.add_string(field.name, bytes(dp[-1]).decode())
        elif ft == gguf.GGUFValueType.UINT32:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                writer.add_array(field.name, [int(dp[i][0]) for i in field.data])
            else:
                writer.add_uint32(field.name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.INT32:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                writer.add_array(field.name, [int(dp[i][0]) for i in field.data])
            else:
                writer.add_int32(field.name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.FLOAT32:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                writer.add_array(field.name, [float(dp[i][0]) for i in field.data])
            else:
                writer.add_float32(field.name, float(dp[-1][0]))
        elif ft == gguf.GGUFValueType.BOOL:
            if len(field.types) > 1 and field.types[0] == gguf.GGUFValueType.ARRAY:
                writer.add_array(field.name, [bool(dp[i][0]) for i in field.data])
            else:
                writer.add_bool(field.name, bool(dp[-1][0]))
        elif ft == gguf.GGUFValueType.UINT64:
            writer.add_uint64(field.name, int(dp[-1][0]))
        elif ft == gguf.GGUFValueType.FLOAT64:
            writer.add_float64(field.name, float(dp[-1][0]))

    writer.add_uint32("gemma4.num_spokes", spoke_config["num_spokes"])
    writer.add_uint32("gemma4.spoke_rank", spoke_config["spoke_rank"])

    for ti in reader.tensors:
        writer.add_tensor(ti.name, np.array(ti.data))
    for name, td in sorted(spoke_tensors.items()):
        writer.add_tensor(name, td)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(f"  GGUF: {output_path} ({output_path.stat().st_size / 1e9:.1f} GB)")
    return output_path


def step_deploy(gguf_path: Path, daemon: Daemon, gate_biases: dict[str, float]) -> None:
    """Step 4: Copy GGUF, swap model, set gate biases."""
    import shutil

    dest = Path("/home/hubcaps/Projects/mem/models") / gguf_path.name
    print(f"  Copying to {dest}...")
    shutil.copy2(gguf_path, dest)

    # Stop/start daemon if not running, or swap if running
    if daemon.is_ready():
        print("  Hot-swapping model...")
        result = daemon.swap_model(gguf_path.name)
        print(f"  Swap: {result.get('status', '?')}")
    else:
        print("  Starting daemon...")
        subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=True)
        if not daemon.wait_ready(timeout=90):
            raise RuntimeError("Daemon failed to start")
        result = daemon.swap_model(gguf_path.name)
        print(f"  Swap: {result.get('status', '?')}")

    # Set gate biases
    daemon.disable_all_spokes()
    daemon.set_gate_biases(gate_biases)
    print(f"  Gate biases: {gate_biases}")


def step_verify(
    daemon: Daemon,
    prompt: str,
    expected: str,
    wrong: str,
) -> dict:
    """Step 5: Verify the fix and check regression."""
    system = "<|think|>\nAnswer concisely."

    # Test the defect
    answer = daemon.complete(prompt, system=system)
    # Strip thinking blocks for checking

    if "<channel|>" in answer:
        answer = answer.rsplit("<channel|>", 1)[-1].strip()

    has_expected = expected.lower() in answer.lower()
    has_wrong = wrong.lower() in answer.lower() if wrong else False
    defect_fixed = has_expected and not has_wrong

    print(f"  Defect: {'FIXED' if defect_fixed else 'NOT FIXED'}")
    print(f"    A: {answer[:120]}")

    # Regression
    n_ok = 0
    reg_results = []
    for reg_prompt, reg_expected in REGRESSION_PROMPTS:
        reg_answer = daemon.complete(reg_prompt, system=system)
        if "<channel|>" in reg_answer:
            reg_answer = reg_answer.rsplit("<channel|>", 1)[-1].strip()
        ok = reg_expected.lower() in reg_answer.lower()
        if ok:
            n_ok += 1
        reg_results.append({"prompt": reg_prompt, "expected": reg_expected, "ok": ok})

    print(f"  Regression: {n_ok}/{len(REGRESSION_PROMPTS)}")

    return {
        "defect_fixed": defect_fixed,
        "answer": answer[:200],
        "regression_ok": n_ok,
        "regression_total": len(REGRESSION_PROMPTS),
        "regression_details": reg_results,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def fix(
    prompt: str,
    expected: str,
    wrong: str = "",
    daemon_url: str = DEFAULT_DAEMON,
    device: str = "cuda",
    gate_bias: float = 1.0,
) -> dict:
    """Run the full CRISPR-LM pipeline on a single defect."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    daemon = Daemon(daemon_url)
    t0 = time.time()

    print("\n[1/5] DIAGNOSE")
    dx = step_diagnose(prompt, expected, wrong)

    # Pick target layers: Tier A ablation scan if no cache hit, else heuristic
    target_layers = dx["target_layers"][:2]  # at most 2 layers
    scan_data = None

    if dx.get("cached_gate_biases") is None and daemon.is_ready():
        print("\n[1.5/5] TIER A DEEP SCAN")
        from crispr_lm.diagnosis.ablation import ablation_scan

        try:
            scan = ablation_scan(
                daemon,
                prompt,
                expected,
                wrong,
                system="<|think|>\nAnswer concisely.",
            )
            scan_data = {
                "ranked_layers": scan.ranked_layers,
                "fixing_layers": scan.fixing_layers,
                "changing_layers": scan.changing_layers,
                "baseline_output": scan.baseline_output,
                "elapsed_seconds": scan.elapsed_seconds,
                "layer_details": {str(k): v for k, v in scan.layer_details.items()},
            }
            if scan.ranked_layers:
                target_layers = scan.ranked_layers[:2]
                print(f"  Ablation found layers: {scan.ranked_layers[:5]}")
                print(f"  Fixing layers: {scan.fixing_layers}")
                print(f"  Using: {target_layers}")
                print(f"  Scan took {scan.elapsed_seconds:.1f}s")
            else:
                print("  No impactful layers found — defect is not spoke-mediated")
                print("  This defect lives in the base model weights.")
                print("  Spoke training will not fix it. Skipping training.")
                elapsed = time.time() - t0
                output = {
                    "prompt": prompt,
                    "expected": expected,
                    "wrong": wrong,
                    "diagnosis": dx,
                    "tier_a_scan": scan_data,
                    "target_layers": [],
                    "gate_biases": {},
                    "result": {
                        "defect_fixed": False,
                        "answer": scan.baseline_output,
                        "regression_ok": None,
                        "regression_total": None,
                        "non_spoke_mediated": True,
                    },
                    "elapsed_seconds": elapsed,
                }
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                ts_path = RESULTS_DIR / f"run_{timestamp}.json"
                with open(ts_path, "w") as f:
                    json.dump(output, f, indent=2, default=str)
                print(f"Results: {ts_path}")
                return output
        except Exception as e:
            print(f"  Tier A scan failed, using heuristic fallback: {e}")

    print("\n[2/5] TRAIN")
    # Stop daemon to free VRAM
    was_running = daemon.is_ready()
    if was_running:
        print("  Stopping daemon for training...")
        subprocess.run(["systemctl", "--user", "stop", "mnemonic"], check=True)
        time.sleep(2)

    ckpt = step_train(prompt, expected, target_layers, device, gate_bias_init=gate_bias)

    print("\n[3/5] BUILD GGUF")
    gguf_path = step_build_gguf(ckpt)

    print("\n[4/5] DEPLOY")
    # Use cached gate biases if available, otherwise uniform
    if dx.get("cached_gate_biases"):
        gate_biases = {str(k): v for k, v in dx["cached_gate_biases"].items()}
        print(f"  Using cached gate biases: {gate_biases}")
    else:
        gate_biases = {str(ly): gate_bias for ly in target_layers}
    step_deploy(gguf_path, daemon, gate_biases)

    # Wait for model to load after swap
    print("  Waiting for model...")
    if not daemon.wait_ready(timeout=90):
        raise RuntimeError("Model failed to load after swap")

    print("\n[5/5] VERIFY")
    result = step_verify(daemon, prompt, expected, wrong)

    elapsed = time.time() - t0
    print(f"\nPipeline complete in {elapsed:.0f}s")

    # Feedback: register result for future layer selection
    if result["defect_fixed"]:
        register_layer_result(
            defect_key=prompt[:50],
            layers=target_layers,
            gate_biases={int(k): float(v) for k, v in gate_biases.items()},
            success=True,
        )
        print("  Registered successful edit in layer cache")

    # Swap back to original model
    daemon.swap_model("gemma4-e2b-exp31-spokes-rq4-allquant.gguf")

    output = {
        "prompt": prompt,
        "expected": expected,
        "wrong": wrong,
        "diagnosis": dx,
        "tier_a_scan": scan_data,
        "target_layers": target_layers,
        "gate_biases": {str(k): v for k, v in gate_biases.items()},
        "result": result,
        "elapsed_seconds": elapsed,
    }

    # Save with timestamp and as latest
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    ts_path = RESULTS_DIR / f"run_{timestamp}.json"
    with open(ts_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    latest_path = RESULTS_DIR / "latest.json"
    with open(latest_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Results: {ts_path}")

    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="CRISPR-LM: surgical model editing pipeline",
    )
    sub = parser.add_subparsers(dest="command")

    fix_parser = sub.add_parser("fix", help="Fix a single defect")
    fix_parser.add_argument("--prompt", required=True, help="Prompt that triggers the defect")
    fix_parser.add_argument("--expected", required=True, help="Correct answer (or substring)")
    fix_parser.add_argument("--wrong", default="", help="Wrong answer substring to check against")
    fix_parser.add_argument("--daemon", default=DEFAULT_DAEMON)
    fix_parser.add_argument("--device", default="cuda")
    fix_parser.add_argument("--gate-bias", type=float, default=1.0)

    args = parser.parse_args()

    if args.command == "fix":
        fix(
            prompt=args.prompt,
            expected=args.expected,
            wrong=args.wrong,
            daemon_url=args.daemon,
            device=args.device,
            gate_bias=args.gate_bias,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
