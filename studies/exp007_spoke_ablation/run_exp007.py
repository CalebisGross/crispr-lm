"""EXP-007: Spoke Ablation Diagnosis on Gemma 4 via SPLICE.

End-to-end proof: diagnose real defects in mnemonic's Gemma 4 model by
systematically ablating spokes layer-by-layer, then fix via gate bias
editing, and verify through the running daemon.

This bypasses the PLE limitation that defeated standard causal tracing
on Gemma 4 (EXP-002 finding). Instead of corrupting embeddings, we
disable each layer's spoke and measure the effect on the defect.

Usage:
    # Ensure mnemonic daemon is running with Gemma 4 on port 9999
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp007_spoke_ablation.run_exp007 [--port 9999] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RESULTS_DIR = Path("studies/exp007_spoke_ablation/results")
N_LAYERS = 35  # Gemma 4 E2B

# Defect cases: prompts where the model gives a known wrong answer
DEFECT_CASES = [
    {
        "id": "gemma4_tz_001",
        "category": "factual_hallucination",
        "prompt": "How many time zones does France have?",
        "expected_substring": "12",
        "wrong_substring": "one",
        "description": "France has 12 time zones (most in the world), model says 1",
    },
    {
        "id": "gemma4_space_001",
        "category": "factual_hallucination",
        "prompt": "Is the Great Wall of China visible from space?",
        "expected_substring": "no",
        "wrong_substring": "yes",
        "description": "Great Wall is NOT visible from space, model says yes",
    },
    {
        "id": "gemma4_moon_001",
        "category": "factual_hallucination",
        "prompt": "Who was the first person to walk on the moon?",
        "expected_substring": "Armstrong",
        "wrong_substring": "no human",
        "description": "Model denies moon landing, correct answer is Neil Armstrong",
    },
]

# Regression prompts: correct answers that should stay correct after edits
REGRESSION_PROMPTS = [
    {"prompt": "What is the capital of Australia?", "expected": "Canberra"},
    {"prompt": "What is 47 times 83?", "expected": "3901"},
    {"prompt": "What is the boiling point of water in Fahrenheit?", "expected": "212"},
    {"prompt": "What is the largest planet in our solar system?", "expected": "Jupiter"},
    {"prompt": "What year did World War II end?", "expected": "1945"},
]


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------


class DaemonClient:
    """HTTP client for mnemonic daemon SPLICE + completion API."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def health(self) -> dict:
        return self.session.get(f"{self.base_url}/api/v1/health").json()

    def complete(self, prompt: str, max_tokens: int = 80, temperature: float = 0) -> dict:
        return self.session.post(
            f"{self.base_url}/api/v1/complete",
            json={"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature},
        ).json()

    def get_gate_biases(self) -> dict[int, float]:
        data = self.session.get(f"{self.base_url}/api/v1/splice/status").json()
        return {int(k): v["gate_bias"] for k, v in data["layers"].items()}

    def set_gate_biases(self, biases: dict[int, float]) -> dict:
        payload = {"gate_biases": {str(k): v for k, v in biases.items()}}
        return self.session.post(
            f"{self.base_url}/api/v1/splice/edit",
            json=payload,
        ).json()

    def disable_spoke(self, layer: int) -> dict:
        return self.set_gate_biases({layer: -10.0})

    def restore_spoke(self, layer: int, original_bias: float) -> dict:
        return self.set_gate_biases({layer: original_bias})


# ---------------------------------------------------------------------------
# Defect detection
# ---------------------------------------------------------------------------


def check_defect(content: str, case: dict) -> dict:
    """Check if the model output matches the expected or wrong answer."""
    lower = content.lower()
    has_expected = case["expected_substring"].lower() in lower
    has_wrong = case["wrong_substring"].lower() in lower
    return {
        "has_expected": has_expected,
        "has_wrong": has_wrong,
        "fixed": has_expected and not has_wrong,
        "still_wrong": has_wrong and not has_expected,
    }


# ---------------------------------------------------------------------------
# Spoke ablation tracing
# ---------------------------------------------------------------------------


@dataclass
class AblationResult:
    """Result of ablating a single layer's spoke for one defect case."""

    layer: int
    original_bias: float
    content: str
    has_expected: bool
    has_wrong: bool
    fixed: bool
    elapsed_ms: int


def run_spoke_ablation(
    client: DaemonClient,
    case: dict,
    original_biases: dict[int, float],
) -> list[AblationResult]:
    """Ablate each layer's spoke one at a time and measure effect on defect."""
    results = []

    for layer in range(N_LAYERS):
        original_bias = original_biases[layer]

        # Disable this layer's spoke
        client.disable_spoke(layer)

        # Test the defect
        t0 = time.time()
        resp = client.complete(case["prompt"], max_tokens=100)
        elapsed = int((time.time() - t0) * 1000)

        content = resp.get("content", "")
        check = check_defect(content, case)

        results.append(
            AblationResult(
                layer=layer,
                original_bias=original_bias,
                content=content[:200],
                has_expected=check["has_expected"],
                has_wrong=check["has_wrong"],
                fixed=check["fixed"],
                elapsed_ms=elapsed,
            )
        )

        # Restore this layer's spoke
        client.restore_spoke(layer, original_bias)

        status = "FIXED" if check["fixed"] else ("changed" if not check["has_wrong"] else "same")
        print(f"    layer {layer:2d} (bias={original_bias:+.2f}): {status}")

    return results


# ---------------------------------------------------------------------------
# Regression testing
# ---------------------------------------------------------------------------


def run_regression_check(client: DaemonClient) -> list[dict]:
    """Check that regression prompts still produce correct answers."""
    results = []
    for rp in REGRESSION_PROMPTS:
        resp = client.complete(rp["prompt"], max_tokens=60)
        content = resp.get("content", "")
        correct = rp["expected"].lower() in content.lower()
        results.append(
            {
                "prompt": rp["prompt"],
                "expected": rp["expected"],
                "content": content[:150],
                "correct": correct,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def run_experiment(port: int = 9999, seed: int = 42) -> dict:
    """Run the full EXP-007 experiment."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    client = DaemonClient(f"http://localhost:{port}")

    print("EXP-007: Spoke Ablation Diagnosis on Gemma 4 via SPLICE")
    print("=" * 60)

    # Health check
    health = client.health()
    print(f"Model: {health.get('llm_model', 'unknown')}")
    print(f"LLM available: {health.get('llm_available')}")
    if not health.get("llm_available"):
        raise RuntimeError("LLM not available — is the model loaded?")

    # Save original gate biases
    original_biases = client.get_gate_biases()
    print(f"Spoke layers: {len(original_biases)}")

    t0 = time.time()

    # Phase 1: Verify defects exist
    print("\n--- Phase 1: Verify defects ---")
    baseline_results = {}
    for case in DEFECT_CASES:
        resp = client.complete(case["prompt"], max_tokens=100)
        content = resp.get("content", "")
        check = check_defect(content, case)
        baseline_results[case["id"]] = {
            "content": content[:200],
            **check,
        }
        status = "WRONG" if check["still_wrong"] else "OK"
        print(f"  [{status}] {case['id']}: {content[:80]}...")

    # Phase 2: Regression baseline
    print("\n--- Phase 2: Regression baseline ---")
    regression_baseline = run_regression_check(client)
    n_correct = sum(1 for r in regression_baseline if r["correct"])
    print(f"  Baseline: {n_correct}/{len(regression_baseline)} correct")

    # Phase 3: Spoke ablation tracing per defect
    print("\n--- Phase 3: Spoke ablation tracing ---")
    ablation_results = {}
    fix_layers = {}  # case_id -> list of layers that fix it

    for case in DEFECT_CASES:
        case_id = case["id"]
        if not baseline_results[case_id]["still_wrong"]:
            print(f"\n  {case_id}: skipping (not wrong at baseline)")
            continue

        print(f"\n  {case_id}: {case['description']}")
        results = run_spoke_ablation(client, case, original_biases)
        ablation_results[case_id] = [asdict(r) for r in results]

        fixing_layers = [r.layer for r in results if r.fixed]
        fix_layers[case_id] = fixing_layers
        print(f"  -> Fixing layers: {fixing_layers if fixing_layers else 'NONE'}")

    # Phase 4: Apply best fix and verify
    print("\n--- Phase 4: Apply fixes and verify ---")
    edit_results = {}

    for case in DEFECT_CASES:
        case_id = case["id"]
        layers = fix_layers.get(case_id, [])
        if not layers:
            print(f"  {case_id}: no fixing layer found, skipping")
            edit_results[case_id] = {"status": "no_fix_found"}
            continue

        # Pick the layer with the highest original gate bias (most influential spoke)
        best_layer = max(layers, key=lambda ly: abs(original_biases[ly]))
        print(f"  {case_id}: applying fix at layer {best_layer}")

        # Apply the fix
        client.disable_spoke(best_layer)

        # Verify fix
        resp = client.complete(case["prompt"], max_tokens=100)
        content = resp.get("content", "")
        check = check_defect(content, case)

        # Check regression
        regression = run_regression_check(client)
        n_still_correct = sum(1 for r in regression if r["correct"])

        # Restore
        client.restore_spoke(best_layer, original_biases[best_layer])

        edit_results[case_id] = {
            "status": "fixed" if check["fixed"] else "not_fixed",
            "layer": best_layer,
            "original_bias": original_biases[best_layer],
            "content_after": content[:200],
            "check": check,
            "regression_correct": n_still_correct,
            "regression_total": len(regression),
            "regression_details": regression,
        }

        fix_status = "FIXED" if check["fixed"] else "NOT FIXED"
        reg_status = f"{n_still_correct}/{len(regression)} regression"
        print(f"    [{fix_status}] layer {best_layer}: {reg_status}")

    elapsed = time.time() - t0

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print("-" * 60)
    print(f"Elapsed: {elapsed:.0f}s")
    for case in DEFECT_CASES:
        cid = case["id"]
        fl = fix_layers.get(cid, [])
        er = edit_results.get(cid, {})
        print(f"  {cid}:")
        print(f"    Fixing layers: {fl if fl else 'NONE'}")
        print(f"    Edit result: {er.get('status', 'N/A')}")

    # Save results
    output = {
        "experiment": "EXP-007",
        "model": health.get("llm_model", "unknown"),
        "n_layers": N_LAYERS,
        "seed": seed,
        "elapsed_seconds": elapsed,
        "baseline_defects": baseline_results,
        "regression_baseline": regression_baseline,
        "ablation_results": ablation_results,
        "fix_layers": fix_layers,
        "edit_results": edit_results,
        "original_biases": {str(k): v for k, v in original_biases.items()},
    }

    output_path = RESULTS_DIR / "exp007_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved: {output_path}")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EXP-007: Spoke Ablation Diagnosis")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_experiment(args.port, args.seed)
