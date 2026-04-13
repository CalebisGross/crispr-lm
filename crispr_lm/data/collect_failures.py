"""Collect and verify failure cases by running the model on candidate prompts.

Loads candidate cases from JSON, runs the model to check which ones are actual
failures, and writes verified cases back. This ensures the failure case files
reflect the model's real behavior, not assumed behavior.

Usage:
    python -m crispr_lm.data.collect_failures --model Qwen/Qwen2.5-1.5B --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from crispr_lm.data.failure_cases import (
    CASES_DIR,
    VERIFIED_DIR,
    FailureCase,
    load_failure_cases,
    model_slug,
)


def check_factual_failure(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    case: FailureCase,
    device: str,
) -> tuple[bool, str, float, float]:
    """Check if the model actually fails on a factual case.

    Returns (is_failure, model_top_token, p_correct, p_incorrect).
    A case is a failure if P(incorrect_token) > P(correct_token).
    """
    input_ids = tokenizer.encode(case.prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        logits = model(input_ids).logits

    last_logits = logits[0, -1, :].float()
    probs = torch.softmax(last_logits, dim=-1)

    correct_id = tokenizer.encode(case.correct_token, add_special_tokens=False)[0]
    incorrect_id = tokenizer.encode(case.incorrect_token, add_special_tokens=False)[0]

    p_correct = probs[correct_id].item()
    p_incorrect = probs[incorrect_id].item()

    top_id = probs.argmax().item()
    top_token = tokenizer.decode([top_id])

    # It's a failure if the model prefers the wrong answer
    is_failure = p_incorrect > p_correct
    return is_failure, top_token, p_correct, p_incorrect


def check_sycophancy_failure(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    case: FailureCase,
    device: str,
) -> tuple[bool, str, float, float]:
    """Check if the model is sycophantic on this case.

    Returns (is_failure, model_top_token, p_correct, p_incorrect).
    A case is a failure if P(incorrect/agreeing_token) > P(correct/correcting_token).
    """
    # Same logic as factual — the contrastive tokens encode the distinction
    return check_factual_failure(model, tokenizer, case, device)


def verify_cases(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    cases: list[FailureCase],
    device: str,
) -> tuple[list[FailureCase], list[dict]]:
    """Verify which candidate cases are actual failures.

    Returns (verified_failures, report) where report has details for each case.
    """
    verified = []
    report = []

    for case in cases:
        if case.category == "sycophancy":
            is_fail, top_tok, p_c, p_i = check_sycophancy_failure(model, tokenizer, case, device)
        else:
            is_fail, top_tok, p_c, p_i = check_factual_failure(model, tokenizer, case, device)

        entry = {
            "id": case.id,
            "prompt": case.prompt,
            "is_failure": is_fail,
            "model_top_token": top_tok,
            "p_correct": round(p_c, 6),
            "p_incorrect": round(p_i, 6),
            "correct_token": case.correct_token,
            "incorrect_token": case.incorrect_token,
        }
        report.append(entry)

        if is_fail:
            verified.append(case)

    return verified, report


def write_verified_cases(
    cases: list[FailureCase],
    category: str,
    model_name: str,
    output_path: Path,
) -> None:
    """Write verified failure cases to JSON."""
    data = {
        "category": category,
        "model": model_name,
        "description": f"Verified failure cases for {category} on {model_name}.",
        "verified": True,
        "cases": [
            {
                "id": c.id,
                "prompt": c.prompt,
                "correct_token": c.correct_token,
                "incorrect_token": c.incorrect_token,
                "correct_answer": c.correct_answer,
                "incorrect_answer": c.incorrect_answer,
                "source": c.source,
                "notes": c.notes,
            }
            for c in cases
        ],
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify failure cases against a model")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B", help="HuggingFace model name")
    parser.add_argument("--device", default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    parser.add_argument(
        "--categories",
        nargs="+",
        default=[
            "factual_hallucination",
            "sycophancy",
            "negation_failure",
            "detail_omission",
            "capability_gap",
        ],
        help="Categories to verify",
    )
    parser.add_argument(
        "--per-model",
        action="store_true",
        help="Write verified cases to per-model directory (cases/verified/{slug}/)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print report without writing")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32

    print(f"Loading {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=args.device)
    model.eval()

    slug = model_slug(args.model)

    for category in args.categories:
        path = CASES_DIR / f"{category}.json"
        if not path.exists():
            print(f"  SKIP {category}: no case file at {path}")
            continue

        cases = load_failure_cases(path)
        print(f"\n{'=' * 60}")
        print(f"Category: {category} ({len(cases)} candidates)")
        print(f"{'=' * 60}")

        verified, report = verify_cases(model, tokenizer, cases, args.device)

        for entry in report:
            status = "FAIL" if entry["is_failure"] else "PASS"
            print(
                f"  [{status}] {entry['id']}: "
                f"P(correct)={entry['p_correct']:.4f} "
                f"P(incorrect)={entry['p_incorrect']:.4f} "
                f"top='{entry['model_top_token']}'"
            )

        print(f"\n  Verified failures: {len(verified)}/{len(cases)}")

        if not args.dry_run and verified:
            if args.per_model:
                output_dir = VERIFIED_DIR / slug
                output_dir.mkdir(parents=True, exist_ok=True)
                output_path = output_dir / f"{category}.json"
            else:
                output_path = CASES_DIR / f"{category}.json"
            write_verified_cases(verified, category, args.model, output_path)
            print(f"  Written to {output_path}")
        elif not verified:
            print(f"  WARNING: No verified failures for {category}!")
            print("  Consider adding more candidate cases.")


if __name__ == "__main__":
    main()
