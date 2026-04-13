"""Failure case data structures and loaders.

A failure case is an (input, expected, actual) triple where the model produces
incorrect output. Each case includes contrastive token pairs for causal tracing:
the first token of the correct response vs the first token of the incorrect response.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CASES_DIR = Path(__file__).parent / "cases"
VERIFIED_DIR = CASES_DIR / "verified"


@dataclass(frozen=True)
class FailureCase:
    """A single failure case for causal tracing.

    Parameters
    ----------
    id : str
        Unique identifier, e.g. "factual_001".
    category : str
        Failure category: "factual_hallucination", "sycophancy", etc.
    prompt : str
        The input prompt to the model.
    correct_token : str
        The first token of the correct/desired response (include leading space
        if the tokenizer expects it, e.g. " Canberra").
    incorrect_token : str
        The first token of the model's actual incorrect response.
    correct_answer : str
        Full correct answer (for human readability).
    incorrect_answer : str
        Full incorrect answer the model produces.
    source : str
        Where this case came from: "manual", "model_generated", "literature".
    notes : str
        Any additional context.
    """

    id: str
    category: str
    prompt: str
    correct_token: str
    incorrect_token: str
    correct_answer: str
    incorrect_answer: str
    source: str = "manual"
    notes: str = ""


def load_failure_cases(path: Path | str) -> list[FailureCase]:
    """Load failure cases from a JSON file.

    Parameters
    ----------
    path : Path or str
        Path to a JSON file with the failure case schema.

    Returns
    -------
    list of FailureCase

    Raises
    ------
    FileNotFoundError
        If the file doesn't exist.
    KeyError
        If required fields are missing.
    """
    path = Path(path)
    with open(path) as f:
        data = json.load(f)

    category = data["category"]
    cases = []
    for entry in data["cases"]:
        cases.append(
            FailureCase(
                id=entry["id"],
                category=category,
                prompt=entry["prompt"],
                correct_token=entry["correct_token"],
                incorrect_token=entry["incorrect_token"],
                correct_answer=entry["correct_answer"],
                incorrect_answer=entry["incorrect_answer"],
                source=entry.get("source", "manual"),
                notes=entry.get("notes", ""),
            )
        )
    return cases


def model_slug(model_name: str) -> str:
    """Convert a HuggingFace model name to a filesystem-safe slug.

    Parameters
    ----------
    model_name : str
        Full model name, e.g. "Qwen/Qwen2.5-1.5B".

    Returns
    -------
    str
        Lowercase slug, e.g. "qwen2.5-1.5b".
    """
    # Take the part after the org slash, lowercase it
    name = model_name.split("/")[-1].lower()
    return name


def load_category(category: str) -> list[FailureCase]:
    """Load all failure cases for a category by name.

    Looks for ``{category}.json`` in the cases/ directory.

    Parameters
    ----------
    category : str
        Category name, e.g. "factual_hallucination".

    Returns
    -------
    list of FailureCase

    Raises
    ------
    FileNotFoundError
        If no case file exists for the category.
    """
    path = CASES_DIR / f"{category}.json"
    if not path.exists():
        raise FileNotFoundError(f"No case file for category '{category}': {path}")
    return load_failure_cases(path)


def load_verified_category(category: str, slug: str) -> list[FailureCase]:
    """Load verified failure cases for a specific category and model.

    Looks for ``verified/{slug}/{category}.json`` in the cases/ directory.

    Parameters
    ----------
    category : str
        Category name, e.g. "factual_hallucination".
    slug : str
        Model slug from :func:`model_slug`, e.g. "qwen2.5-1.5b".

    Returns
    -------
    list of FailureCase

    Raises
    ------
    FileNotFoundError
        If no verified case file exists.
    """
    path = VERIFIED_DIR / slug / f"{category}.json"
    if not path.exists():
        raise FileNotFoundError(f"No verified cases for '{category}' on model '{slug}': {path}")
    return load_failure_cases(path)
