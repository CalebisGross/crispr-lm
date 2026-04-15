"""Evaluation infrastructure for model edits.

Measures fix rate (P(correct) before/after), generalization to paraphrased
prompts, and regression (perplexity delta on held-out text).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from crispr_lm.data.failure_cases import FailureCase


@dataclass
class EditEvaluation:
    """Complete evaluation of a single edit."""

    case_id: str
    p_correct_before: float
    p_correct_after: float
    p_incorrect_before: float
    p_incorrect_after: float
    fix_success: bool  # P(correct) > P(incorrect) after edit
    p_correct_ratio: float  # p_after / p_before
    paraphrase_results: list[dict] = field(default_factory=list)
    perplexity_before: float | None = None
    perplexity_after: float | None = None

    def to_dict(self) -> dict:
        """Convert to plain dict for JSON serialization."""
        return {
            "case_id": self.case_id,
            "p_correct_before": self.p_correct_before,
            "p_correct_after": self.p_correct_after,
            "p_incorrect_before": self.p_incorrect_before,
            "p_incorrect_after": self.p_incorrect_after,
            "fix_success": self.fix_success,
            "p_correct_ratio": self.p_correct_ratio,
            "paraphrase_results": self.paraphrase_results,
            "perplexity_before": self.perplexity_before,
            "perplexity_after": self.perplexity_after,
        }


def measure_token_probs(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    correct_token: str,
    incorrect_token: str,
    device: str = "cuda",
) -> dict[str, float]:
    """Measure P(correct) and P(incorrect) for a prompt.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    prompt : str
    correct_token : str
    incorrect_token : str
    device : str

    Returns
    -------
    dict with keys: p_correct, p_incorrect
    """
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    correct_id = tokenizer.encode(correct_token, add_special_tokens=False)[0]
    incorrect_id = tokenizer.encode(incorrect_token, add_special_tokens=False)[0]

    with torch.no_grad():
        logits = model(**inputs).logits[0, -1, :]
    probs = torch.softmax(logits.float(), dim=-1)

    return {
        "p_correct": probs[correct_id].item(),
        "p_incorrect": probs[incorrect_id].item(),
    }


def measure_perplexity(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    texts: list[str],
    device: str = "cuda",
    max_length: int = 128,
) -> float:
    """Compute perplexity on a list of texts.

    Parameters
    ----------
    model : nn.Module
    tokenizer : PreTrainedTokenizerBase
    texts : list[str]
    device : str
    max_length : int

    Returns
    -------
    float
        Mean perplexity across texts.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", max_length=max_length, truncation=True).to(
            device
        )
        input_ids = inputs["input_ids"]

        if input_ids.shape[1] < 2:
            continue

        with torch.no_grad():
            outputs = model(**inputs, labels=input_ids)
            loss = outputs.loss.item()

        n_tokens = input_ids.shape[1] - 1
        total_loss += loss * n_tokens
        total_tokens += n_tokens

    if total_tokens == 0:
        return float("inf")

    avg_loss = total_loss / total_tokens
    return float(torch.exp(torch.tensor(avg_loss)).item())


def evaluate_edit(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    case: FailureCase,
    paraphrases: list[str] | None = None,
    regression_texts: list[str] | None = None,
    device: str = "cuda",
) -> EditEvaluation:
    """Evaluate the current state of the model on a failure case.

    Call this before and after applying an edit to get before/after measurements,
    or call once with the edit already applied to get the "after" state.

    Parameters
    ----------
    model : nn.Module
        The model (possibly with edit applied).
    tokenizer : PreTrainedTokenizerBase
    case : FailureCase
    paraphrases : list[str], optional
        Paraphrased prompts to test generalization. Same correct/incorrect tokens.
    regression_texts : list[str], optional
        Held-out texts for perplexity measurement.
    device : str

    Returns
    -------
    EditEvaluation
    """
    # Measure on original prompt
    probs = measure_token_probs(
        model, tokenizer, case.prompt, case.correct_token, case.incorrect_token, device
    )

    # Measure on paraphrases
    para_results = []
    if paraphrases:
        for para_prompt in paraphrases:
            para_probs = measure_token_probs(
                model, tokenizer, para_prompt, case.correct_token, case.incorrect_token, device
            )
            para_results.append(
                {
                    "prompt": para_prompt,
                    "p_correct": para_probs["p_correct"],
                    "p_incorrect": para_probs["p_incorrect"],
                }
            )

    # Measure perplexity
    ppl = None
    if regression_texts:
        ppl = measure_perplexity(model, tokenizer, regression_texts, device)

    return EditEvaluation(
        case_id=case.id,
        p_correct_before=0.0,  # caller fills in before/after
        p_correct_after=probs["p_correct"],
        p_incorrect_before=0.0,
        p_incorrect_after=probs["p_incorrect"],
        fix_success=probs["p_correct"] > probs["p_incorrect"],
        p_correct_ratio=0.0,  # caller computes from before/after
        paraphrase_results=para_results,
        perplexity_before=None,
        perplexity_after=ppl,
    )
