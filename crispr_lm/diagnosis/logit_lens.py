"""Logit lens: decode the residual stream at each layer into vocabulary space.

The logit lens (nostalgebraist 2020, Belrose et al. 2023) projects the residual
stream at each layer's output through the model's final layer-norm and unembed
matrix, producing a per-layer next-token distribution. This reveals *where*
the model commits to a particular token during its forward pass.

Why this beats causal tracing for CRISPR-LM defect localization
----------------------------------------------------------------
Meng-style causal tracing (noise-and-restore) measures recovery of P(correct)
when restoring a component's activation in an embedding-corrupted forward pass.
It breaks down when:
- The answer spans multiple tokens (e.g. "12" tokenizes as space+1+2)
- Base P(correct) is near zero so there's no signal to recover
- The defect is a preference between full-response styles, not a single token

Logit lens sidesteps these problems. It measures each layer's current "opinion"
about the next token directly. For a defect with answers "12" vs "one", we can
track P("12") and P("one") across layers and find the layer where the wrong
answer overtakes the right one — that's where the misconception is constructed
and where a corrective spoke should be trained.

Usage
-----
    result = logit_lens(
        model, tokenizer,
        prompt="How many time zones does France have? The answer is",
        candidate_tokens=[" 12", " one", " twelve"],
    )
    edit_layers = find_commitment_layers(result, correct=" 12", wrong=" one")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerBase

from crispr_lm.tracing.hooks import detect_model_structure, get_module_by_name


@dataclass
class LogitLensResult:
    """Per-layer next-token probabilities via residual-stream decoding.

    Attributes
    ----------
    prompt : str
        The prompt fed to the model.
    candidates : list[tuple[str, int]]
        (token_string, token_id) pairs being tracked.
    probs : dict[str, list[float]]
        token_string -> list of P(token) at each layer's output.
    top_tokens : list[str]
        Argmax token string at each layer (what the model "thinks" the answer
        is when decoded from that layer's residual stream).
    final_output_token : str
        The token the actual final forward pass produces. Sanity check against
        probs[...][-1].
    layer_indices : list[int]
        Layer indices 0..n_layers-1.
    """

    prompt: str
    candidates: list[tuple[str, int]]
    probs: dict[str, list[float]]
    top_tokens: list[str]
    final_output_token: str
    layer_indices: list[int] = field(default_factory=list)


def _find_final_norm(model: nn.Module) -> nn.Module:
    """Locate the final layer norm applied to the residual stream before the
    unembedding head. Handles common HF architectures."""
    for path in ("model.norm", "model.language_model.norm"):
        try:
            return get_module_by_name(model, path)
        except AttributeError:
            continue
    raise ValueError(f"No final norm found on {type(model).__name__}")


def _find_unembed(model: nn.Module) -> nn.Module:
    """Locate the unembedding head (lm_head). Supports tied-embedding models
    where lm_head is a Linear module sharing weight with embed_tokens."""
    for path in ("lm_head", "model.lm_head"):
        try:
            head = get_module_by_name(model, path)
            if callable(head):
                return head
        except AttributeError:
            continue
    raise ValueError(f"No lm_head found on {type(model).__name__}")


def _first_token_id(tokenizer: PreTrainedTokenizerBase, text: str) -> tuple[int | None, str]:
    """Encode ``text`` and return (first_token_id, first_token_string).

    Returns (None, "") if tokenization yields no tokens.
    """
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        return None, ""
    return ids[0], tokenizer.decode([ids[0]])


@torch.no_grad()
def logit_lens(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    candidate_tokens: list[str],
    *,
    include_top1: bool = True,
) -> LogitLensResult:
    """Compute per-layer next-token probabilities for tracked candidates.

    For each decoder layer, captures the residual stream at the layer's output,
    applies the model's final norm + unembed, softmax, and extracts the
    probability for each candidate token at the final sequence position.

    Parameters
    ----------
    model : nn.Module
        An HF causal LM. Must have ``model.layers`` or ``model.language_model.layers``.
    tokenizer : PreTrainedTokenizerBase
    prompt : str
        Input prompt. Probabilities are taken at the final position
        (next-token after the full prompt).
    candidate_tokens : list[str]
        Token strings to track, e.g. ``[" 12", " one"]``. Each is tokenized
        and its first token ID is used as the probe.
    include_top1 : bool
        If True, also record the argmax decode at each layer.

    Returns
    -------
    LogitLensResult
    """
    layers_prefix, _ = detect_model_structure(model)
    layers = get_module_by_name(model, layers_prefix)
    n_layers = len(layers)

    candidates: list[tuple[str, int]] = []
    for cand in candidate_tokens:
        tid, decoded = _first_token_id(tokenizer, cand)
        if tid is None:
            continue
        candidates.append((cand, tid))
    if not candidates:
        raise ValueError(f"No candidate tokens tokenized: {candidate_tokens}")

    device = next(model.parameters()).device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    captured: dict[int, torch.Tensor] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []
    for i in range(n_layers):
        layer_mod = get_module_by_name(model, f"{layers_prefix}.{i}")

        def make_hook(idx: int):
            def hook(_m, _a, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()

            return hook

        hooks.append(layer_mod.register_forward_hook(make_hook(i)))

    try:
        model_out = model(input_ids)
    finally:
        for h in hooks:
            h.remove()

    final_norm = _find_final_norm(model)
    unembed = _find_unembed(model)

    probs_per_layer: dict[str, list[float]] = {s: [] for s, _ in candidates}
    top_tokens: list[str] = []

    for i in range(n_layers):
        h = captured[i][:, -1, :]
        normed = final_norm(h)
        logits = unembed(normed)
        probs = torch.softmax(logits.float(), dim=-1)[0]
        for cand_str, tid in candidates:
            probs_per_layer[cand_str].append(float(probs[tid]))
        if include_top1:
            top_id = int(probs.argmax())
            top_tokens.append(tokenizer.decode([top_id]))

    final_logits = model_out.logits[:, -1, :]
    final_top_id = int(torch.softmax(final_logits.float(), dim=-1)[0].argmax())
    final_decoded = tokenizer.decode([final_top_id])

    return LogitLensResult(
        prompt=prompt,
        candidates=candidates,
        probs=probs_per_layer,
        top_tokens=top_tokens,
        final_output_token=final_decoded,
        layer_indices=list(range(n_layers)),
    )


# Thresholds for detecting the "base-correct" regime at the final layer.
# When P(correct) dominates P(wrong) by at least this margin AND exceeds this
# absolute floor at the final layer, we switch from the steepest-rise ranker
# (which targets layers where the wrong answer is constructed) to a
# P(correct)-magnitude ranker (which targets layers where the correct answer
# is most strongly represented).
_BASE_CORRECT_MARGIN = 0.1
_BASE_CORRECT_FLOOR = 0.1


def find_commitment_layers(
    result: LogitLensResult,
    correct: str,
    wrong: str,
    top_k: int = 3,
) -> list[int]:
    """Return layer indices that are the best targets for corrective spoke training.

    Two regimes, auto-detected from the final-layer probabilities:

    **base-wrong (default)**: P(wrong) dominates or is comparable at the final
    layer. For each layer L, compute delta[L] = P(wrong) - P(correct) and rank
    layers by the magnitude of its derivative |d delta / dL|. Targets the
    layers where the wrong answer is being constructed — nudge here to catch
    the misconception before it locks in.

    **base-correct**: P(correct) dominates P(wrong) by ``_BASE_CORRECT_MARGIN``
    at the final layer and exceeds ``_BASE_CORRECT_FLOOR``. The steepest-rise
    ranker otherwise falls back on early-layer transient P(wrong) blips
    because delta is uniformly negative and nearly flat through the late
    layers that actually carry the correct signal. Rank by P(correct)
    descending instead — returns the layers where the correct answer is
    most strongly represented.

    Parameters
    ----------
    result : LogitLensResult
    correct : str
        Candidate string for the desired answer (must be in result.probs).
    wrong : str
        Candidate string for the defect answer.
    top_k : int
        Number of layers to return.

    Returns
    -------
    list[int]
        Layer indices sorted ascending.
    """
    if correct not in result.probs or wrong not in result.probs:
        raise KeyError(
            f"Candidate probs missing. Have {list(result.probs.keys())}, "
            f"need {correct!r} and {wrong!r}"
        )

    pc = np.asarray(result.probs[correct])
    pw = np.asarray(result.probs[wrong])

    base_correct = (
        pc[-1] > pw[-1] + _BASE_CORRECT_MARGIN and pc[-1] > _BASE_CORRECT_FLOOR
    )
    if base_correct:
        order = np.argsort(-pc)
    else:
        delta = pw - pc
        rise = np.diff(delta, prepend=delta[0])
        order = np.argsort(-np.abs(rise))

    chosen = sorted(int(i) for i in order[:top_k])
    return chosen


def format_trajectory(
    result: LogitLensResult,
    tokens_to_show: list[str] | None = None,
    width: int = 40,
) -> str:
    """Render a per-layer probability trajectory as a monospace text chart.

    Useful for terminal-based inspection. For each layer, prints the layer
    index, a bar per tracked token scaled to ``width``, and the argmax token.

    Parameters
    ----------
    result : LogitLensResult
    tokens_to_show : list[str], optional
        Subset of candidate strings to visualize. Defaults to all.
    width : int
        Bar width in characters.

    Returns
    -------
    str
        Multi-line chart.
    """
    tokens = tokens_to_show or [s for s, _ in result.candidates]
    maxp = max(max(result.probs[t]) for t in tokens) or 1.0
    lines = [f"Prompt: {result.prompt!r}"]
    lines.append(f"Final output token: {result.final_output_token!r}")
    header = "  L  " + "  ".join(f"{t!r:>12}" for t in tokens) + "  top1"
    lines.append(header)
    lines.append("-" * len(header))
    for i in result.layer_indices:
        parts = [f"{i:3d}  "]
        for t in tokens:
            p = result.probs[t][i]
            bar_len = int(round(p / maxp * width))
            parts.append(f"{p:.4f} {'#' * bar_len:<{width}}")
        if result.top_tokens:
            parts.append(f"{result.top_tokens[i]!r}")
        lines.append(" ".join(parts))
    lines.append(f"(bars scaled to max observed P = {maxp:.4f})")
    return "\n".join(lines)
