"""Tier A deep scan: spoke ablation-based automatic layer discovery.

Wraps the ablation technique proven in EXP-007 into a callable function
for the pipeline's layer selection path. For each layer, disables its
spoke, queries the daemon, and measures how the defect output changes.

Layers are ranked by how much disabling them affects the defect, giving
the pipeline empirically-grounded layer targets even for novel defects.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class AblationScanResult:
    """Result of Tier A ablation scan for a single defect."""

    ranked_layers: list[int]
    fixing_layers: list[int]
    changing_layers: list[int]
    layer_details: dict[int, dict] = field(default_factory=dict)
    baseline_output: str = ""
    elapsed_seconds: float = 0.0


def _strip_thinking(text: str) -> str:
    """Strip thinking/channel blocks from daemon output.

    Daemon thinking-mode format is ``<|channel>thought\\n...<channel|>final``.
    If the closing ``<channel|>`` is present, return the final answer. If only
    the opening ``<|channel>`` is present, the thinking trace was truncated
    before the final answer was emitted — return empty string so downstream
    trivial-substring matches do not pick up words appearing inside the
    thinking trace.
    """
    if "<channel|>" in text:
        return text.rsplit("<channel|>", 1)[-1].strip()
    if "<|channel>" in text:
        return ""
    return text.strip()


def _jaccard_similarity(a: str, b: str) -> float:
    """Word-level Jaccard similarity between two strings."""
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a and not words_b:
        return 1.0
    union = words_a | words_b
    if not union:
        return 1.0
    return len(words_a & words_b) / len(union)


def ablation_scan(
    daemon,
    prompt: str,
    expected: str,
    wrong: str = "",
    n_layers: int = 35,
    max_tokens: int = 100,
    system: str = "",
) -> AblationScanResult:
    """Scan all layers via spoke ablation to find which mediate a defect.

    For each layer, disables its spoke, queries the daemon, checks if
    the defect output changes, and restores the spoke. Returns layers
    ranked by impact on the defect.

    Parameters
    ----------
    daemon
        Object with ``complete(prompt, system, max_tokens) -> str``,
        ``set_gate_biases(biases) -> dict``, and
        ``get_gate_biases() -> dict[int, float]`` methods.
    prompt : str
        The defect-triggering prompt.
    expected : str
        Correct answer substring.
    wrong : str
        Wrong answer substring (from the known defect).
    n_layers : int
        Total spoke layers in the model.
    max_tokens : int
        Max tokens for each completion query.
    system : str
        System prompt for completions.
    """
    t0 = time.time()
    original_biases = daemon.get_gate_biases()

    # If all spokes are disabled (gate <= -5), restore the default ramp
    # so ablation has something to disable. The default Gemma 4 ramp is
    # linear from -2.0 (layer 0) to +2.0 (layer n-1).
    all_disabled = all(b <= -5.0 for b in original_biases.values())
    if all_disabled:
        ramp = {str(i): -2.0 + (4.0 * i / max(n_layers - 1, 1)) for i in range(n_layers)}
        daemon.set_gate_biases(ramp)
        scan_biases = {i: float(ramp[str(i)]) for i in range(n_layers)}
    else:
        scan_biases = dict(original_biases)

    # Baseline: query with all spokes at scan state
    baseline_raw = daemon.complete(prompt, system=system, max_tokens=max_tokens)
    baseline = _strip_thinking(baseline_raw)

    fixing_layers: list[int] = []
    changing_layers: list[int] = []
    layer_details: dict[int, dict] = {}
    similarities: dict[int, float] = {}

    for layer in range(n_layers):
        scan_bias = scan_biases.get(layer, 0.0)
        try:
            daemon.set_gate_biases({str(layer): -10.0})
            raw = daemon.complete(prompt, system=system, max_tokens=max_tokens)
            output = _strip_thinking(raw)
        finally:
            daemon.set_gate_biases({str(layer): scan_bias})

        has_expected = expected.lower() in output.lower()
        has_wrong = wrong.lower() in output.lower() if wrong else False
        fixed = has_expected and not has_wrong
        sim = _jaccard_similarity(output, baseline)

        detail = {
            "output": output[:200],
            "fixed": fixed,
            "has_expected": has_expected,
            "has_wrong": has_wrong,
            "similarity": sim,
            "original_bias": scan_bias,
        }
        layer_details[layer] = detail
        similarities[layer] = sim

        if fixed:
            fixing_layers.append(layer)
        elif sim < 0.9:
            changing_layers.append(layer)

    # Restore original biases (important if we activated a ramp for scanning)
    if all_disabled:
        daemon.set_gate_biases({str(i): -10.0 for i in range(n_layers)})

    # Rank: fixing layers first (by lowest similarity = most change),
    # then changing layers by lowest similarity
    ranked = sorted(fixing_layers, key=lambda ly: similarities[ly])
    ranked += sorted(changing_layers, key=lambda ly: similarities[ly])

    elapsed = time.time() - t0
    return AblationScanResult(
        ranked_layers=ranked,
        fixing_layers=fixing_layers,
        changing_layers=changing_layers,
        layer_details=layer_details,
        baseline_output=baseline[:200],
        elapsed_seconds=elapsed,
    )
