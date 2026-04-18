"""Coherence detection: harvest (prompt, generation, memories) triples for review.

The detector does NOT itself judge mismatches — that's an LLM judgment call
and we deliberately keep the judgment step human/agent-driven in this first
phase so we can see what real contradictions look like before automating.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from crispr_lm.self_correct.daemon_tools import complete, get_gate_biases, recall

SYSTEM_THINK = "<|think|>\nAnswer concisely."


def harvest_triple(
    prompt: str,
    *,
    memory_query: str | None = None,
    project: str | None = None,
    recall_limit: int = 5,
    system: str = SYSTEM_THINK,
    daemon_url: str = "http://localhost:9999",
) -> dict[str, Any]:
    """Produce a single (prompt, generation, memories, gate_state) triple.

    Parameters
    ----------
    prompt : str
        The user-facing question/instruction.
    memory_query : str, optional
        Separate query string for memory recall. Defaults to ``prompt``.
        Useful when the question is phrased differently than the stored
        memory's likely embedding neighborhood.
    project : str, optional
        Filter memory recall to a specific project.
    recall_limit : int
        Number of memories to pull for the mismatch context.

    Returns
    -------
    dict
        Captures the full context: generated answer, retrieved memories,
        current gate-bias vector (so we can verify the daemon state was
        stable across the triple), and timing. Designed to be saved to
        JSON so a downstream judge (Claude or a local model) can review
        asynchronously.
    """
    t0 = time.time()

    gen_resp = complete(prompt, system=system, daemon_url=daemon_url)
    gen_elapsed = time.time() - t0

    t1 = time.time()
    mems = recall(
        memory_query or prompt,
        limit=recall_limit,
        project=project,
        daemon_url=daemon_url,
    )
    mem_elapsed = time.time() - t1

    gates = get_gate_biases(daemon_url=daemon_url)

    return {
        "prompt": prompt,
        "memory_query": memory_query or prompt,
        "system": system,
        "generation": {
            "content": gen_resp.get("content", ""),
            "elapsed_ms": gen_resp.get("elapsed_ms"),
            "tokens_used": gen_resp.get("tokens_used"),
            "mean_prob": gen_resp.get("mean_prob"),
        },
        "memories": mems,
        "gate_biases": gates,
        "elapsed_seconds": {
            "generation": gen_elapsed,
            "recall": mem_elapsed,
        },
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def save_triple(triple: dict, path: Path) -> None:
    """Persist a harvested triple to JSON for later judge review."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(triple, f, indent=2, default=str)


def load_triple(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)
