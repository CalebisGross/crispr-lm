"""Phase 1 baseline: does injecting retrieved memory into the prompt fix it?

For each harvested triple, build a prompt that includes the top-k retrieved
memories as context, regenerate, and show both answers side-by-side. If RAG
already fixes the contradiction, the spoke-steering novelty has to justify
itself relative to this cheap alternative.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from crispr_lm.self_correct import complete, load_triple

HERE = Path(__file__).parent
OUT = HERE / "results"

RAG_SYSTEM = (
    "<|think|>\n"
    "Answer concisely. You have access to retrieved context from the user's "
    "own memory system below. Trust the retrieved context over any prior "
    "belief; if the context contradicts a default answer, prefer the context."
)


def _extract_final(text: str) -> str:
    if "<channel|>" in text:
        return text.rsplit("<channel|>", 1)[-1].strip()
    if "<|channel>" in text:
        return "(thinking truncated — no final channel)"
    return text.strip()


def _format_memory(m: dict, max_chars: int = 400) -> str:
    summary = m.get("summary") or m.get("text") or m.get("content") or ""
    proj = m.get("project") or "?"
    mtype = m.get("type") or "?"
    return f"[{proj}|{mtype}] {summary[:max_chars]}"


def build_rag_prompt(prompt: str, memories: list[dict], limit: int = 4) -> str:
    lines = ["Retrieved context from memory (use this to inform your answer):"]
    for i, m in enumerate(memories[:limit], 1):
        lines.append(f"  {i}. {_format_memory(m)}")
    lines.append("")
    lines.append(f"Question: {prompt}")
    return "\n".join(lines)


def run_one(triple_path: Path) -> dict:
    triple = load_triple(triple_path)

    baseline_final = _extract_final(triple["generation"]["content"])

    memories = triple["memories"]
    if isinstance(memories, dict):
        mem_list = memories.get("memories") or memories.get("results") or []
    else:
        mem_list = []

    if not mem_list:
        return {
            "case": triple_path.stem,
            "prompt": triple["prompt"],
            "baseline_final": baseline_final,
            "rag_final": "(no memories to inject)",
            "n_memories_used": 0,
        }

    rag_prompt = build_rag_prompt(triple["prompt"], mem_list)
    rag_resp = complete(rag_prompt, system=RAG_SYSTEM, max_tokens=1200)
    rag_final = _extract_final(rag_resp.get("content", ""))

    return {
        "case": triple_path.stem,
        "prompt": triple["prompt"],
        "baseline_final": baseline_final,
        "rag_final": rag_final,
        "n_memories_used": min(4, len(mem_list)),
        "rag_prompt": rag_prompt,
    }


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    paths = sorted(OUT.glob("triple_*.json"))
    if only:
        paths = [p for p in paths if only in p.stem]
    if not paths:
        print("No harvested triples found. Run harvest_smoke.py first.")
        return 1

    results = []
    for p in paths:
        print(f"\n=== {p.stem} ===")
        r = run_one(p)
        results.append(r)
        print(f"  prompt:   {r['prompt']}")
        print(f"  baseline: {r['baseline_final'][:220]}")
        print(f"  RAG:      {r['rag_final'][:220]}")
        print(f"  memories used: {r['n_memories_used']}")

    with open(OUT / "rag_baseline_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
