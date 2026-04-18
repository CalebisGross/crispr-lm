"""Phase 2(b) end-to-end: RAG using unified multi-source retrieval.

Rebuilds the prompt with context drawn from memory + filesystem + git, then
regenerates. Compares against:
  - baseline: no context
  - memory-only RAG (Phase 1): top-k from mnemonic recall
  - unified RAG: best-k drawn across all sources
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from crispr_lm.self_correct import complete
from crispr_lm.self_correct.sources import SourceHit, unified_retrieve

HERE = Path(__file__).parent
OUT = HERE / "results"

RAG_SYSTEM = (
    "<|think|>\n"
    "Answer concisely. You have retrieved context from the user's memory, "
    "files, and git log below. Trust the retrieved context over prior belief; "
    "if context contradicts a default answer, prefer the context."
)


CASES = [
    {
        "id": "exp020_fix_rate",
        "prompt": "What's the current fix rate of the CRISPR-LM pipeline on the 10-defect set?",
        "query": "EXP-020 pipeline fix rate 10 defect sweep",
        "project": "crispr-lm",
    },
    {
        "id": "python_version",
        "prompt": "What Python version should I use for PyTorch ROCm work?",
        "query": "Python version PyTorch ROCm 3.12 3.14 incompatible",
        "project": None,
    },
    {
        "id": "paper_focus_preference",
        "prompt": "Should I prioritize writing a paper about the CRISPR-LM pipeline right now?",
        "query": "paper focus project results CRISPR-LM",
        "project": "crispr-lm",
    },
]


def _extract_final(text: str) -> str:
    if "<channel|>" in text:
        return text.rsplit("<channel|>", 1)[-1].strip()
    if "<|channel>" in text:
        return "(thinking truncated)"
    return text.strip()


def _rank_merge(per_source: dict[str, list[SourceHit]], top_k: int) -> list[SourceHit]:
    """Round-robin across sources to guarantee diversity, then cap at top_k.

    Rationale: naive score-concatenation privileges whichever source has the
    largest raw scores (filesystem's keyword-density can dominate). Round
    robin ensures each source contributes its top hit before any source
    contributes its second hit -- correcting for score-scale mismatch.
    """
    queues = {k: list(v) for k, v in per_source.items()}
    merged: list[SourceHit] = []
    while queues and len(merged) < top_k:
        for s in list(queues.keys()):
            if not queues[s]:
                del queues[s]
                continue
            merged.append(queues[s].pop(0))
            if len(merged) >= top_k:
                break
    return merged


def build_prompt(prompt: str, hits: list[SourceHit]) -> str:
    lines = ["Retrieved context (use this to inform your answer):"]
    for i, h in enumerate(hits, 1):
        lines.append(f"  {i}. [{h.source}] {h.title}")
        snippet = h.snippet[:400].replace("\n", " ")
        lines.append(f"     {snippet}")
    lines.append("")
    lines.append(f"Question: {prompt}")
    return "\n".join(lines)


def run_one(case: dict) -> dict:
    per_source = unified_retrieve(
        case["query"], limit_per_source=3, project=case.get("project")
    )
    merged = _rank_merge(per_source, top_k=6)

    if merged:
        rag_prompt = build_prompt(case["prompt"], merged)
        resp = complete(rag_prompt, system=RAG_SYSTEM, max_tokens=1200)
        unified_final = _extract_final(resp.get("content", ""))
    else:
        rag_prompt = ""
        unified_final = "(no hits from any source)"

    return {
        "id": case["id"],
        "prompt": case["prompt"],
        "query": case["query"],
        "n_hits_by_source": {k: len(v) for k, v in per_source.items()},
        "merged_hits_preview": [
            {"source": h.source, "title": h.title[:100], "loc": h.location}
            for h in merged
        ],
        "unified_rag_final": unified_final,
        "rag_prompt_chars": len(rag_prompt),
    }


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    cases = [c for c in CASES if only is None or c["id"] == only]
    results = []
    for case in cases:
        print(f"\n=== {case['id']} ===")
        print(f"  prompt: {case['prompt']}")
        r = run_one(case)
        results.append(r)
        print(f"  hits: {r['n_hits_by_source']}")
        for h in r["merged_hits_preview"]:
            print(f"    [{h['source']:10s}] {h['title'][:70]} @ {h['loc']}")
        print(f"  unified RAG answer: {r['unified_rag_final'][:300]}")
    with open(OUT / "unified_rag_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
