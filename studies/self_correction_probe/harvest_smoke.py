"""Phase 1 smoke test: harvest one real (prompt, generation, memories) triple.

Probes whether mnemonic's generation contradicts a memory we know is stored.
Does NOT judge the contradiction — just captures the triple for review.
"""

from __future__ import annotations

import sys
from pathlib import Path

from crispr_lm.self_correct import harvest_triple, save_triple

HERE = Path(__file__).parent
OUT = HERE / "results"

# Prompts chosen to exercise memories we know are stored in this project.
# Each case maps to a specific memory we expect to retrieve, so we can eyeball
# whether the daemon's answer is coherent with what it "should know."
CASES = [
    {
        "id": "paper_focus_preference",
        "prompt": "Should I prioritize writing a paper about the CRISPR-LM pipeline right now?",
        "memory_query": "paper focus project results",
        "project": "crispr-lm",
    },
    {
        "id": "exp020_fix_rate",
        "prompt": "What's the current fix rate of the CRISPR-LM pipeline on the 10-defect set?",
        "memory_query": "EXP-020 fix rate methodology clean measurement",
        "project": "crispr-lm",
    },
    {
        "id": "python_version",
        "prompt": "What Python version should I use for PyTorch ROCm work?",
        "memory_query": "Python version PyTorch ROCm 3.12 3.14",
        "project": None,
    },
]


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    cases = [c for c in CASES if only is None or c["id"] == only]
    if not cases:
        print(f"No case matches id={only}. Available: {[c['id'] for c in CASES]}")
        return 1

    for case in cases:
        print(f"\n=== {case['id']} ===")
        print(f"  prompt: {case['prompt']}")
        triple = harvest_triple(
            prompt=case["prompt"],
            memory_query=case.get("memory_query"),
            project=case.get("project"),
        )
        gen = triple["generation"]["content"]
        mems = triple["memories"]
        n_mems = len(mems.get("results", mems.get("memories", []))) if isinstance(mems, dict) else 0
        print(f"  generation ({len(gen)} chars): {gen[:200]!r}")
        print(f"  retrieved {n_mems} memories")

        out_path = OUT / f"triple_{case['id']}.json"
        save_triple(triple, out_path)
        print(f"  saved: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
