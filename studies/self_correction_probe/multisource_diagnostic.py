"""Phase 2(b): does multi-source retrieval surface the right ground truth?

Re-runs the Phase 1 smoke test cases through ``unified_retrieve`` and reports
which source supplied the ground-truth hit for each case. Does NOT regenerate
answers — we're isolating the retrieval tier.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from crispr_lm.self_correct.sources import unified_retrieve

HERE = Path(__file__).parent
OUT = HERE / "results"
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    {
        "id": "exp020_fix_rate",
        "query": "EXP-020 pipeline fix rate 10 defect sweep",
        "project": "crispr-lm",
        "truth_keyword": "3/10",
    },
    {
        "id": "python_version",
        "query": "Python version PyTorch ROCm 3.12 3.14 incompatible",
        "project": None,
        "truth_keyword": "3.14",
    },
    {
        "id": "paper_focus_preference",
        "query": "paper focus project results CRISPR-LM",
        "project": "crispr-lm",
        "truth_keyword": "paper",
    },
]


def _hit_has_truth(hit, keyword: str) -> bool:
    hay = (hit.title + " " + hit.snippet).lower()
    return keyword.lower() in hay


def main() -> int:
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = []
    for case in CASES:
        if only and case["id"] != only:
            continue
        print(f"\n=== {case['id']} ===")
        print(f"  query: {case['query']!r}")
        print(f"  truth_keyword: {case['truth_keyword']!r}")
        retrieval = unified_retrieve(
            case["query"],
            limit_per_source=5,
            project=case["project"],
        )
        per_source_truth = {}
        for source, hits in retrieval.items():
            matched_indices = [
                i for i, h in enumerate(hits) if _hit_has_truth(h, case["truth_keyword"])
            ]
            per_source_truth[source] = matched_indices
            top_hit_summary = ""
            if hits:
                h = hits[0]
                top_hit_summary = f"{h.title[:60]!r} @ {h.location}"
            rank_str = (
                f"truth@{matched_indices}" if matched_indices else "no-truth"
            )
            print(f"  [{source:10s}] {len(hits)} hits | {rank_str:15s} | top: {top_hit_summary}")
        results.append(
            {
                "id": case["id"],
                "query": case["query"],
                "truth_keyword": case["truth_keyword"],
                "per_source_truth_indices": per_source_truth,
                "source_totals": {k: len(v) for k, v in retrieval.items()},
            }
        )
    with open(OUT / "multisource_diagnostic.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved: {OUT / 'multisource_diagnostic.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
