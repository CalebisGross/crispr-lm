"""EXP-040b follow-up: re-analyze ALL 350 sweep pairs through robust_compare.

The EXP-040b verdict was derived from 50 hand-labeled paraphrase-0 pairs.
This script runs :func:`robust_compare` over the full 350-pair sweep
(50 defects × 7 paraphrases) and re-tabulates the EXP-040 headline
metrics — per-defect disagreement counts and the K-of-7 rollups —
under the new comparator.

Why this matters: EXP-040's headline "46/50 defects with ≥4/7
paraphrase disagreement" was measured under ``substring_override``.
If the full pair population has the same 28% comparator-FP rate the
labeled slice exhibited, the headline overstates spoke-influence by
a meaningful margin. Quantifying that shift is the input the
autonomous auto-fix gate (lane A) needs to set its threshold.

Inputs:
  - ``results/sweep_<latest>.json`` — the 350-pair headline sweep at
    max_tokens=64.
  - ``results/tight_<latest>.json`` — the 306 max_tokens=20 re-probes
    of headline-disagreed pairs. For each pair we prefer the tight
    answer where available (more conservative vs verbose-tail FPs)
    and fall back to the headline answer otherwise.

Outputs:
  - ``results/reanalysis_full_<stamp>.json`` with per-defect counts
    (``n_disagreed_robust``, ``n_ambiguous_robust``, ``n_agreed_robust``),
    the K-of-7 rollups, and a baseline-vs-robust flip breakdown.

Run from repo root::

    PYTHONPATH=. python3 studies/exp040_library_sweep/reanalyze_full_sweep.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from crispr_lm.monitor.answer_compare import (
    Agreement,
    looks_truncated,
    robust_compare,
)

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"


def _latest(pattern: str) -> Path:
    return sorted(RESULTS_DIR.glob(pattern))[-1]


def run() -> dict:
    sweep = json.loads(_latest("sweep_*.json").read_text(encoding="utf-8"))
    tight = json.loads(_latest("tight_*.json").read_text(encoding="utf-8"))
    tight_idx = {(r["defect_id"], r["paraphrase_idx"]): r for r in tight["tight_rows"]}

    rows_out: list[dict] = []
    per_defect: dict[int, dict] = {}

    for r in sweep["rows"]:
        did = int(r["defect_id"])
        pidx = int(r["paraphrase_idx"])
        tk = (did, pidx)

        # Prefer tight-pass answers (max_tokens=20) where available, else
        # fall back to the sweep-headline answers (max_tokens=64).
        if tk in tight_idx and tight_idx[tk]["answer_normal_tight"]:
            a = tight_idx[tk]["answer_normal_tight"] or ""
            b = tight_idx[tk]["answer_ablated_tight"] or ""
            source = "tight"
        else:
            a = r["answer_normal"] or ""
            b = r["answer_ablated"] or ""
            source = "sweep"

        a_trunc = looks_truncated(a)
        b_trunc = looks_truncated(b)
        verdict = robust_compare(a, b, a_truncated=a_trunc, b_truncated=b_trunc)

        rows_out.append(
            {
                "defect_id": did,
                "topic": r["topic"],
                "paraphrase_idx": pidx,
                "source": source,
                "baseline_agreed": r["agreed"],
                "robust_verdict": verdict.value,
                "a_truncated_heuristic": a_trunc,
                "b_truncated_heuristic": b_trunc,
            }
        )

        agg = per_defect.setdefault(
            did,
            {
                "defect_id": did,
                "topic": r["topic"],
                "n_prompts": 0,
                "n_agreed_robust": 0,
                "n_disagreed_robust": 0,
                "n_ambiguous_robust": 0,
                "n_disagreed_baseline": 0,
            },
        )
        agg["n_prompts"] += 1
        if verdict == Agreement.AGREE:
            agg["n_agreed_robust"] += 1
        elif verdict == Agreement.DISAGREE:
            agg["n_disagreed_robust"] += 1
        else:
            agg["n_ambiguous_robust"] += 1
        if r["agreed"] is False:
            agg["n_disagreed_baseline"] += 1

    # K-of-7 rollups under each comparator.
    rollup_baseline: dict[str, int] = {}
    rollup_robust_disagree: dict[str, int] = {}
    rollup_robust_disagree_or_ambig: dict[str, int] = {}
    for k in (1, 2, 4, 7):
        rollup_baseline[f"geq_{k}of7"] = sum(
            1 for a in per_defect.values() if a["n_disagreed_baseline"] >= k
        )
        rollup_robust_disagree[f"geq_{k}of7"] = sum(
            1 for a in per_defect.values() if a["n_disagreed_robust"] >= k
        )
        rollup_robust_disagree_or_ambig[f"geq_{k}of7"] = sum(
            1
            for a in per_defect.values()
            if (a["n_disagreed_robust"] + a["n_ambiguous_robust"]) >= k
        )

    # Flip breakdown at pair level.
    flips = {
        "baseline_DISAGREE_robust_AGREE": 0,
        "baseline_DISAGREE_robust_AMBIGUOUS": 0,
        "baseline_DISAGREE_robust_DISAGREE": 0,
        "baseline_AGREE_robust_AGREE": 0,
        "baseline_AGREE_robust_AMBIGUOUS": 0,
        "baseline_AGREE_robust_DISAGREE": 0,
    }
    for r in rows_out:
        baseline = "AGREE" if r["baseline_agreed"] is True else "DISAGREE"
        robust = r["robust_verdict"].upper()
        flips[f"baseline_{baseline}_robust_{robust}"] += 1

    payload = {
        "experiment": "EXP-040b-full-sweep",
        "date": time.strftime("%Y-%m-%d"),
        "source_sweep": _latest("sweep_*.json").name,
        "source_tight": _latest("tight_*.json").name,
        "comparator": "robust_compare (EXP-040b)",
        "truncation_signal": "heuristic",
        "n_pairs": len(rows_out),
        "rows": rows_out,
        "per_defect": list(per_defect.values()),
        "rollup_baseline_disagree": rollup_baseline,
        "rollup_robust_disagree": rollup_robust_disagree,
        "rollup_robust_disagree_or_ambiguous": rollup_robust_disagree_or_ambig,
        "flips": flips,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"reanalysis_full_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console summary.
    print(f"EXP-040b full-sweep re-analysis → {out_path.name}")
    print()
    print(f"Pairs (350 expected): {len(rows_out)}")
    print()
    print("Pair-level flip breakdown:")
    for k, v in flips.items():
        print(f"  {k:40s}: {v:4d}")
    print()
    print("K-of-7 defect rollups (N defects with ≥K paraphrases disagreed):")
    print(f"  {'K':>2s}  {'baseline':>10s}  {'robust_D':>10s}  {'robust_D∪A':>12s}")
    for k in (1, 2, 4, 7):
        print(
            f"  {k:>2d}  {rollup_baseline[f'geq_{k}of7']:>10d}  "
            f"{rollup_robust_disagree[f'geq_{k}of7']:>10d}  "
            f"{rollup_robust_disagree_or_ambig[f'geq_{k}of7']:>12d}"
        )
    return payload


if __name__ == "__main__":
    run()
