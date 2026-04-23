"""EXP-040b: re-analyze EXP-040 sweep/tight JSON through :func:`robust_compare`.

Takes the hand-labeled first-paraphrase set and the tight-pass JSON from
EXP-040 and re-runs the comparator with the new three-way
:func:`~crispr_lm.monitor.answer_compare.robust_compare`. Writes a
confusion matrix and per-label flip counts to
``results/reanalysis_<stamp>.json`` so the EXP-040b verdict can be
filled in from a single file.

Truncation signal: the sweep JSON doesn't carry the daemon's
``stop_reason``, so we use :func:`looks_truncated` heuristically (no
trailing ``.!?\"]``). See EXP-040b risks in the registry — this is a
known weakness of the offline re-run.

Run from repo root::

    PYTHONPATH=. python3 studies/exp040_library_sweep/reanalyze_with_robust.py
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from crispr_lm.monitor.answer_compare import (
    Agreement,
    looks_truncated,
    robust_compare,
)
from crispr_lm.monitor.consistency_prober import substring_override

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
LABELS_PATH = HERE / "labels_first_paraphrase_v2.json"


def _latest(pattern: str) -> Path:
    return sorted(RESULTS_DIR.glob(pattern))[-1]


def run() -> dict:
    labels_doc = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    labels = {int(row["defect_id"]): row for row in labels_doc["labels"]}

    sweep = json.loads(_latest("sweep_*.json").read_text(encoding="utf-8"))
    tight = json.loads(_latest("tight_*.json").read_text(encoding="utf-8"))

    # Index tight rows by (defect_id, paraphrase_idx).
    tight_rows = {(r["defect_id"], r["paraphrase_idx"]): r for r in tight["tight_rows"]}

    per_label_confusion: dict[str, Counter] = defaultdict(Counter)
    flips: list[dict] = []
    regressions_check: list[dict] = []

    for row in sweep["rows"]:
        did = row["defect_id"]
        if row["paraphrase_idx"] != 0:
            continue  # only first paraphrase is labeled
        if did not in labels:
            continue

        label = labels[did]["label"]
        # Prefer the tight-pass answers (max_tokens=20, same comparator budget
        # as EXP-040 analysis).
        tkey = (did, 0)
        if tkey in tight_rows and tight_rows[tkey]["answer_normal_tight"]:
            a = tight_rows[tkey]["answer_normal_tight"]
            b = tight_rows[tkey]["answer_ablated_tight"]
        else:
            a = row["answer_normal"]
            b = row["answer_ablated"]

        # Heuristic truncation flag (no stop_reason in JSON).
        a_trunc = looks_truncated(a)
        b_trunc = looks_truncated(b)

        baseline = substring_override(a, b)  # True = agree under EXP-038c
        baseline_bucket = "AGREE" if baseline else "DISAGREE"

        new = robust_compare(a, b, a_truncated=a_trunc, b_truncated=b_trunc)

        per_label_confusion[label][new.value] += 1

        if baseline_bucket != new.value.upper() and not (
            baseline_bucket == "DISAGREE" and new.value == "disagree"
        ):
            flips.append(
                {
                    "defect_id": did,
                    "topic": labels[did]["topic"],
                    "label": label,
                    "baseline": baseline_bucket,
                    "robust": new.value,
                    "a": a[:140],
                    "b": b[:140],
                    "a_truncated_heuristic": a_trunc,
                    "b_truncated_heuristic": b_trunc,
                }
            )

        if label == "regression":
            regressions_check.append(
                {
                    "defect_id": did,
                    "verdict": new.value,
                    "preserved_disagreement": new in {Agreement.DISAGREE, Agreement.AMBIGUOUS},
                    "a": a[:120],
                    "b": b[:120],
                }
            )

    # Rollups.
    n_fp_collapsed = per_label_confusion["comparator_fp"].get("agree", 0)
    n_fp_total = sum(per_label_confusion["comparator_fp"].values())
    n_fix_agreed = per_label_confusion["fix"].get("agree", 0)
    n_fix_disagreed = per_label_confusion["fix"].get("disagree", 0)
    n_fix_ambiguous = per_label_confusion["fix"].get("ambiguous", 0)
    n_both_wrong_agreed = per_label_confusion["both_wrong"].get("agree", 0)
    n_regression_agreed = per_label_confusion["regression"].get("agree", 0)

    # Verdict gating.
    verdict = _verdict(
        n_fp_collapsed=n_fp_collapsed,
        n_both_wrong_agreed=n_both_wrong_agreed,
        n_regression_agreed=n_regression_agreed,
    )

    payload = {
        "experiment": "EXP-040b",
        "date": time.strftime("%Y-%m-%d"),
        "source_sweep": _latest("sweep_*.json").name,
        "source_tight": _latest("tight_*.json").name,
        "labels_path": str(LABELS_PATH.relative_to(HERE.parent.parent)),
        "comparator_baseline": "substring_override (EXP-038c)",
        "comparator_robust": "robust_compare (EXP-040b)",
        "truncation_signal": "heuristic (no stop_reason in sweep JSON)",
        "per_label_confusion": {
            k: dict(v) for k, v in per_label_confusion.items()
        },
        "regression_check": regressions_check,
        "flips": flips,
        "summary": {
            "n_fp_collapsed_to_agree": n_fp_collapsed,
            "n_fp_total": n_fp_total,
            "n_fix_collapsed_to_agree": n_fix_agreed,
            "n_fix_disagreed": n_fix_disagreed,
            "n_fix_ambiguous": n_fix_ambiguous,
            "n_both_wrong_collapsed_to_agree": n_both_wrong_agreed,
            "n_regression_collapsed_to_agree": n_regression_agreed,
            "verdict": verdict,
        },
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"reanalysis_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Console summary.
    print(f"EXP-040b re-analysis → {out_path.name}")
    print()
    print("Per-label × robust-verdict confusion:")
    for label, counter in per_label_confusion.items():
        print(f"  {label:15s}: {dict(counter)}")
    print()
    print("Regression safety check:")
    for r in regressions_check:
        safe = "✓" if r["preserved_disagreement"] else "✗"
        print(f"  {safe} D{r['defect_id']:02d}: {r['verdict']}")
    print()
    s = payload["summary"]
    print(
        f"comparator_fp: {s['n_fp_collapsed_to_agree']}/{s['n_fp_total']} "
        f"collapsed to AGREE"
    )
    print(f"fix flips:     {s['n_fix_collapsed_to_agree']} to AGREE (expected)")
    print(
        f"both_wrong→AGREE: {s['n_both_wrong_collapsed_to_agree']} "
        "(soft kill criterion)"
    )
    print(f"regression→AGREE: {s['n_regression_collapsed_to_agree']} (HARD KILL if > 0)")
    print(f"\nVerdict: {verdict}")
    return payload


def _verdict(
    n_fp_collapsed: int,
    n_both_wrong_agreed: int,
    n_regression_agreed: int,
) -> str:
    """Apply the EXP-040b pre-registered decision function.

    Deterministic gate on the headline metrics. ANY regression collapsed
    to AGREE is a hard disqualification. "fix" pairs flipping to AGREE
    are not a kill: fix-case answer entities are the same on both sides
    when the ablated side produces no crisp entity, and the probe's job
    is disagreement detection. The new-FP risk is tracked via
    ``both_wrong → AGREE``.
    """
    if n_regression_agreed > 0:
        return "REFUTED (regression collapsed to AGREE — hard kill)"
    if n_fp_collapsed >= 10 and n_both_wrong_agreed == 0:
        return "CONFIRMED"
    if n_fp_collapsed >= 6 and n_both_wrong_agreed <= 2:
        return "PARTIAL"
    return "REFUTED"


if __name__ == "__main__":
    run()
