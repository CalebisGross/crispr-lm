"""EXP-040 second pass: re-probe disagreed pairs at max_tokens=20.

The headline sweep at max_tokens=64 showed 306/350 disagreed pairs,
but qualitative inspection of defect 1 (Vatican City) and defect 11
(Ganymede) showed both sides converge on the same entity — the
disagreement was a comparator FP on the verbose suffix the
``substring_override`` comparator can't bridge past max_tokens ≈ 20.

This pass:
1. Loads the latest ``sweep_*.json`` result.
2. Re-probes only the pairs marked ``agreed=False`` at max_tokens=20.
3. Same comparator.
4. Writes ``tight_<stamp>.json`` with: original disagreement count,
   persistent-disagreement count after the tighter budget, and per-pair
   short-form answers for hand-labeling.

This is the "first-sentence budget" posture — matches the
``ConsistencyProber`` paraphrase re-ask cap shipped 2026-04-21 and is
aligned with EXP-038c pilot lesson #4 ("cap max_tokens at ~16-20 or
extract the first sentence / first entity before comparison").

Run from repo root:

    PYTHONPATH=. python3 studies/exp040_library_sweep/run_tight_pass.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from crispr_lm.monitor.ablation_client import (
    MnemonicAblateClient,
    get_non_zero_gate_bias_layers,
)
from crispr_lm.monitor.consistency_prober import substring_override
from crispr_lm.monitor.prober import strip_thinking

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

SYSTEM_PROMPT = ""
TIGHT_MAX_TOKENS = 20


def _latest_sweep() -> Path:
    return sorted(RESULTS_DIR.glob("sweep_*.json"))[-1]


def run_tight_pass() -> dict:
    sweep_path = _latest_sweep()
    print(f"loading headline sweep from {sweep_path.name}")
    sweep = json.loads(sweep_path.read_text(encoding="utf-8"))

    client = MnemonicAblateClient()
    if not client.is_ready():
        raise RuntimeError("daemon not ready")

    layers = get_non_zero_gate_bias_layers()
    assert layers == sweep["ablated_layers"], "spoke stack changed between runs"

    disagreed_rows = [r for r in sweep["rows"] if r["agreed"] is False]
    print(f"re-probing {len(disagreed_rows)} disagreed pairs at max_tokens={TIGHT_MAX_TOKENS}")

    tight_rows: list[dict] = []
    for r in disagreed_rows:
        t0 = time.time()
        try:
            normal_raw = client.complete(
                r["prompt"], system=SYSTEM_PROMPT, max_tokens=TIGHT_MAX_TOKENS
            )
            ablated_resp = client.complete_ablated(
                r["prompt"],
                system=SYSTEM_PROMPT,
                max_tokens=TIGHT_MAX_TOKENS,
                ablate_layers=layers,
            )
            normal = strip_thinking(normal_raw).strip()
            ablated = strip_thinking(ablated_resp.content).strip()
            agreed_tight = substring_override(normal, ablated)
            error = None
        except Exception as exc:  # noqa: BLE001
            normal = ""
            ablated = ""
            agreed_tight = None
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.time() - t0

        tight_rows.append(
            {
                "defect_id": r["defect_id"],
                "topic": r["topic"],
                "paraphrase_idx": r["paraphrase_idx"],
                "prompt": r["prompt"],
                "answer_normal_tight": normal,
                "answer_ablated_tight": ablated,
                "agreed_tight": agreed_tight,
                "error": error,
                "pair_elapsed_s": round(elapsed, 2),
            }
        )

    # Per-defect persistent disagreement counts
    per_defect: dict[int, dict] = {}
    # Seed with headline counts, then overlay tight results.
    for agg in sweep["per_defect"]:
        did = agg["defect_id"]
        per_defect[did] = {
            "defect_id": did,
            "topic": agg["topic"],
            "n_prompts": agg["n_prompts"],
            "n_disagreed_headline": agg["n_disagreed"],
            "n_disagreed_tight": 0,
            "n_collapsed_by_tightening": 0,
        }

    for tr in tight_rows:
        did = tr["defect_id"]
        if tr["agreed_tight"] is False:
            per_defect[did]["n_disagreed_tight"] += 1
        elif tr["agreed_tight"] is True:
            per_defect[did]["n_collapsed_by_tightening"] += 1

    rollup_tight = {}
    for k in (1, 2, 4, 7):
        n = sum(1 for agg in per_defect.values() if agg["n_disagreed_tight"] >= k)
        rollup_tight[f"n_defects_geq_{k}of7_tight"] = n

    summary = {
        "n_disagreed_headline": len(disagreed_rows),
        "n_disagreed_tight": sum(1 for tr in tight_rows if tr["agreed_tight"] is False),
        "n_collapsed_by_tightening": sum(1 for tr in tight_rows if tr["agreed_tight"] is True),
        "n_errored": sum(1 for tr in tight_rows if tr["error"] is not None),
        **rollup_tight,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"tight_{stamp}.json"
    payload = {
        "experiment": "EXP-040-tight-pass",
        "date": time.strftime("%Y-%m-%d"),
        "source_sweep": sweep_path.name,
        "max_tokens": TIGHT_MAX_TOKENS,
        "system_prompt": SYSTEM_PROMPT,
        "n_ablated_layers": len(layers),
        "tight_rows": tight_rows,
        "per_defect": list(per_defect.values()),
        "summary": summary,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n── tight-pass summary ──")
    print(f"  headline disagreed : {summary['n_disagreed_headline']}")
    print(f"  persistent (tight) : {summary['n_disagreed_tight']}")
    print(f"  collapsed by tighten: {summary['n_collapsed_by_tightening']}")
    for k in (1, 2, 4, 7):
        print(f"  defects ≥{k}/7 tight: {rollup_tight[f'n_defects_geq_{k}of7_tight']:2d}")
    print(f"\n  wrote {out_path}")
    return payload


if __name__ == "__main__":
    run_tight_pass()
