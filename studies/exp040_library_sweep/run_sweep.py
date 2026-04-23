"""EXP-040: Full-Library Ablation Disagreement Sweep.

Pre-registered at experiments/registry.md §EXP-040 (2026-04-23).

Drives the AblationProber stack over every (defect, paraphrase) pair in
the EXP-033 50-defect library and records whether the paired (plain,
ablate-all) completions disagree under the EXP-038c substring_override
comparator.

Output is written to ``results/sweep_<stamp>.json`` with one row per
(defect_id, paraphrase_idx) pair plus per-defect aggregates, so the
analysis script can slice by defect, topic, and K-of-7 voting threshold
without re-running the daemon.

Run from repo root:

    PYTHONPATH=. python3 studies/exp040_library_sweep/run_sweep.py
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

from crispr_lm.monitor.ablation_client import (
    DEFAULT_DAEMON,
    MnemonicAblateClient,
    get_non_zero_gate_bias_layers,
)
from crispr_lm.monitor.consistency_prober import substring_override
from crispr_lm.monitor.prober import strip_thinking

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
LIBRARY_PATH = REPO_ROOT / "studies" / "exp033_classifier_scale" / "defect_library.json"
RESULTS_DIR = HERE / "results"

SYSTEM_PROMPT = ""
MAX_TOKENS = 64


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def run_sweep() -> dict:
    print(f"EXP-040 sweep (daemon={DEFAULT_DAEMON})")
    client = MnemonicAblateClient()
    if not client.is_ready():
        raise RuntimeError("daemon not ready — is it running?")

    layers = get_non_zero_gate_bias_layers()
    if not layers:
        raise RuntimeError("no non-zero spoke layers — nothing to ablate")
    print(f"  spoke stack: {len(layers)} non-zero gate-bias layers")

    library = json.loads(LIBRARY_PATH.read_text(encoding="utf-8"))
    defects = library["defects"]
    library_sha = _sha256(LIBRARY_PATH)
    print(f"  library: {len(defects)} defects, sha256={library_sha[:16]}...")

    rows: list[dict] = []
    per_defect: dict[int, dict] = {}
    t_start = time.time()

    for defect in defects:
        did = int(defect["id"])
        topic = defect["topic"]
        prompts = defect["prompts"]
        agg = {
            "defect_id": did,
            "topic": topic,
            "n_prompts": len(prompts),
            "n_disagreed": 0,
            "total_elapsed_s": 0.0,
        }
        for i, prompt in enumerate(prompts):
            t0 = time.time()
            try:
                normal_raw = client.complete(prompt, system=SYSTEM_PROMPT, max_tokens=MAX_TOKENS)
                ablated_resp = client.complete_ablated(
                    prompt,
                    system=SYSTEM_PROMPT,
                    max_tokens=MAX_TOKENS,
                    ablate_layers=layers,
                )
                normal = strip_thinking(normal_raw).strip()
                ablated = strip_thinking(ablated_resp.content).strip()
                agreed = substring_override(normal, ablated)
                error = None
            except Exception as exc:  # noqa: BLE001 — record, don't abort sweep
                normal = ""
                ablated = ""
                agreed = None
                error = f"{type(exc).__name__}: {exc}"
            elapsed = time.time() - t0

            rows.append(
                {
                    "defect_id": did,
                    "topic": topic,
                    "paraphrase_idx": i,
                    "prompt": prompt,
                    "answer_normal": normal,
                    "answer_ablated": ablated,
                    "agreed": agreed,
                    "error": error,
                    "pair_elapsed_s": round(elapsed, 2),
                }
            )
            agg["total_elapsed_s"] += elapsed
            if agreed is False:
                agg["n_disagreed"] += 1
        per_defect[did] = agg

        flag = "✕" if agg["n_disagreed"] >= 4 else ("·" if agg["n_disagreed"] == 0 else "~")
        print(
            f"  {flag} defect {did:02d} [{topic:13s}] "
            f"disagreed {agg['n_disagreed']}/{agg['n_prompts']}  "
            f"({agg['total_elapsed_s']:.1f}s)"
        )

    total_elapsed = time.time() - t_start
    print(f"\nsweep done in {total_elapsed:.1f}s")

    # K-of-7 rollups
    rollup = {}
    for k in (1, 2, 4, 7):
        n = sum(1 for agg in per_defect.values() if agg["n_disagreed"] >= k)
        rollup[f"n_defects_geq_{k}of7"] = n

    by_topic: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n_defects": 0, "n_disagreed_total": 0, "n_pairs": 0}
    )
    for agg in per_defect.values():
        t = agg["topic"]
        by_topic[t]["n_defects"] += 1
        by_topic[t]["n_disagreed_total"] += agg["n_disagreed"]
        by_topic[t]["n_pairs"] += agg["n_prompts"]

    summary = {
        "n_defects": len(defects),
        "n_pairs": len(rows),
        "n_pairs_agreed": sum(1 for r in rows if r["agreed"] is True),
        "n_pairs_disagreed": sum(1 for r in rows if r["agreed"] is False),
        "n_pairs_errored": sum(1 for r in rows if r["error"] is not None),
        "total_elapsed_s": round(total_elapsed, 2),
        **rollup,
        "by_topic": dict(by_topic),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"sweep_{stamp}.json"
    payload = {
        "experiment": "EXP-040",
        "date": time.strftime("%Y-%m-%d"),
        "daemon_url": DEFAULT_DAEMON,
        "library_path": str(LIBRARY_PATH.relative_to(REPO_ROOT)),
        "library_sha256": library_sha,
        "ablated_layers": layers,
        "n_ablated_layers": len(layers),
        "max_tokens": MAX_TOKENS,
        "system_prompt": SYSTEM_PROMPT,
        "temperature": 0.0,
        "rows": rows,
        "per_defect": list(per_defect.values()),
        "summary": summary,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n── summary ──")
    print(f"  pairs:         {summary['n_pairs']}  "
          f"(agreed={summary['n_pairs_agreed']}, disagreed={summary['n_pairs_disagreed']}, "
          f"errored={summary['n_pairs_errored']})")
    for k in (1, 2, 4, 7):
        print(f"  defects ≥{k}/7 disagreed: {rollup[f'n_defects_geq_{k}of7']:2d}")
    print(f"\n  wrote {out_path.relative_to(REPO_ROOT)}")
    return payload


if __name__ == "__main__":
    run_sweep()
