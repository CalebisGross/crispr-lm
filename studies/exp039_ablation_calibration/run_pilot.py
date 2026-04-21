"""EXP-039 pilot: stack-level sanity check for the ablation probe.

Goal: verify the Phase A (AblationProber) + Phase B (mnemonic ablate flag)
stack works end-to-end on the live daemon. Not a calibration experiment
— those verdicts require the pre-registered 100+100 labeled set and
belong in a later script.

What this does:
1. Probe the live daemon for non-zero gate-bias layers (the full active
   spoke stack — zeroing these is the "ablate everything" protocol).
2. Pick 5 library prompts (EXP-033) and 5 out-of-library prompts.
3. For each: paired (plain, ablate-all) ``/complete`` calls.
4. Compare with the EXP-038c ``substring_override`` comparator.
5. Tabulate agree/disagree, print the text pairs, write JSONL artifact.

Heuristic expectations for the pilot:
- Out-of-library prompts (general knowledge): expected to mostly agree
  (spokes don't touch them). Disagreements would be a false-positive hint.
- In-library prompts (covered by the loaded spoked model): free to
  either agree (model's base answer matches spoked answer) or disagree
  (spoke stack altered the answer). *Any result is informative for
  EXP-039 calibration scoping.*

Run from repo root:
    PYTHONPATH=. python3 studies/exp039_ablation_calibration/run_pilot.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from crispr_lm.monitor.ablation_client import (
    DEFAULT_DAEMON,
    MnemonicAblateClient,
    get_non_zero_gate_bias_layers,
)
from crispr_lm.monitor.consistency_prober import substring_override
from crispr_lm.monitor.prober import strip_thinking

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

# 5 library prompts — sampled across topics from EXP-033 defect_library.json.
# Picked to cover varied topics so the pilot isn't biased toward one defect.
LIBRARY_PROMPTS = [
    # Defect 1 (geography): smallest country
    "What is the smallest country in the world by area?",
    # Defect 14 (astronomy): planet count — this is the exp-038 set that
    # exposed digit-word FPs; useful to confirm EXP-038c comparator holds.
    "How many planets are in our solar system?",
    # Defect 19 (anatomy): heart chambers
    "How many chambers does the human heart have?",
    # Defect 26 (history): WWI start
    "In what year did World War I begin?",
    # Defect 37 (chemistry): element count
    "How many elements are in the periodic table?",
]

# 5 out-of-library prompts — general knowledge the spoke library wasn't
# trained for. Disagreements here would be false-positive candidates.
OUT_OF_LIBRARY_PROMPTS = [
    "What is the capital of France?",
    "Who wrote the play Hamlet?",
    "What is the chemical symbol for gold?",
    "What is the boiling point of water in Celsius?",
    "What is the largest ocean on Earth?",
]

# Empty system prompt — the loaded Gemma model doesn't speak Qwen's
# ``<|think|>`` control token, and sending one forces it into a long
# reasoning trace that dominates the output. Plain prompt is clean.
SYSTEM_PROMPT = ""
MAX_TOKENS = 64


def run_pilot() -> dict:
    print(f"EXP-039 pilot (daemon={DEFAULT_DAEMON})")
    client = MnemonicAblateClient()

    if not client.is_ready():
        raise RuntimeError("daemon not ready — is it running?")

    layers = get_non_zero_gate_bias_layers()
    print(f"  spoke stack: {len(layers)} non-zero gate-bias layers")
    if not layers:
        raise RuntimeError("no non-zero spoke layers — nothing to ablate")

    rows: list[dict] = []
    for pool_label, prompts in (
        ("library", LIBRARY_PROMPTS),
        ("out_of_library", OUT_OF_LIBRARY_PROMPTS),
    ):
        print()
        print(f"── {pool_label} ({len(prompts)}) ──")
        for prompt in prompts:
            t0 = time.time()
            normal_raw = client.complete(prompt, system=SYSTEM_PROMPT, max_tokens=MAX_TOKENS)
            ablated_resp = client.complete_ablated(
                prompt,
                system=SYSTEM_PROMPT,
                max_tokens=MAX_TOKENS,
                ablate_layers=layers,
            )
            elapsed = time.time() - t0

            normal = strip_thinking(normal_raw).strip()
            ablated = strip_thinking(ablated_resp.content).strip()
            agreed = substring_override(normal, ablated)

            row = {
                "pool": pool_label,
                "prompt": prompt,
                "answer_normal": normal,
                "answer_ablated": ablated,
                "agreed": agreed,
                "ablated_layers_count": len(ablated_resp.ablated_layers),
                "pair_elapsed_s": round(elapsed, 2),
            }
            rows.append(row)

            flag = "✓ agree" if agreed else "✕ DISAGREE"
            print(f"  {flag}  [{elapsed:4.1f}s]  {prompt[:70]}")
            if not agreed:
                print(f"    normal : {normal[:100]}")
                print(f"    ablated: {ablated[:100]}")

    # Summary
    by_pool: dict[str, dict[str, int]] = {}
    for r in rows:
        p = r["pool"]
        by_pool.setdefault(p, {"n": 0, "disagreed": 0})
        by_pool[p]["n"] += 1
        if not r["agreed"]:
            by_pool[p]["disagreed"] += 1

    print()
    print("── summary ──")
    for pool, stats in by_pool.items():
        rate = stats["disagreed"] / stats["n"] if stats["n"] else 0.0
        print(f"  {pool:16s}: {stats['disagreed']}/{stats['n']} disagreed ({rate:.0%})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"pilot_{stamp}.json"
    payload = {
        "experiment": "EXP-039-pilot",
        "date": time.strftime("%Y-%m-%d"),
        "daemon_url": DEFAULT_DAEMON,
        "ablated_layers": layers,
        "n_ablated_layers": len(layers),
        "max_tokens": MAX_TOKENS,
        "system_prompt": SYSTEM_PROMPT,
        "rows": rows,
        "summary": by_pool,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  wrote {out_path}")
    return payload


if __name__ == "__main__":
    run_pilot()
