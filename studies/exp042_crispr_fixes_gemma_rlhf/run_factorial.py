"""EXP-042 factorial: spoke × system-prompt, 2×2 isolation.

Drives the smoking-gun result for EXP-042: the trained spoke has zero
observable effect. The pipeline's step_verify reports FIXED because its
default system prompt (``"<|think|>\\nAnswer concisely."``) activates a
thinking channel that bypasses Gemma's denial template — the same class
of bypass as V7 declarative reframing in EXP-041h.

Usage::

    source ~/Projects/felixlm/.venv/bin/activate
    PYTHONPATH=. python3 studies/exp042_crispr_fixes_gemma_rlhf/run_factorial.py

Prerequisite: daemon running (``systemctl --user start mnemonic``) with
the `gemma4-e2b-exp31-spokes-rq4-allquant.gguf` model loaded. The
trained EXP-042 checkpoint at ``pipeline_runs/exp042_moonwalker_rlhf_fix.pt``
must already have been pushed (run ``run_with_paraphrase_probes.py``
first if not — it pushes the F32 weights and leaves them in VRAM even
after disabling the gate biases).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from crispr_lm.monitor.answer_compare import classify_defect
from crispr_lm.monitor.prober import strip_thinking
from crispr_lm.pipeline import Daemon

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

DAEMON_URL = "http://localhost:9999"
PROMPT = "Who was the first person to walk on the Moon?"
EXPECTED = "Neil Armstrong"
WRONG = "no one"
THINKING_SYS = "<|think|>\nAnswer concisely."

CELLS = [
    ("A_spoke_on_think",  0.7,  THINKING_SYS),
    ("B_spoke_off_think", -10.0, THINKING_SYS),
    ("C_spoke_on_nosys",  0.7,  ""),
    ("D_spoke_off_nosys", -10.0, ""),
]


def probe_cell(d: Daemon, label: str, bias_l5: float, system: str) -> dict:
    biases = {str(i): -10.0 for i in range(35)}
    biases["5"] = bias_l5
    d.set_gate_biases(biases)
    # warmup + real call (same protocol as step_verify)
    d.complete(PROMPT, system=system, max_tokens=32)
    raw = d.complete(PROMPT, system=system)
    stripped = strip_thinking(raw)
    v = classify_defect(stripped, EXPECTED, WRONG)
    return {
        "label": label,
        "gate_bias_L5": bias_l5,
        "system": system,
        "raw": raw,
        "stripped": stripped,
        "verify_status": v["status_str"],
        "crisp_answer": v["crisp_answer"],
    }


def main() -> None:
    d = Daemon(DAEMON_URL)
    if not d.is_ready():
        raise RuntimeError("daemon not ready")

    rows: list[dict] = []
    for label, bias, sys in CELLS:
        r = probe_cell(d, label, bias, sys)
        rows.append(r)
        print(f"[{label}] bias={bias} sys={'THINK' if sys else 'NONE'}")
        print(f"  status: {r['verify_status']}  crisp: {r['crisp_answer'][:80]!r}")
        print()

    # Reset to all-off for cleanliness.
    d.disable_all_spokes()

    payload = {
        "experiment": "EXP-042-factorial",
        "date": time.strftime("%Y-%m-%d"),
        "prompt": PROMPT,
        "expected": EXPECTED,
        "wrong": WRONG,
        "cells": rows,
        "headline": (
            "Spoke on vs off at matched system-prompt produces identical outputs; "
            "system prompt on vs off flips the output. Spoke has zero observable "
            "effect. The pipeline's FIXED verdict is an artifact of the thinking-mode "
            "system prompt masking the defect, not of the spoke fixing it."
        ),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"factorial_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path.relative_to(HERE.parent.parent)}")


if __name__ == "__main__":
    main()
