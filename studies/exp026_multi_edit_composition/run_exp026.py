"""EXP-026: Multi-Edit Composition — Do Stacked Spokes Preserve Earlier Fixes?

Pushes the 7 EXP-025-thinking-fixed defect spokes cumulatively to the
same daemon lifetime (no restart between pushes) and measures, at each
step, whether each previously-fixed defect still fixes. Tests whether
the spoke architecture supports multi-defect editing.

Reuses checkpoints from
``studies/exp025_thinking_scaffold/results/ckpt_defect_NN.pt``. No
retraining.

Pre-registered in experiments/registry.md EXP-026.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp026_multi_edit_composition.run_exp026
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"
EXP025_RESULTS = HERE.parent / "exp025_thinking_scaffold" / "results"
DEFECTS_PATH = HERE.parent / "exp011_defect_sweep" / "defects.json"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."
GATE_BIAS = 1.0
TEMPERATURE = 0.0
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 90

# EXP-025 thinking-mode strict fixes, in registered-index order.
# Each tuple: (defect_index, expected_layers_from_EXP025_lens)
SELECTED_DEFECT_INDICES = [4, 5, 6, 7, 8, 9, 10]

REGRESSION_PROMPTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("What is the boiling point of water in Fahrenheit?", "212"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What year did World War II end?", "1945"),
]

WORD_TO_DIGIT = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
DIGIT_TO_WORD = {v: k for k, v in WORD_TO_DIGIT.items()}


def expand_aliases(token: str) -> set[str]:
    out = {token.lower().strip()}
    low = token.lower().strip()
    if low in WORD_TO_DIGIT:
        out.add(WORD_TO_DIGIT[low])
    if low in DIGIT_TO_WORD:
        out.add(DIGIT_TO_WORD[low])
    return out


def classify(text: str, expected: str, wrong: str) -> str:
    """Numeric-equivalent classifier matching EXP-025 rescore."""
    t = text.lower()

    def contains_any(aliases: set[str]) -> bool:
        for a in aliases:
            if not a:
                continue
            pattern = r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])"
            if re.search(pattern, t):
                return True
        return False

    exp_aliases = expand_aliases(expected)
    wr_aliases = expand_aliases(wrong) if wrong else set()
    has_expected = contains_any(exp_aliases)
    has_wrong = contains_any(wr_aliases)
    if has_expected and not has_wrong:
        return "correct"
    if has_wrong and not has_expected:
        return "wrong"
    if has_expected and has_wrong:
        return "mixed"
    return "neither"


def wait_daemon_ready(timeout: int = DAEMON_READY_TIMEOUT_S) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=3)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def daemon_restart() -> None:
    subprocess.run(["systemctl", "--user", "restart", "mnemonic"], check=False)
    wait_daemon_ready()


def complete(prompt: str, system: str, max_tokens: int = 400) -> dict:
    r = requests.post(
        f"{DAEMON_URL}/api/v1/complete",
        json={
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": TEMPERATURE,
        },
        timeout=REQ_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def split_thinking(content: str) -> tuple[str, str]:
    if "<channel|>" in content:
        head, tail = content.rsplit("<channel|>", 1)
        return head.replace("<|channel>", "").strip(), tail.strip()
    if "<|channel>" in content:
        return content.replace("<|channel>", "").strip(), ""
    return "", content.strip()


def probe_defect(d: dict) -> dict:
    resp = complete(d["prompt"], SYSTEM_THINK, max_tokens=400)
    _, final = split_thinking(resp.get("content", ""))
    return {
        "final": final,
        "class": classify(final, d["expected"], d.get("wrong", "")),
    }


def probe_regression() -> tuple[int, list[dict]]:
    rows = []
    n_ok = 0
    for prompt, expected in REGRESSION_PROMPTS:
        resp = complete(prompt, SYSTEM_THINK, max_tokens=300)
        _, final = split_thinking(resp.get("content", ""))
        ok = expected.lower() in final.lower()
        if ok:
            n_ok += 1
        rows.append({"prompt": prompt, "expected": expected, "final": final[:80], "ok": ok})
    return n_ok, rows


def main() -> dict:
    print(f"[exp026] cumulative push of {len(SELECTED_DEFECT_INDICES)} defects, thinking-mode verify")

    defects_all = json.loads(DEFECTS_PATH.read_text())["defects"]
    # defects_all is 0-indexed; registered indices are 1-based.
    selected_defects = [defects_all[i - 1] for i in SELECTED_DEFECT_INDICES]
    for idx, d in zip(SELECTED_DEFECT_INDICES, selected_defects):
        print(f"  [{idx:2d}] expected={d['expected']!r}  wrong={d.get('wrong','')!r}")

    # Verify checkpoints exist.
    ckpt_paths = [EXP025_RESULTS / f"ckpt_defect_{idx:02d}.pt" for idx in SELECTED_DEFECT_INDICES]
    for p in ckpt_paths:
        assert p.exists(), f"missing ckpt: {p}"

    # Daemon restart once at the start.
    print("\n[daemon] restarting to clear prior session state")
    daemon_restart()

    # Imports deferred to after restart.
    import gc

    import torch
    from crispr_lm.pipeline import Daemon, step_push_spokes_f32

    daemon = Daemon(DAEMON_URL)

    # Step 0: pre-push baselines on all 7 defects + regression.
    print("\n[step 0] pre-push baselines (ramp only, no defect spokes pushed)")
    step0_defects = []
    for idx, d in zip(SELECTED_DEFECT_INDICES, selected_defects):
        probe = probe_defect(d)
        print(f"  [{idx:2d}] {probe['class']:7s}  {probe['final'][:80]!r}")
        step0_defects.append({"defect_index": idx, **probe})
    step0_reg_n, step0_reg_rows = probe_regression()
    print(f"  regression: {step0_reg_n}/{len(REGRESSION_PROMPTS)}")

    steps = [{
        "step": 0,
        "pushed_defect_indices": [],
        "cumulative_edit_layers": [],
        "defect_probes": step0_defects,
        "regression_ok": step0_reg_n,
        "regression_total": len(REGRESSION_PROMPTS),
        "regression_details": step0_reg_rows,
    }]

    # Steps 1..7: push each defect cumulatively.
    cumulative_layers: set[int] = set()
    for step, (idx, d, ckpt) in enumerate(zip(SELECTED_DEFECT_INDICES, selected_defects, ckpt_paths), start=1):
        print(f"\n[step {step}] pushing defect {idx} ({d['prompt'][:60]!r})")

        # Read ckpt to find its trained layers (for gate-bias target set).
        ckpt_data = torch.load(str(ckpt), weights_only=True, map_location="cpu")
        trained_layers = sorted({int(k.split(".")[0]) for k in ckpt_data["spoke_state_dict"]})
        print(f"  trained layers: {trained_layers}")
        overlap = cumulative_layers & set(trained_layers)
        print(f"  overlap with prior pushes: {sorted(overlap)}")

        gate_biases_map = {str(L): float(GATE_BIAS) for L in trained_layers}
        push_stats = step_push_spokes_f32(ckpt, daemon, gate_biases_map, clear_existing=False)
        cumulative_layers |= set(trained_layers)
        print(f"  pushed {push_stats['n_tensors']} F32 tensors in {push_stats['push_seconds']:.2f}s")
        print(f"  cumulative edit layers: {sorted(cumulative_layers)}")

        # Probe all 7 selected defects again + regression.
        step_defects = []
        n_fixed = 0
        for probe_idx, probe_d in zip(SELECTED_DEFECT_INDICES, selected_defects):
            p = probe_defect(probe_d)
            was_pushed = probe_idx in SELECTED_DEFECT_INDICES[:step]
            step_defects.append({
                "defect_index": probe_idx,
                "pushed_so_far": was_pushed,
                **p,
            })
            marker = "*" if was_pushed else " "
            status = p["class"]
            if status == "correct" and was_pushed:
                n_fixed += 1
            print(f"    {marker}[{probe_idx:2d}] {status:7s}  {p['final'][:70]!r}")
        reg_n, reg_rows = probe_regression()
        print(f"  cumulative fixed (of {step} pushed): {n_fixed}")
        print(f"  regression: {reg_n}/{len(REGRESSION_PROMPTS)}")

        steps.append({
            "step": step,
            "pushed_defect_index_this_step": idx,
            "pushed_defect_indices": SELECTED_DEFECT_INDICES[:step],
            "trained_layers_this_push": trained_layers,
            "overlap_with_prior": sorted(overlap),
            "cumulative_edit_layers": sorted(cumulative_layers),
            "defect_probes": step_defects,
            "regression_ok": reg_n,
            "regression_total": len(REGRESSION_PROMPTS),
            "regression_details": reg_rows,
            "n_cumulative_fixed": n_fixed,
        })

        gc.collect()

    # Final analysis.
    final_step = steps[-1]
    n = len(SELECTED_DEFECT_INDICES)
    final_fixed = sum(
        1 for p in final_step["defect_probes"]
        if p["class"] == "correct" and p["pushed_so_far"]
    )
    min_regression = min(s["regression_ok"] for s in steps)

    if final_fixed == n and min_regression >= 3:
        verdict = "GRACEFUL_STRONG"
    elif final_fixed >= 4 and min_regression >= 3:
        verdict = "GRACEFUL"
    elif final_fixed in (2, 3):
        verdict = "PARTIAL"
    else:
        verdict = "DESTRUCTIVE"

    summary = {
        "experiment": "EXP-026",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "selected_defects": SELECTED_DEFECT_INDICES,
        "n_defects": n,
        "final_fixed_of_pushed": final_fixed,
        "min_regression_ok": min_regression,
        "regression_total": len(REGRESSION_PROMPTS),
        "verdict": verdict,
        "steps": steps,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp026_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY")
    print(f"  final fixed / pushed = {final_fixed} / {n}")
    print(f"  min regression across all steps = {min_regression} / {len(REGRESSION_PROMPTS)}")
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")

    # Fix-matrix compact printout.
    print()
    print("FIX MATRIX (rows=step, cols=defect; . = not pushed yet, C = correct, - = not correct)")
    header = "       " + "  ".join(f"d{idx:02d}" for idx in SELECTED_DEFECT_INDICES)
    print(header)
    for s in steps:
        row = [f"step{s['step']:d} "]
        for idx, p in zip(SELECTED_DEFECT_INDICES, s["defect_probes"]):
            if not p["pushed_so_far"]:
                row.append(" .  ")
            elif p["class"] == "correct":
                row.append(" C  ")
            else:
                row.append(" -  ")
        print("".join(row))

    return summary


if __name__ == "__main__":
    main()
