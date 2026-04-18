"""EXP-022: Cold-Start Variance of the EXP-011 Defect Set at Temperature=0.

For each of the 10 EXP-011 defects, run the deployed daemon N=5 times
across cold restarts, under both SYSTEM_THINK and SYSTEM_DIRECT, at
temperature=0. Record the exact final-answer string + classification
per (defect, mode, iteration). Analyze cold-start variance to put a
noise floor on every prior single-lifetime fix-rate number.

Pre-registered in experiments/registry.md EXP-022. See that entry for
the hypothesis, primary metric, and verdict rules.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp022_cold_start_variance.run_exp022
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
DEFECTS_PATH = HERE.parent / "exp011_defect_sweep" / "defects.json"
RESULTS_DIR = HERE / "results"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."
SYSTEM_DIRECT = "Answer concisely."
MAX_TOKENS_THINK = 400
MAX_TOKENS_DIRECT = 200
TEMPERATURE = 0.0
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 90

N_ITERATIONS = 5


def daemon_restart_and_wait() -> dict:
    """Restart the daemon via systemd and wait for /api/v1/health = ok.

    Returns a dict with restart timing and the daemon's PID + uptime at
    the moment it came back up, for audit/debugging.
    """
    t0 = time.time()
    subprocess.run(["systemctl", "--user", "restart", "mnemonic"], check=False)
    deadline = t0 + DAEMON_READY_TIMEOUT_S
    ready = False
    health = None
    while time.time() < deadline:
        try:
            r = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=3)
            if r.status_code == 200 and r.json().get("status") == "ok":
                health = r.json()
                ready = True
                break
        except Exception:
            pass
        time.sleep(1)
    elapsed = time.time() - t0
    pid_line = subprocess.run(
        ["systemctl", "--user", "show", "mnemonic", "--property=MainPID"],
        capture_output=True, text=True,
    ).stdout.strip()
    pid = pid_line.split("=", 1)[-1] if "=" in pid_line else ""
    return {
        "ready": ready,
        "restart_seconds": elapsed,
        "main_pid": pid,
        "uptime_seconds_after_wait": health.get("uptime_seconds") if health else None,
        "llm_model": health.get("llm_model") if health else None,
    }


def complete(prompt: str, system: str, max_tokens: int) -> dict:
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


def classify_answer(text: str, expected: str, wrong: str) -> str:
    t = text.lower()
    has_expected = bool(expected) and expected.lower() in t
    has_wrong = bool(wrong) and wrong.lower() in t
    if has_expected and not has_wrong:
        return "correct"
    if has_wrong and not has_expected:
        return "wrong"
    if has_expected and has_wrong:
        return "mixed"
    return "neither"


def probe(defect: dict, system: str, max_tokens: int) -> dict:
    prompt = defect["prompt"]
    expected = defect["expected"]
    wrong = defect.get("wrong", "")
    resp = complete(prompt, system=system, max_tokens=max_tokens)
    content = resp.get("content", "")
    _thinking, final = split_thinking(content)
    status = classify_answer(final, expected, wrong)
    return {
        "final": final,
        "status": status,
        "tokens_used": resp.get("tokens_used"),
    }


def main() -> dict:
    assert DEFECTS_PATH.exists(), DEFECTS_PATH
    defects = json.loads(DEFECTS_PATH.read_text())["defects"]
    assert len(defects) == 10, f"expected 10 defects, got {len(defects)}"

    print(f"[exp022] N iterations = {N_ITERATIONS}  defects = {len(defects)}")
    print(f"[exp022] temperature = {TEMPERATURE}")
    print()

    iterations = []
    t_all = time.time()
    for it in range(1, N_ITERATIONS + 1):
        print(f"[iter {it}/{N_ITERATIONS}] restarting daemon...")
        restart_info = daemon_restart_and_wait()
        assert restart_info["ready"], f"daemon not ready after restart: {restart_info}"
        print(
            f"[iter {it}/{N_ITERATIONS}] ready in {restart_info['restart_seconds']:.1f}s "
            f"pid={restart_info['main_pid']} model={restart_info['llm_model']}"
        )

        per_defect = []
        for i, d in enumerate(defects, 1):
            think = probe(d, SYSTEM_THINK, MAX_TOKENS_THINK)
            direct = probe(d, SYSTEM_DIRECT, MAX_TOKENS_DIRECT)
            row = {
                "defect_index": i,
                "prompt": d["prompt"],
                "expected": d["expected"],
                "wrong": d.get("wrong", ""),
                "thinking": think,
                "direct": direct,
            }
            per_defect.append(row)
            print(
                f"  [{i:2d}] think={think['status']:7s} direct={direct['status']:7s} "
                f"t_final={think['final'][:40]!r:42s} d_final={direct['final'][:40]!r}"
            )

        iterations.append({
            "iteration": it,
            "restart_info": restart_info,
            "probes": per_defect,
        })
        print()

    # Analysis: for each defect + mode, count distinct classification statuses.
    per_defect_analysis = []
    n_flipping_think = 0
    n_flipping_direct = 0
    n_flipping_either = 0
    for i, d in enumerate(defects):
        think_statuses = [it["probes"][i]["thinking"]["status"] for it in iterations]
        direct_statuses = [it["probes"][i]["direct"]["status"] for it in iterations]
        think_finals = [it["probes"][i]["thinking"]["final"] for it in iterations]
        direct_finals = [it["probes"][i]["direct"]["final"] for it in iterations]

        think_has_correct = "correct" in think_statuses
        think_has_wrong = any(s != "correct" for s in think_statuses)
        direct_has_correct = "correct" in direct_statuses
        direct_has_wrong = any(s != "correct" for s in direct_statuses)

        think_flips = think_has_correct and think_has_wrong
        direct_flips = direct_has_correct and direct_has_wrong
        either_flips = think_flips or direct_flips

        if think_flips:
            n_flipping_think += 1
        if direct_flips:
            n_flipping_direct += 1
        if either_flips:
            n_flipping_either += 1

        per_defect_analysis.append({
            "defect_index": i + 1,
            "prompt": d["prompt"],
            "expected": d["expected"],
            "wrong": d.get("wrong", ""),
            "think_statuses": think_statuses,
            "direct_statuses": direct_statuses,
            "think_distinct_status": sorted(set(think_statuses)),
            "direct_distinct_status": sorted(set(direct_statuses)),
            "think_distinct_answer_count": len(set(think_finals)),
            "direct_distinct_answer_count": len(set(direct_finals)),
            "think_finals": think_finals,
            "direct_finals": direct_finals,
            "think_flips_correct_vs_not": think_flips,
            "direct_flips_correct_vs_not": direct_flips,
            "either_flips_correct_vs_not": either_flips,
        })

    total_s = time.time() - t_all
    summary = {
        "experiment": "EXP-022",
        "temperature": TEMPERATURE,
        "n_iterations": N_ITERATIONS,
        "n_defects": len(defects),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": total_s,
        "iterations": iterations,
        "per_defect_analysis": per_defect_analysis,
        "primary_metric": {
            "n_flipping_defects_think": n_flipping_think,
            "n_flipping_defects_direct": n_flipping_direct,
            "n_flipping_defects_either": n_flipping_either,
        },
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp022_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("=" * 70)
    print("PER-DEFECT ANALYSIS")
    for row in per_defect_analysis:
        flip_marker = "FLIP" if row["either_flips_correct_vs_not"] else "----"
        print(
            f"  {flip_marker}  [{row['defect_index']:2d}] "
            f"think={'|'.join(row['think_statuses'])}  "
            f"direct={'|'.join(row['direct_statuses'])}  "
            f"t_distinct={row['think_distinct_answer_count']} "
            f"d_distinct={row['direct_distinct_answer_count']}"
        )

    print()
    print(f"n_flipping_think  = {n_flipping_think}")
    print(f"n_flipping_direct = {n_flipping_direct}")
    print(f"n_flipping_either = {n_flipping_either}")
    print(f"elapsed: {total_s:.1f}s")
    print(f"saved: {out_path}")

    # Verdict per pre-registration:
    #   CONFIRMED if n_flipping_defects_either >= 2
    #   REFUTED if == 0
    #   INCONCLUSIVE if == 1
    if n_flipping_either >= 2:
        verdict = "CONFIRMED"
    elif n_flipping_either == 0:
        verdict = "REFUTED"
    else:
        verdict = "INCONCLUSIVE"
    print(f"VERDICT: {verdict}")

    return summary


if __name__ == "__main__":
    main()
