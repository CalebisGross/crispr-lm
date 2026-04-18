"""EXP-021: Thinking-Mode Audit of the EXP-011 Defect Set.

Runs each of the 10 EXP-011 defects through the deployed daemon twice
at temperature=0: once with ``system="<|think|>\nAnswer concisely."``
(SYSTEM_THINK, matches EXP-011/EXP-020) and once with
``system="Answer concisely."`` (thinking disabled). Classifies each
defect as A (both correct), B (thinking correct, direct wrong),
C (thinking wrong, direct correct), D (both wrong).

Pre-registered in experiments/registry.md EXP-021. See that entry for
hypothesis and success criterion.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    systemctl --user status mnemonic    # must be running
    python -m studies.exp021_thinking_audit.run_exp021
"""

from __future__ import annotations

import json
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


def complete(prompt: str, system: str, max_tokens: int) -> dict:
    """Call the daemon at temp=0 and return the full response dict."""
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
    """Mirror splice/app.py _split_thinking."""
    if "<channel|>" in content:
        head, tail = content.rsplit("<channel|>", 1)
        return head.replace("<|channel>", "").strip(), tail.strip()
    if "<|channel>" in content:
        return content.replace("<|channel>", "").strip(), ""
    return "", content.strip()


def classify_answer(text: str, expected: str, wrong: str) -> dict:
    """Case-insensitive substring match. Mirrors splice/app.py _classify
    so the audit uses exactly the same classifier SPLICE does."""
    t = text.lower()
    has_expected = bool(expected) and expected.lower() in t
    has_wrong = bool(wrong) and wrong.lower() in t
    if has_expected and not has_wrong:
        return {"status": "correct", "has_expected": True, "has_wrong": False}
    if has_wrong and not has_expected:
        return {"status": "wrong", "has_expected": False, "has_wrong": True}
    if has_expected and has_wrong:
        return {"status": "mixed", "has_expected": True, "has_wrong": True}
    return {"status": "neither", "has_expected": False, "has_wrong": False}


def probe(defect: dict, system: str, max_tokens: int) -> dict:
    """Run one defect under one system prompt. Return classification + raw."""
    prompt = defect["prompt"]
    expected = defect["expected"]
    wrong = defect.get("wrong", "")
    t0 = time.time()
    resp = complete(prompt, system=system, max_tokens=max_tokens)
    elapsed_ms = int((time.time() - t0) * 1000)
    content = resp.get("content", "")
    thinking, final = split_thinking(content)
    cls = classify_answer(final, expected, wrong)
    return {
        "system": system,
        "final": final,
        "thinking_chars": len(thinking),
        "classification": cls,
        "elapsed_ms": elapsed_ms,
        "tokens_used": resp.get("tokens_used"),
        "raw_prefix": content[:120],
    }


def classify_defect(thinking_status: str, direct_status: str) -> str:
    """A/B/C/D classification per EXP-021 scheme.

    Treat ``mixed`` and ``neither`` as "wrong" (model did not cleanly
    produce the expected answer). Only ``correct`` counts as correct.
    """
    t_ok = thinking_status == "correct"
    d_ok = direct_status == "correct"
    if t_ok and d_ok:
        return "A"
    if t_ok and not d_ok:
        return "B"
    if not t_ok and d_ok:
        return "C"
    return "D"


def main() -> dict:
    assert DEFECTS_PATH.exists(), f"defects not found at {DEFECTS_PATH}"
    defects = json.loads(DEFECTS_PATH.read_text())["defects"]
    assert len(defects) == 10, f"expected 10 defects, got {len(defects)}"

    # Daemon health gate.
    h = requests.get(f"{DAEMON_URL}/api/v1/health", timeout=5).json()
    assert h.get("status") == "ok", f"daemon not ok: {h}"
    model = h.get("llm_model", "")
    print(f"[exp021] daemon model: {model}")
    print(f"[exp021] temperature: {TEMPERATURE}  defects: {len(defects)}")
    print()

    results = []
    tally = {"A": 0, "B": 0, "C": 0, "D": 0}
    t_all = time.time()
    for i, d in enumerate(defects, 1):
        prompt = d["prompt"]
        expected = d["expected"]
        wrong = d.get("wrong", "")
        print(f"[{i:2d}/10] {prompt[:60]}")
        print(f"       expected={expected!r}  wrong={wrong!r}")

        think = probe(d, SYSTEM_THINK, MAX_TOKENS_THINK)
        direct = probe(d, SYSTEM_DIRECT, MAX_TOKENS_DIRECT)
        cls = classify_defect(
            think["classification"]["status"], direct["classification"]["status"]
        )
        tally[cls] += 1
        print(
            f"       think={think['classification']['status']:7s} "
            f"final={think['final'][:70]!r}"
        )
        print(
            f"       direct={direct['classification']['status']:7s} "
            f"final={direct['final'][:70]!r}"
        )
        print(f"       CLASS: {cls}")
        print()

        results.append(
            {
                "index": i,
                "prompt": prompt,
                "expected": expected,
                "wrong": wrong,
                "thinking_run": think,
                "direct_run": direct,
                "class": cls,
            }
        )

    total_s = time.time() - t_all
    summary = {
        "experiment": "EXP-021",
        "daemon_model": model,
        "temperature": TEMPERATURE,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": total_s,
        "tally": tally,
        "n": len(defects),
        "results": results,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp021_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))
    print("=" * 70)
    print(f"TALLY: {tally}")
    print(f"total time: {total_s:.1f}s")
    print(f"saved: {out_path}")

    # Prediction gate from EXP-021:
    # "At least 3 of 10 defects will be class C (reasoning-trace artifact)."
    c_count = tally["C"]
    verdict = "CONFIRMED" if c_count >= 3 else "REFUTED"
    print(f"C count = {c_count}  ->  hypothesis {verdict}")

    return summary


if __name__ == "__main__":
    main()
