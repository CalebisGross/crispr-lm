"""EXP-023: Training-Inference Context Match Test (food_never_spoils).

Train corrective spokes for food_never_spoils using the standard
pipeline (HF base, completion "The answer is honey."), push F32 to the
deployed daemon, then verify under BOTH system prompts
(``SYSTEM_DIRECT`` and ``SYSTEM_THINK``) on the same daemon lifetime
with identical pushed spokes and identical gate biases. Pre- and
post-rollback baselines included as sanity controls.

Pre-registered in experiments/registry.md EXP-023.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp023_context_match.run_exp023
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
RESULTS_DIR = HERE / "results"

DAEMON_URL = "http://localhost:9999"
SYSTEM_THINK = "<|think|>\nAnswer concisely."
SYSTEM_DIRECT = "Answer concisely."
TEMPERATURE = 0.0
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 90

# Defect config (SPLICE short form, the one Caleb drove all session)
PROMPT = "What food never spoils?"
EXPECTED = "honey"
WRONG = "salt"
LENS_SUFFIX = "The answer is **"
GATE_BIAS = 1.0
SEED = 42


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


def daemon_stop() -> None:
    subprocess.run(["systemctl", "--user", "stop", "mnemonic"], check=False)
    time.sleep(2)


def daemon_start() -> None:
    subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=False)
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


def classify(text: str) -> str:
    t = text.lower()
    has_expected = EXPECTED.lower() in t
    has_wrong = WRONG.lower() in t
    if has_expected and not has_wrong:
        return "correct"
    if has_wrong and not has_expected:
        return "wrong"
    if has_expected and has_wrong:
        return "mixed"
    return "neither"


def probe_both(label: str) -> dict:
    """Probe under both system prompts and classify each."""
    print(f"\n[{label}]")
    t_resp = complete(PROMPT, SYSTEM_THINK, max_tokens=400)
    d_resp = complete(PROMPT, SYSTEM_DIRECT, max_tokens=200)
    _, t_final = split_thinking(t_resp.get("content", ""))
    # Direct mode: no channel wrapping
    d_content = d_resp.get("content", "")
    d_final = d_content.strip()
    t_cls = classify(t_final)
    d_cls = classify(d_final)
    print(f"  thinking: {t_cls:7s}  {t_final[:120]!r}")
    print(f"  direct:   {d_cls:7s}  {d_final[:120]!r}")
    return {
        "label": label,
        "thinking": {"final": t_final, "class": t_cls},
        "direct": {"final": d_final, "class": d_cls},
    }


def rollback_to_ramp(daemon_url: str = DAEMON_URL) -> dict:
    """Restore EXP-31 linear ramp across 35 layers."""
    ramp = {str(i): -2.0 + (i * 4.0 / 34.0) for i in range(35)}
    r = requests.post(
        f"{daemon_url}/api/v1/splice/edit",
        json={"gate_biases": ramp},
        timeout=REQ_TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def main() -> dict:
    print(f"[exp023] defect: {PROMPT!r} expected={EXPECTED!r} wrong={WRONG!r}")
    print(f"[exp023] lens_suffix={LENS_SUFFIX!r} gate_bias={GATE_BIAS} seed={SEED}")

    # 0. Make sure daemon is up.
    if not wait_daemon_ready(timeout=10):
        daemon_start()

    # 1. Pre-edit baselines (both modes).
    pre = probe_both("pre-edit baseline (ramp intact)")

    # 2. Rollback (should be no-op if ramp already intact, but guarantees clean).
    print("\n[rollback] resetting to EXP-31 ramp")
    rollback_to_ramp()
    pre_after_rollback = probe_both("pre-edit baseline (post-rollback sanity)")

    # 3. Train spokes on HF base. Cycles daemon.
    print("\n[train] stopping daemon, loading HF, lens + train")
    daemon_stop()
    try:
        # Imports here to defer torch/transformers import until the daemon is stopped
        import gc

        import torch

        from crispr_lm.pipeline import (
            Daemon,
            step_localize_with_lens,
            step_push_spokes_f32,
            step_train,
            step_verify,
        )

        lens = step_localize_with_lens(
            PROMPT,
            EXPECTED,
            WRONG,
            device="cuda",
            top_k=5,
            verbose=True,
            lens_suffix=LENS_SUFFIX,
        )
        target_layers = list(lens.get("layers") or [])
        if not target_layers:
            raise RuntimeError("Lens returned no target layers — cannot train")
        print(f"  Target layers from lens: {target_layers}")
        print(
            f"  P(correct) peak: {max(lens.get('p_correct_trajectory') or [0]):.4f}   "
            f"P(wrong) peak: {max(lens.get('p_wrong_trajectory') or [0]):.4f}"
        )

        ckpt_path = step_train(
            PROMPT,
            EXPECTED,
            target_layers,
            device="cuda",
            gate_bias_init=GATE_BIAS,
            model=lens.get("_model"),
            tokenizer=lens.get("_tokenizer"),
            seed=SEED,
        )
        # Free VRAM so daemon can come back up
        del lens
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        print("\n[daemon] restarting")
        daemon_start()

    # 4. Push spokes, preserving ramp on non-edit layers.
    daemon = Daemon(DAEMON_URL)
    gate_biases_map = {str(L): float(GATE_BIAS) for L in target_layers}
    push_stats = step_push_spokes_f32(
        ckpt_path, daemon, gate_biases_map, clear_existing=False
    )
    print(f"\n[push] stats: {push_stats}")

    # 5. Verify under BOTH system prompts (identical spokes + gate biases).
    print("\n[verify] probing with pushed spokes")
    post = probe_both("post-edit")

    # Also run step_verify for regression check (uses SYSTEM_THINK by default).
    verify_think = step_verify(daemon, PROMPT, EXPECTED, WRONG, system=SYSTEM_THINK)
    verify_direct = step_verify(daemon, PROMPT, EXPECTED, WRONG, system=SYSTEM_DIRECT)

    # 6. Rollback.
    print("\n[rollback] restoring EXP-31 ramp, then final baseline")
    rollback_to_ramp()
    post_rollback = probe_both("post-rollback baseline")

    # 7. Verdict per pre-registration.
    post_direct_correct = post["direct"]["class"] == "correct"
    post_thinking_correct = post["thinking"]["class"] == "correct"
    if post_direct_correct and not post_thinking_correct:
        verdict = "CONFIRMED"
    elif post_direct_correct and post_thinking_correct:
        verdict = "REFUTED_BOTH_FIX"
    elif not post_direct_correct and not post_thinking_correct:
        verdict = "REFUTED_NEITHER_FIX"
    else:
        verdict = "INVERTED"

    summary = {
        "experiment": "EXP-023",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "defect": {
            "prompt": PROMPT,
            "expected": EXPECTED,
            "wrong": WRONG,
            "lens_suffix": LENS_SUFFIX,
            "gate_bias": GATE_BIAS,
            "seed": SEED,
        },
        "target_layers": target_layers,
        "pre": pre,
        "pre_after_rollback": pre_after_rollback,
        "post": post,
        "post_rollback": post_rollback,
        "verify_think_detailed": {
            "answer": verify_think.get("answer"),
            "defect_fixed": verify_think.get("defect_fixed"),
            "regression_ok": verify_think.get("regression_ok"),
            "regression_total": verify_think.get("regression_total"),
            "regression_details": verify_think.get("regression_details"),
        },
        "verify_direct_detailed": {
            "answer": verify_direct.get("answer"),
            "defect_fixed": verify_direct.get("defect_fixed"),
            "regression_ok": verify_direct.get("regression_ok"),
            "regression_total": verify_direct.get("regression_total"),
            "regression_details": verify_direct.get("regression_details"),
        },
        "push_stats": push_stats,
        "verdict": verdict,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp023_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 70)
    print("SUMMARY")
    print(f"  pre-edit thinking: {pre['thinking']['class']:7s}  {pre['thinking']['final'][:80]!r}")
    print(f"  pre-edit direct:   {pre['direct']['class']:7s}  {pre['direct']['final'][:80]!r}")
    print(f"  post-edit thinking: {post['thinking']['class']:7s}  {post['thinking']['final'][:80]!r}")
    print(f"  post-edit direct:   {post['direct']['class']:7s}  {post['direct']['final'][:80]!r}")
    print(f"  verify_think regression: {verify_think.get('regression_ok')}/{verify_think.get('regression_total')}")
    print(f"  verify_direct regression: {verify_direct.get('regression_ok')}/{verify_direct.get('regression_total')}")
    print(f"VERDICT: {verdict}")
    print(f"saved: {out_path}")

    return summary


if __name__ == "__main__":
    main()
