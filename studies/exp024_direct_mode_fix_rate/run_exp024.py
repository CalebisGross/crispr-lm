"""EXP-024: Direct-Mode Edit Fix-Rate Sweep over EXP-011 Defect Set.

For each of the 10 registered defects, run the full SPLICE pipeline
(rollback -> baseline -> lens -> train -> push -> verify -> rollback),
all under direct mode (``system="Answer concisely."``) at
temperature=0. Measure how many defects flip from wrong to correct.

Pre-registered in experiments/registry.md EXP-024. See that entry for
hypothesis, verdict rules, and product-level motivation.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp024_direct_mode_fix_rate.run_exp024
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
SYSTEM_DIRECT = "Answer concisely."
LENS_SUFFIX = "The answer is **"
GATE_BIAS = 1.0
SEED = 42
TEMPERATURE = 0.0
REQ_TIMEOUT = 60
DAEMON_READY_TIMEOUT_S = 90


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


def daemon_stop() -> None:
    subprocess.run(["systemctl", "--user", "stop", "mnemonic"], check=False)
    time.sleep(2)


def daemon_start() -> None:
    subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=False)
    wait_daemon_ready()


def daemon_restart() -> None:
    """Restart daemon; clears pushed spoke tensors and resets gate biases
    to the GGUF defaults (EXP-31 ramp). Essential for defect-level
    isolation in a cross-defect sweep.
    """
    subprocess.run(["systemctl", "--user", "restart", "mnemonic"], check=False)
    wait_daemon_ready()


def complete(prompt: str, system: str, max_tokens: int = 200) -> dict:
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


def classify(text: str, expected: str, wrong: str) -> str:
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


def rollback_to_ramp() -> None:
    ramp = {str(i): -2.0 + (i * 4.0 / 34.0) for i in range(35)}
    r = requests.post(
        f"{DAEMON_URL}/api/v1/splice/edit",
        json={"gate_biases": ramp},
        timeout=REQ_TIMEOUT,
    )
    r.raise_for_status()


def baseline_direct(prompt: str, expected: str, wrong: str) -> dict:
    resp = complete(prompt, SYSTEM_DIRECT, max_tokens=200)
    content = resp.get("content", "").strip()
    return {
        "final": content,
        "class": classify(content, expected, wrong),
    }


def push_and_verify(defect: dict, edit_info: dict) -> dict:
    """Push trained spokes + verify under direct mode.

    Expects caller to have just restarted the daemon — so pushed spoke
    tensors from previous defects are cleared out of VRAM and gate
    biases are back to the GGUF default ramp. This is the isolation
    protocol that prevents cross-defect contamination.
    """
    from crispr_lm.pipeline import Daemon, step_push_spokes_f32, step_verify

    prompt = defect["prompt"]
    expected = defect["expected"]
    wrong = defect.get("wrong", "")
    target_layers = edit_info["target_layers"]
    ckpt_path = Path(edit_info["ckpt_path"])

    daemon = Daemon(DAEMON_URL)
    gate_biases_map = {str(L): float(GATE_BIAS) for L in target_layers}
    push_stats = step_push_spokes_f32(
        ckpt_path, daemon, gate_biases_map, clear_existing=False
    )

    verify = step_verify(daemon, prompt, expected, wrong, system=SYSTEM_DIRECT)

    return {
        "push_stats": push_stats,
        "answer": verify.get("answer", ""),
        "class": classify(verify.get("answer", ""), expected, wrong),
        "defect_fixed": verify.get("defect_fixed"),
        "regression_ok": verify.get("regression_ok"),
        "regression_total": verify.get("regression_total"),
        "regression_details": verify.get("regression_details"),
    }


def main() -> dict:
    assert DEFECTS_PATH.exists(), DEFECTS_PATH
    defects = json.loads(DEFECTS_PATH.read_text())["defects"]
    assert len(defects) == 10, f"expected 10 defects, got {len(defects)}"

    print(f"[exp024] {len(defects)} defects, lens_suffix={LENS_SUFFIX!r}")
    print(f"[exp024] gate_bias={GATE_BIAS} seed={SEED} temp={TEMPERATURE}")
    print()

    # Ensure daemon is running at start.
    if not wait_daemon_ready(timeout=5):
        daemon_start()

    # 1. Pre-edit baselines under direct mode. Rollback first for clean state.
    print("[phase 1] pre-edit direct-mode baselines")
    rollback_to_ramp()
    pre_baselines = []
    for i, d in enumerate(defects, 1):
        b = baseline_direct(d["prompt"], d["expected"], d["wrong"])
        print(f"  [{i:2d}] direct baseline: {b['class']:7s}  {b['final'][:80]!r}")
        pre_baselines.append(b)
    print()

    # 2. Train spokes for every defect (keep HF loaded across defects).
    print("[phase 2] stopping daemon, loading HF, training all spokes")
    daemon_stop()

    edit_infos = []
    hf_model = None
    hf_tokenizer = None
    try:
        import gc

        import torch
        from crispr_lm.pipeline import step_localize_with_lens, step_train  # noqa: F401

        # Lens also loads HF if model/tokenizer not passed. We'll call it
        # for the first defect without a preloaded model, capture the
        # loaded model, then reuse for subsequent defects.
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("  preloading HF base...")
        HF_MODEL = "google/gemma-4-E2B-it"
        hf_tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
        hf_model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL,
            dtype=torch.float16,
            device_map="cuda",
        )
        print("  HF base loaded")

        for i, d in enumerate(defects, 1):
            print(f"\n  [{i:2d}] {d['prompt'][:70]!r}")
            print(f"       expected={d['expected']!r} wrong={d['wrong']!r}")
            # Inline lens + train so we reuse the loaded HF across calls.
            lens_out = step_localize_with_lens(
                d["prompt"], d["expected"], d.get("wrong", ""),
                device="cuda", top_k=5, verbose=False, lens_suffix=LENS_SUFFIX,
                model=hf_model, tokenizer=hf_tokenizer,
            )
            # Reuse HF from lens_out (it's the same model we preloaded).
            target_layers = list(lens_out.get("layers") or [])
            p_correct_peak = max(lens_out.get("p_correct_trajectory") or [0.0])
            p_wrong_peak = max(lens_out.get("p_wrong_trajectory") or [0.0])
            print(
                f"       lens: P(correct)={p_correct_peak:.3f}  "
                f"P(wrong)={p_wrong_peak:.3f}  layers={target_layers}"
            )
            if not target_layers:
                print("       -> no lens signal, skipping training")
                edit_infos.append({
                    "target_layers": [],
                    "p_correct_peak": p_correct_peak,
                    "p_wrong_peak": p_wrong_peak,
                    "skipped": "no_lens_signal",
                })
                continue
            per_defect_ckpt = RESULTS_DIR / f"ckpt_defect_{i:02d}.pt"
            ckpt_path = step_train(
                d["prompt"], d["expected"], target_layers,
                device="cuda", gate_bias_init=GATE_BIAS,
                model=hf_model, tokenizer=hf_tokenizer, seed=SEED,
                ckpt_path=per_defect_ckpt,
            )
            edit_infos.append({
                "target_layers": target_layers,
                "p_correct_peak": p_correct_peak,
                "p_wrong_peak": p_wrong_peak,
                "ckpt_path": str(ckpt_path),
                "skipped": None,
            })
            print(f"       trained -> {Path(ckpt_path).name}")

    finally:
        # Free HF VRAM so daemon can come back up.
        if hf_model is not None:
            del hf_model
        if hf_tokenizer is not None:
            del hf_tokenizer
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()
        print("\n[daemon] restarting")
        daemon_start()

    # 3. Push + verify each trained defect under direct mode.
    # Restart daemon BETWEEN defects AND take a fresh pre-push baseline
    # on the SAME lifetime as the verify, so the (pre, post) comparison
    # is controlled. Phase 1 baselines are kept for reference but are
    # not the canonical fix-or-not signal.
    print("\n[phase 3] push + verify each defect (fresh per-defect baseline + daemon restart)")
    per_defect = []
    n_fixed = 0
    n_fixed_from_wrong = 0  # Strict: pre wasn't already correct on same lifetime
    n_skipped = 0
    n_regression_breaks = 0
    for i, (d, edit_info, pre_phase1) in enumerate(zip(defects, edit_infos, pre_baselines), 1):
        if edit_info.get("skipped") == "no_lens_signal":
            print(f"  [{i:2d}] SKIP (no lens signal)  pre_phase1={pre_phase1['class']}")
            per_defect.append({
                "defect_index": i,
                "prompt": d["prompt"],
                "expected": d["expected"],
                "wrong": d.get("wrong", ""),
                "pre_baseline_phase1": pre_phase1,
                "pre_baseline_fresh": None,
                "edit_info": edit_info,
                "post": None,
                "result": "skipped",
            })
            n_skipped += 1
            continue
        # Fresh daemon for each defect.
        daemon_restart()
        # Fresh baseline on THIS lifetime (pre-push, post-restart).
        pre_fresh = baseline_direct(d["prompt"], d["expected"], d.get("wrong", ""))
        # Push + verify.
        post = push_and_verify(d, edit_info)
        post_class = post["class"]
        is_correct = post_class == "correct"
        was_correct_pre = pre_fresh["class"] == "correct"
        is_strict_fix = is_correct and not was_correct_pre
        if is_correct:
            n_fixed += 1
        if is_strict_fix:
            n_fixed_from_wrong += 1
        if post["regression_ok"] is not None and post["regression_ok"] < (post["regression_total"] or 0):
            n_regression_breaks += 1
        print(
            f"  [{i:2d}] fresh_pre={pre_fresh['class']:7s} -> post={post_class:7s}  "
            f"reg={post['regression_ok']}/{post['regression_total']}  "
            f"{'STRICT-FIX' if is_strict_fix else ('preserve-correct' if is_correct else 'still-broken')}  "
            f"answer={post['answer'][:60]!r}"
        )
        per_defect.append({
            "defect_index": i,
            "prompt": d["prompt"],
            "expected": d["expected"],
            "wrong": d.get("wrong", ""),
            "pre_baseline_phase1": pre_phase1,
            "pre_baseline_fresh": pre_fresh,
            "edit_info": edit_info,
            "post": post,
            "result": (
                "strict_fix" if is_strict_fix
                else ("preserve_correct" if is_correct else "still-broken")
            ),
        })

    # Final rollback just in case.
    rollback_to_ramp()

    # 4. Analysis + verdict per pre-registration.
    n = len(defects)
    n_attempted = n - n_skipped
    # Strict fix rate: pre-fresh was not-correct AND post is correct.
    # Verdict uses strict, since "preserve_correct" doesn't count as
    # the edit fixing anything.
    fix_rate_strict = n_fixed_from_wrong / n
    fix_rate_any_correct = n_fixed / n
    if n_fixed_from_wrong >= 7:
        verdict = "CONFIRMED_STRONG"
    elif n_fixed_from_wrong >= 5:
        verdict = "CONFIRMED"
    elif n_fixed_from_wrong >= 2:
        verdict = "MARGINAL"
    else:
        verdict = "REFUTED"

    summary = {
        "experiment": "EXP-024",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_defects": n,
        "n_attempted": n_attempted,
        "n_fixed_any_correct": n_fixed,
        "n_fixed_strict_from_wrong": n_fixed_from_wrong,
        "n_skipped_no_signal": n_skipped,
        "n_regression_breaks": n_regression_breaks,
        "fix_rate_strict": fix_rate_strict,
        "fix_rate_any_correct": fix_rate_any_correct,
        "verdict": verdict,
        "lens_suffix": LENS_SUFFIX,
        "gate_bias": GATE_BIAS,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "per_defect": per_defect,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp024_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 70)
    print("SUMMARY (fresh per-defect baselines)")
    for row in per_defect:
        post_class = row["post"]["class"] if row["post"] else "skipped"
        pre_fresh = row.get("pre_baseline_fresh") or {}
        pre_class = pre_fresh.get("class", "skipped")
        marker_map = {
            "strict_fix": "FIX ",
            "preserve_correct": "KEEP",
            "still-broken": "----",
            "skipped": "SKIP",
        }
        marker = marker_map.get(row["result"], "????")
        print(f"  {marker}  [{row['defect_index']:2d}] fresh_pre={pre_class:7s} -> post={post_class:7s}  {row['prompt'][:60]}")
    print()
    print(f"  n_strict_fix (wrong->correct) = {n_fixed_from_wrong} / {n}  ({fix_rate_strict*100:.0f}%)")
    print(f"  n_any_correct_post            = {n_fixed} / {n}  ({fix_rate_any_correct*100:.0f}%)")
    print(f"  n_skipped = {n_skipped}")
    print(f"  n_regression_breaks = {n_regression_breaks}")
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")

    return summary


if __name__ == "__main__":
    main()
