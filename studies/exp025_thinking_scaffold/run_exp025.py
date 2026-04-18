"""EXP-025: Thinking-Scaffolded Training for SPLICE Edits.

Same sweep protocol as EXP-024 (10 EXP-011 defects, fresh per-defect
baseline, daemon restart between defects) but training_data uses
``_build_training_data_thinking`` — a chat-template-style scaffold
ending with ``<channel|>`` so the training residual at the answer
position matches thinking-mode inference. Both thinking and direct
verifies are measured on the same daemon lifetime per defect.

Pre-registered in experiments/registry.md EXP-025.

Usage:
    source ~/Projects/felixlm/.venv/bin/activate
    python -m studies.exp025_thinking_scaffold.run_exp025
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


def probe(prompt: str, expected: str, wrong: str, *, thinking: bool) -> dict:
    if thinking:
        resp = complete(prompt, SYSTEM_THINK, max_tokens=400)
        _, final = split_thinking(resp.get("content", ""))
    else:
        resp = complete(prompt, SYSTEM_DIRECT, max_tokens=200)
        final = resp.get("content", "").strip()
    return {"final": final, "class": classify(final, expected, wrong)}


def rollback_to_ramp() -> None:
    ramp = {str(i): -2.0 + (i * 4.0 / 34.0) for i in range(35)}
    r = requests.post(
        f"{DAEMON_URL}/api/v1/splice/edit",
        json={"gate_biases": ramp},
        timeout=REQ_TIMEOUT,
    )
    r.raise_for_status()


def main() -> dict:
    assert DEFECTS_PATH.exists(), DEFECTS_PATH
    defects = json.loads(DEFECTS_PATH.read_text())["defects"]
    assert len(defects) == 10, f"expected 10 defects, got {len(defects)}"

    print(f"[exp025] {len(defects)} defects, lens_suffix={LENS_SUFFIX!r}")
    print(f"[exp025] training_data=_build_training_data_thinking")
    print(f"[exp025] gate_bias={GATE_BIAS} seed={SEED} temp={TEMPERATURE}")
    print()

    if not wait_daemon_ready(timeout=5):
        daemon_start()

    # Phase 1 skipped: EXP-024 showed phase 1 baselines drift vs
    # phase-3-fresh baselines. Go straight to phase 2 + phase 3.

    print("[phase 2] stopping daemon, loading HF, training scaffolded spokes")
    daemon_stop()

    edit_infos = []
    hf_model = None
    hf_tokenizer = None
    try:
        import gc

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from crispr_lm.pipeline import (
            _build_training_data_thinking,
            step_localize_with_lens,
            step_train,
        )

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
            lens_out = step_localize_with_lens(
                d["prompt"], d["expected"], d.get("wrong", ""),
                device="cuda", top_k=5, verbose=False, lens_suffix=LENS_SUFFIX,
                model=hf_model, tokenizer=hf_tokenizer,
            )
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

            # Thinking-scaffolded training data — the EXP-025 variable.
            td = _build_training_data_thinking(d["prompt"], d["expected"])
            per_defect_ckpt = RESULTS_DIR / f"ckpt_defect_{i:02d}.pt"
            ckpt_path = step_train(
                d["prompt"], d["expected"], target_layers,
                device="cuda", gate_bias_init=GATE_BIAS,
                model=hf_model, tokenizer=hf_tokenizer, seed=SEED,
                training_data=td,
                ckpt_path=per_defect_ckpt,
            )
            edit_infos.append({
                "target_layers": target_layers,
                "p_correct_peak": p_correct_peak,
                "p_wrong_peak": p_wrong_peak,
                "ckpt_path": str(ckpt_path),
                "skipped": None,
            })
            print(f"       trained (scaffolded) -> {Path(ckpt_path).name}")

    finally:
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

    # Phase 3: push + verify under BOTH system prompts per defect, with
    # daemon restart between defects for isolation.
    print("\n[phase 3] push + verify under thinking + direct (daemon restart between)")

    from crispr_lm.pipeline import Daemon, step_push_spokes_f32

    per_defect = []
    n_think_strict = 0
    n_direct_strict = 0
    n_either_strict = 0
    n_skipped = 0

    for i, (d, edit_info) in enumerate(zip(defects, edit_infos), 1):
        if edit_info.get("skipped") == "no_lens_signal":
            print(f"  [{i:2d}] SKIP (no lens signal)")
            per_defect.append({
                "defect_index": i,
                "prompt": d["prompt"],
                "expected": d["expected"],
                "wrong": d.get("wrong", ""),
                "edit_info": edit_info,
                "pre_think": None,
                "pre_direct": None,
                "post_think": None,
                "post_direct": None,
                "result_think": "skipped",
                "result_direct": "skipped",
            })
            n_skipped += 1
            continue

        # Fresh daemon — clears prior spokes, restores ramp.
        daemon_restart()

        # Fresh baselines under BOTH modes on this lifetime.
        pre_think = probe(d["prompt"], d["expected"], d["wrong"], thinking=True)
        pre_direct = probe(d["prompt"], d["expected"], d["wrong"], thinking=False)

        # Push spokes.
        daemon = Daemon(DAEMON_URL)
        gate_biases_map = {str(L): float(GATE_BIAS) for L in edit_info["target_layers"]}
        push_stats = step_push_spokes_f32(
            Path(edit_info["ckpt_path"]), daemon, gate_biases_map, clear_existing=False
        )

        # Post-edit probes under both modes.
        post_think = probe(d["prompt"], d["expected"], d["wrong"], thinking=True)
        post_direct = probe(d["prompt"], d["expected"], d["wrong"], thinking=False)

        think_was_correct = pre_think["class"] == "correct"
        direct_was_correct = pre_direct["class"] == "correct"
        think_now_correct = post_think["class"] == "correct"
        direct_now_correct = post_direct["class"] == "correct"

        think_strict = think_now_correct and not think_was_correct
        direct_strict = direct_now_correct and not direct_was_correct
        either_strict = think_strict or direct_strict

        if think_strict:
            n_think_strict += 1
        if direct_strict:
            n_direct_strict += 1
        if either_strict:
            n_either_strict += 1

        result_think = (
            "strict_fix" if think_strict
            else ("preserve_correct" if think_now_correct else "still-broken")
        )
        result_direct = (
            "strict_fix" if direct_strict
            else ("preserve_correct" if direct_now_correct else "still-broken")
        )
        print(
            f"  [{i:2d}] think: {pre_think['class']:7s}->{post_think['class']:7s} ({result_think:17s})  "
            f"direct: {pre_direct['class']:7s}->{post_direct['class']:7s} ({result_direct:17s})"
        )
        print(
            f"       post_think: {post_think['final'][:90]!r}"
        )
        print(
            f"       post_direct: {post_direct['final'][:90]!r}"
        )

        per_defect.append({
            "defect_index": i,
            "prompt": d["prompt"],
            "expected": d["expected"],
            "wrong": d.get("wrong", ""),
            "edit_info": edit_info,
            "pre_think": pre_think,
            "pre_direct": pre_direct,
            "post_think": post_think,
            "post_direct": post_direct,
            "push_stats": push_stats,
            "result_think": result_think,
            "result_direct": result_direct,
        })

    rollback_to_ramp()

    n = len(defects)
    if n_think_strict >= 5:
        verdict = "CONFIRMED_STRONG"
    elif n_think_strict >= 3:
        verdict = "CONFIRMED"
    elif n_think_strict >= 1:
        verdict = "MARGINAL"
    else:
        verdict = "REFUTED"

    summary = {
        "experiment": "EXP-025",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_defects": n,
        "n_skipped_no_signal": n_skipped,
        "n_think_strict_fix": n_think_strict,
        "n_direct_strict_fix": n_direct_strict,
        "n_either_strict_fix": n_either_strict,
        "verdict": verdict,
        "lens_suffix": LENS_SUFFIX,
        "gate_bias": GATE_BIAS,
        "seed": SEED,
        "temperature": TEMPERATURE,
        "training_recipe": "_build_training_data_thinking (chat-template scaffold ending <channel|>)",
        "per_defect": per_defect,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"exp025_{ts}.json"
    latest_path = RESULTS_DIR / "latest.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    latest_path.write_text(json.dumps(summary, indent=2, default=str))

    print("\n" + "=" * 74)
    print("SUMMARY (thinking-scaffolded training)")
    for row in per_defect:
        mk_t = {
            "strict_fix": "FIX ",
            "preserve_correct": "KEEP",
            "still-broken": "----",
            "skipped": "SKIP",
        }[row["result_think"]]
        mk_d = {
            "strict_fix": "FIX ",
            "preserve_correct": "KEEP",
            "still-broken": "----",
            "skipped": "SKIP",
        }[row["result_direct"]]
        pre_t = (row["pre_think"] or {}).get("class", "skipped")
        pre_d = (row["pre_direct"] or {}).get("class", "skipped")
        post_t = (row["post_think"] or {}).get("class", "skipped")
        post_d = (row["post_direct"] or {}).get("class", "skipped")
        print(
            f"  T:{mk_t}  D:{mk_d}  [{row['defect_index']:2d}] "
            f"T:{pre_t:7s}->{post_t:7s}  D:{pre_d:7s}->{post_d:7s}  "
            f"{row['prompt'][:52]}"
        )
    print()
    print(f"  thinking strict_fix = {n_think_strict} / {n}")
    print(f"  direct   strict_fix = {n_direct_strict} / {n}  "
          f"(EXP-024 baseline was 2/10 with flat training)")
    print(f"  either   strict_fix = {n_either_strict} / {n}")
    print(f"  skipped (no lens signal) = {n_skipped}")
    print(f"  VERDICT: {verdict}")
    print(f"  saved: {out_path}")

    return summary


if __name__ == "__main__":
    main()
