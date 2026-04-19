"""Subprocess worker for HF-model GPU operations.

Runs a single HF task (logit lens, or spoke training) then exits, so the
OS reclaims all CUDA/HIP memory deterministically. The long-running
uvicorn process never holds the ~10 GB HF model between requests.

Protocol:
    stdin:  JSON config, see _run()
    stdout: JSON result {"ok": bool, "result": ..., "error": ...}
    stderr: HF / transformers logs pass through

Invocation:
    python -m crispr_lm.hf_worker < config.json > result.json
"""

from __future__ import annotations

import contextlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any


def _run_lens(cfg: dict) -> dict:
    """Logit-lens localization. Returns the payload shape expected by
    splice.app's /diagnose route."""
    from crispr_lm.pipeline import step_localize_with_lens

    lens = step_localize_with_lens(
        prompt=cfg["prompt"],
        expected=cfg["expected"],
        wrong=cfg["wrong"],
        device=cfg.get("device", "cuda"),
        top_k=int(cfg.get("top_k", 5)),
        verbose=False,
        lens_suffix=cfg.get("lens_suffix", ""),
    )
    # Keep only JSON-safe fields; drop model/tokenizer refs.
    p_correct = [float(x) for x in (lens.get("p_correct_trajectory") or [])]
    p_wrong = [float(x) for x in (lens.get("p_wrong_trajectory") or [])]
    return {
        "target_layers": list(lens.get("layers") or []),
        "peak_layer": int(lens.get("peak_layer", -1)),
        "commitment_layers": list(lens.get("commitment_layers") or []),
        "p_correct": p_correct,
        "p_wrong": p_wrong,
        "candidates": list(lens.get("candidates") or []),
        "final_output_token": str(lens.get("final_output_token", "")),
        "n_layers": max(len(p_correct), len(p_wrong)),
    }


def _run_train(cfg: dict) -> dict:
    """Spoke training. Returns checkpoint path."""
    from crispr_lm.pipeline import (
        _build_training_data,
        _build_training_data_thinking,
        step_train,
    )

    recipe = cfg.get("training_recipe", "thinking_scaffold")
    if recipe == "flat":
        td = _build_training_data(cfg["prompt"], cfg["expected"])
    else:
        td = _build_training_data_thinking(cfg["prompt"], cfg["expected"])

    ckpt_path = step_train(
        prompt=cfg["prompt"],
        expected=cfg["expected"],
        target_layers=list(cfg["layers"]),
        device=cfg.get("device", "cuda"),
        gate_bias_init=float(cfg.get("gate_bias", 1.0)),
        seed=int(cfg.get("seed", 42)),
        training_data=td,
    )
    return {"ckpt_path": str(Path(ckpt_path))}


def _dispatch(cfg: dict) -> Any:
    op = cfg.get("op")
    if op == "lens":
        return _run_lens(cfg)
    if op == "train":
        return _run_train(cfg)
    raise ValueError(f"unknown op: {op!r}")


def main() -> int:
    raw = sys.stdin.read()
    # Stash the real stdout BEFORE redirecting: step_train and HF library
    # calls print progress + load-bar traffic to stdout, which would otherwise
    # pollute the JSON output channel the parent process parses.
    real_stdout = sys.stdout
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError as exc:
        real_stdout.write(json.dumps({"ok": False, "error": f"bad config json: {exc}"}))
        return 1
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = _dispatch(cfg)
        real_stdout.write(json.dumps({"ok": True, "result": result}))
        return 0
    except Exception:
        real_stdout.write(json.dumps({"ok": False, "error": traceback.format_exc()}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
