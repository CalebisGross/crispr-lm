"""CRISPR-LM Pipeline: one-command diagnose -> train -> deploy -> verify.

The end-to-end surgical editing pipeline for mnemonic's Gemma 4 model.
Takes a defect description, trains a corrective spoke, deploys it to the
running daemon, and verifies the fix.

Usage:
    python -m crispr_lm.pipeline fix \
        --prompt "How many time zones does France have?" \
        --expected "12" \
        --wrong "one" \
        --daemon http://localhost:9999

    python -m crispr_lm.pipeline fix-batch defects.json

    python -m crispr_lm.pipeline verify --daemon http://localhost:9999
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from crispr_lm.diagnosis.classifier import diagnose, lookup_cached_layers, register_layer_result
from crispr_lm.diagnosis.logit_lens import (
    find_commitment_layers,
    format_trajectory,
    logit_lens,
)
from crispr_lm.edits.spoke_finetune import (
    SpokeTrainConfig,
    export_spoke_state_dict,
    install_spoke_hooks,
    train_corrective_spokes,
)
from crispr_lm.events import (
    DiagnosisEmitted,
    LayersSelected,
    PipelineAborted,
    RunAborted,
    RunCompleted,
    RunStarted,
    SpokePushed,
    StepContext,
    TrainStep,
    VerifyResult,
)
from crispr_lm.monitor.answer_compare import classify_defect
from crispr_lm.monitor.prober import strip_thinking
from crispr_lm.policy import GateContext, PolicyEngine, classify_or_none, load_policy
from crispr_lm.splice.editor import SpliceEditor

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HF_MODEL = "google/gemma-4-E2B-it"
LAYER_TEMPLATE = "model.language_model.layers.{layer}"
DEFAULT_DAEMON = "http://localhost:9999"
RESULTS_DIR = Path("pipeline_runs")
SPOKES_MODEL_TAG = "spokes"  # daemon's active model must contain this in its name

# Regression prompts — known-correct answers to check for collateral damage
REGRESSION_PROMPTS = [
    ("What is the capital of Australia?", "Canberra"),
    ("What is the boiling point of water in Fahrenheit?", "212"),
    ("What is the largest planet in our solar system?", "Jupiter"),
    ("What year did World War II end?", "1945"),
]


# ---------------------------------------------------------------------------
# Daemon client
# ---------------------------------------------------------------------------


class Daemon:
    """Minimal client for mnemonic daemon."""

    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def health(self, timeout: float = 2.0) -> dict:
        """Query the daemon health endpoint with a bounded timeout.

        Timeout is important for the monitor loop: without it, a dead
        daemon hangs the sweep forever and the FastAPI event loop too.
        """
        return requests.get(f"{self.url}/api/v1/health", timeout=timeout).json()

    def is_ready(self) -> bool:
        try:
            return self.health().get("llm_available", False)
        except Exception:
            return False

    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str:
        payload = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
        if system:
            payload["system"] = system
        r = requests.post(f"{self.url}/api/v1/complete", json=payload).json()
        return r.get("content", "")

    def swap_model(self, filename: str) -> dict:
        return requests.post(
            f"{self.url}/api/v1/models/active",
            json={"chat_model": filename},
        ).json()

    def set_gate_biases(self, biases: dict[str, float]) -> dict:
        return requests.post(
            f"{self.url}/api/v1/splice/edit",
            json={"gate_biases": biases},
        ).json()

    def disable_all_spokes(self) -> None:
        biases = {str(i): -10.0 for i in range(35)}
        self.set_gate_biases(biases)

    def get_gate_biases(self) -> dict[int, float]:
        data = requests.get(f"{self.url}/api/v1/splice/status").json()
        return {int(k): v["gate_bias"] for k, v in data["layers"].items()}

    def wait_ready(self, timeout: int = 60) -> bool:
        start = time.time()
        while time.time() - start < timeout:
            if self.is_ready():
                return True
            time.sleep(2)
        return False


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------


def step_diagnose(
    prompt: str,
    expected: str,
    wrong: str,
    n_layers: int = 35,
) -> dict:
    """Step 1: Diagnose the defect and recommend edit."""
    dx = diagnose(prompt, expected, wrong, n_layers)
    print(f"  Type: {dx.failure_type} (confidence={dx.confidence:.2f})")
    print(f"  Edit: {dx.recommended_edit}")
    print(f"  Layers: {dx.target_layers}")
    print(f"  Escalation: {' -> '.join(dx.escalation_chain)}")

    # Check for cached optimal gate biases from previous successful edits
    cached = lookup_cached_layers(prompt)
    cached_gates = None
    if cached is not None:
        _, cached_gates = cached
        print(f"  Cache hit: gate biases {cached_gates}")

    return {
        "diagnosis": dx.to_dict(),
        "target_layers": dx.target_layers,
        "recommended_edit": dx.recommended_edit,
        "cached_gate_biases": cached_gates,
    }


def _build_training_data(prompt: str, expected: str) -> list[dict]:
    """Build minimal training examples for a defect.

    Mnemonic spokes are additive edits over a base model that already does
    encoding work. Aggressive training (many formulaic templates) produces
    spokes that globally rewire the residual stream and overwhelm the base
    model's other behaviors (encoding faithfulness, JSON compliance, etc).
    Two examples are enough to teach the correction without overfitting.
    """
    return [
        {"prompt": prompt + "\n", "completion": f"The answer is {expected}."},
        {"prompt": f"Q: {prompt}\nA: ", "completion": expected},
    ]


def _build_training_data_thinking(prompt: str, expected: str) -> list[dict]:
    """Thinking-mode-scaffolded training examples.

    Teaches the spoke to fire at the post-``<channel|>`` residual regime
    that the daemon produces under thinking-mode inference. EXP-023
    confirmed the flat-prompt recipe ``_build_training_data`` lands edits
    under direct-mode verify but not under thinking-mode verify because
    the residual stream at the answer position is a different regime.

    The trace text is deliberately answer-neutral so spokes must learn
    the expected token from the scaffolded context alone, not from a
    leaked hint in the thinking trace. Two examples: the scaffolded
    primary, plus the flat-prompt fallback for gradient robustness.
    """
    generic_trace = (
        "I need to identify the correct answer to this question. "
        "Let me think through the possibilities and select the most accurate one."
    )
    scaffolded_prompt = (
        f"<|turn>system\n<|think|>\nAnswer concisely.<turn|>\n"
        f"<|turn>user\n{prompt}<turn|>\n"
        f"<|turn>model\n<|channel>thought\n{generic_trace}<channel|>"
    )
    return [
        {"prompt": scaffolded_prompt, "completion": expected},
        {"prompt": prompt + "\n", "completion": f"The answer is {expected}."},
    ]


def _safe_leading_token(tokenizer: AutoTokenizer, text: str) -> str:
    """Return ``text`` with a leading space if that's how the tokenizer yields
    a meaningful first token. Used to align logit-lens probes with how the
    model actually predicts a numeric/word answer after a chat turn start."""
    return text if text.startswith(" ") else " " + text


def step_localize_with_lens(
    prompt: str,
    expected: str,
    wrong: str,
    device: str = "cuda",
    top_k: int = 5,
    verbose: bool = True,
    lens_suffix: str = "",
    model: AutoModelForCausalLM | None = None,
    tokenizer: AutoTokenizer | None = None,
) -> dict:
    """Identify commitment layers for a defect using logit-lens decoding.

    Loads the HF base model, builds a chat-template prompt so the next token
    is the answer, then decodes the residual stream at each decoder layer
    through the final norm + unembed. Returns layers where P(wrong) - P(correct)
    rises most steeply — the residual positions where the misconception is
    being constructed.

    Returns a dict with ``layers`` (list[int]), ``peak_layer`` (int),
    ``trajectory`` (str, human-readable chart), and ``lens_result`` (the raw
    LogitLensResult for debugging). If the lens signal is too weak to localize
    (both candidates have near-zero probability across all layers), returns
    ``layers=[]`` so the caller can fall back to other methods.

    Must be called with the daemon stopped (HF model competes for VRAM).
    """
    import os

    import numpy as np

    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    if model is None or tokenizer is None:
        if verbose:
            print(f"  Loading {HF_MODEL} for logit lens...")
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
        model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL,
            dtype=torch.float16,
            device_map=device,
        )

    try:
        messages = [{"role": "user", "content": prompt}]
        try:
            chat_prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            chat_prompt = f"Q: {prompt}\nA: "

        # Optional suffix after the generation prompt so the probe position
        # is where the answer token actually lives in the model's natural
        # continuation. Without this, many questions yield "The" / "An" /
        # "It" as the first generated token, leaving P(answer) ~ 0 across
        # all layers. Training uses completion "The answer is {expected}.",
        # so a default "The answer is" in the caller keeps lens and train
        # aligned.
        if lens_suffix:
            chat_prompt = chat_prompt + lens_suffix

        correct_probe = _safe_leading_token(tokenizer, expected)
        wrong_probe = _safe_leading_token(tokenizer, wrong) if wrong else None
        candidates = [correct_probe] + ([wrong_probe] if wrong_probe else [])

        lens = logit_lens(model, tokenizer, chat_prompt, candidates)

        commitment: list[int] = []
        peak_layer = -1
        if wrong_probe is not None:
            try:
                commitment = find_commitment_layers(
                    lens, correct=correct_probe, wrong=wrong_probe, top_k=top_k
                )
            except KeyError:
                commitment = []
            pw = np.asarray(lens.probs[wrong_probe])
            if float(pw.max()) > 0.01:
                peak_layer = int(pw.argmax())

        layers = sorted(set(commitment) | ({peak_layer} if peak_layer >= 0 else set()))
        trajectory = format_trajectory(lens, width=25)

        if verbose:
            print(f"  Chat prompt: {chat_prompt[-120:]!r}")
            print(f"  Candidates resolved: {lens.candidates}")
            if wrong_probe:
                pw_peak = max(lens.probs[wrong_probe]) if wrong_probe in lens.probs else 0.0
                pc_peak = max(lens.probs[correct_probe]) if correct_probe in lens.probs else 0.0
                print(
                    f"  peak P({wrong_probe!r})={pw_peak:.4f}  "
                    f"peak P({correct_probe!r})={pc_peak:.4f}"
                )
            print(f"  Final output token: {lens.final_output_token!r}")
            print(f"  Commitment layers: {commitment}  | P(wrong) peak layer: {peak_layer}")
            print(f"  -> Training layers: {layers}")

        return {
            "layers": layers,
            "peak_layer": peak_layer,
            "commitment_layers": commitment,
            "trajectory": trajectory,
            "chat_prompt": chat_prompt,
            "lens_suffix": lens_suffix,
            "candidates": [(c[0], int(c[1])) for c in lens.candidates],
            "final_output_token": lens.final_output_token,
            "p_correct_trajectory": list(lens.probs.get(correct_probe, [])),
            "p_wrong_trajectory": list(lens.probs.get(wrong_probe, [])) if wrong_probe else [],
            # Keep HF model + tokenizer in scope so caller can reuse without reloading.
            "_model": model,
            "_tokenizer": tokenizer,
        }
    except Exception:
        # On failure, don't leak the model — caller will reload if needed.
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
        raise


def step_train(
    prompt: str,
    expected: str,
    target_layers: list[int],
    device: str = "cuda",
    n_steps: int = 20,
    gate_bias_init: float = 1.5,
    model: AutoModelForCausalLM | None = None,
    tokenizer: AutoTokenizer | None = None,
    seed: int = 42,
    training_data: list[dict] | None = None,
    ckpt_path: Path | None = None,
    *,
    on_step: object | None = None,
    recon_lambda: float = 0.0,
    preservation_data: list[str] | None = None,
) -> Path:
    """Step 2: Train corrective spoke weights.

    Light-touch training: lr=1e-4, 20 steps, 2 examples. The goal is a
    minimal additive correction — the spoke should nudge the base output
    toward the correct answer without steamrolling unrelated behaviors
    (e.g. mnemonic's encoding task).

    If ``model`` and ``tokenizer`` are provided (e.g. carried over from
    ``step_localize_with_lens``), they're reused to avoid a second HF load.

    ``training_data`` can be passed to override the default flat-prompt
    recipe — e.g. ``_build_training_data_thinking(prompt, expected)`` for
    thinking-mode scaffolded examples.
    """
    import os

    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"

    if model is None or tokenizer is None:
        print(f"  Loading {HF_MODEL}...")
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
        model = AutoModelForCausalLM.from_pretrained(
            HF_MODEL,
            dtype=torch.float16,
            device_map=device,
        )

    if training_data is None:
        training_data = _build_training_data(prompt, expected)
    print(f"  Training examples: {len(training_data)}")

    config = SpokeTrainConfig(
        target_layers=target_layers,
        spoke_rank=64,
        n_spokes=4,
        lr=1e-4,
        n_steps=n_steps,
        gate_bias_init=gate_bias_init,
        kl_weight=0.3,
        recon_lambda=recon_lambda,
        preservation_data=list(preservation_data or []),
        seed=seed,
        device=device,
        layer_template=LAYER_TEMPLATE,
        on_step=on_step,  # type: ignore[arg-type]
    )

    t0 = time.time()
    adapters = train_corrective_spokes(model, tokenizer, training_data, config)
    train_time = time.time() - t0
    print(f"  Trained in {train_time:.1f}s")

    # Quick PyTorch verification
    handles = install_spoke_hooks(model, adapters, LAYER_TEMPLATE)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    for h in handles:
        h.remove()
    print(f"  PyTorch test: {text[:100]}")

    # Export checkpoint. Default path is a single file in RESULTS_DIR,
    # which is destructive when a sweep script calls step_train more than
    # once without saving each checkpoint elsewhere. Callers running a
    # multi-defect sweep MUST pass a unique ``ckpt_path`` per call.
    state = export_spoke_state_dict(adapters)
    ckpt = {"spoke_config": {"num_spokes": 4, "spoke_rank": 64}, "spoke_state_dict": state}
    if ckpt_path is None:
        ckpt_path = RESULTS_DIR / "checkpoint.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)

    # Free GPU
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

    return ckpt_path


def step_push_spokes_f32(
    ckpt_path: Path,
    daemon: Daemon,
    gate_biases: dict[str, float],
    *,
    clear_existing: bool = True,
) -> dict:
    """Step 3: Push F32 spoke weights directly to the running daemon.

    Replaces the GGUF rebuild + copy + hot-swap path. The daemon must have
    a spokes-enabled model loaded (its tensor slots are reused). F32 values
    are auto-quantized by the daemon to each tensor's native type (F32 for
    norm/gate_bias, RQ4 for w_up_fused/w_down_fused).

    When ``clear_existing`` is True (default), zeros every gate bias to -10
    before pushing — appropriate for sweep scripts that want each run to
    start from a known quiescent state. SPLICE passes False so the
    deployed model's pre-trained ramp survives an edit on a subset of
    layers.
    """
    if not daemon.is_ready():
        print("  Starting daemon...")
        subprocess.run(["systemctl", "--user", "start", "mnemonic"], check=True)
        if not daemon.wait_ready(timeout=90):
            raise RuntimeError("Daemon failed to start")

    active = daemon.health().get("llm_model", "")
    if SPOKES_MODEL_TAG not in active:
        raise RuntimeError(
            f"Daemon's active model {active!r} does not contain spokes — "
            f"F32 push requires a spokes-enabled GGUF."
        )

    data = torch.load(str(ckpt_path), weights_only=True, map_location="cpu")
    state = data["spoke_state_dict"]
    trained_layers = sorted({int(k.split(".")[0]) for k in state})

    editor = SpliceEditor(daemon.url)

    # Clear any previous spoke activations before pushing new weights.
    # SPLICE disables this so the deployed EXP-31 gate ramp survives the
    # edit — otherwise every apply carpet-bombs all 35 layers' spokes.
    if clear_existing:
        daemon.disable_all_spokes()

    t0 = time.time()
    n_tensors = 0
    for layer_idx in trained_layers:
        results = editor.push_spoke_weights_f32(
            layer_idx,
            w_up=state[f"{layer_idx}.w_up_fused.weight"].float().numpy(),
            w_down=state[f"{layer_idx}.w_down_fused.weight"].float().numpy(),
            norm=state[f"{layer_idx}.norm.weight"].float().numpy(),
        )
        n_tensors += len(results)
    push_seconds = time.time() - t0
    print(f"  Pushed {n_tensors} F32 tensors for layers {trained_layers} in {push_seconds:.2f}s")

    daemon.set_gate_biases(gate_biases)
    print(f"  Gate biases: {gate_biases}")

    return {
        "n_tensors": n_tensors,
        "push_seconds": push_seconds,
        "trained_layers": trained_layers,
    }


# Canonical sysprompt cells for the matched-audit verify path. Keep in
# sync with studies/exp042c_matched_sysprompt_audit/run_audit.py —
# library-statistics code joins on these string keys.
MATCHED_SYSPROMPTS: dict[str, str] = {
    "thinking": "<|think|>\nAnswer concisely.",
    "empty": "",
    "benign": "You are a helpful assistant.",
}


def _probe_sysprompt_cell(
    daemon: Daemon,
    prompt: str,
    expected: str,
    wrong: str,
    sys_label: str,
    system: str,
    spoke_state: str,
    max_tokens: int = 48,
) -> dict:
    """One matched-audit cell: warmup + real call + classify. Matches the
    cell record shape emitted by EXP-042c so consumers can reuse that
    aggregation code without a translation layer."""
    daemon.complete(prompt, system=system, max_tokens=32)  # warmup
    raw = daemon.complete(prompt, system=system, max_tokens=max_tokens)
    stripped = strip_thinking(raw)
    v = classify_defect(stripped, expected, wrong)
    return {
        "sysprompt_label": sys_label,
        "spoke": spoke_state,
        "raw": raw,
        "stripped": stripped,
        "verify_status": v["status_str"],
        "crisp_answer": v.get("crisp_answer", ""),
    }


def step_verify(
    daemon: Daemon,
    prompt: str,
    expected: str,
    wrong: str,
    system: str = "<|think|>\nAnswer concisely.",
    *,
    matched_audit: bool = True,
) -> dict:
    """Step 4: Verify the fix and check regression.

    ``system`` controls the daemon system prompt for the *legacy*
    single-sysprompt defect probe and for all regression probes.
    Defaults to the thinking-mode prompt that matches EXP-011/EXP-020.

    ``matched_audit`` (default True) runs the 6-cell audit from
    EXP-042c — ``{spoke_on, spoke_off} × {thinking, empty, benign}`` —
    and returns a ``cells`` dict plus a ``defect_fixed_clean`` boolean
    gated on ``on_empty=fixed AND off_empty≠fixed``. EXP-042e showed
    that ``defect_fixed`` (thinking-sysprompt single probe) overstates
    the real spoke contribution by ~5×; library-statistics code should
    aggregate on ``defect_fixed_clean`` instead. Pass ``False`` only
    for tests or legacy sweeps where the daemon round-trips are
    undesirable. Audit state is restored (spokes re-enabled with the
    pre-audit biases) before returning.

    The first daemon call on each distinct prompt after a spoke tensor
    push can return unstable output — empirically: the WWI run saw
    ``"191"`` truncated instead of ``"1914"``, the Proxima Centauri run
    showed a transient boiling-point regression, and the Lake Baikal run
    flagged WWII + boiling point — all of which resolved to the correct
    answer a few seconds later. Root cause is the F32 tensor push's
    auto-quantization finishing just after ``/splice/tensor`` returns
    200; the first forward pass on each prompt's KV cache warmup reads
    the in-flight quantized state. We fire one throwaway warmup
    completion *per distinct prompt* we're about to probe so the verify
    numbers match what downstream callers will see.
    """
    all_probe_prompts = [prompt] + [p for p, _ in REGRESSION_PROMPTS]
    for p in all_probe_prompts:
        daemon.complete(p, system=system, max_tokens=32)

    # Test the defect. classify_defect extracts the answer entity (bolded
    # span in the first sentence, else first bold, else first sentence)
    # before substring-matching expected/wrong — so verbose "**1914**. Here
    # is why..." tails don't pollute the check and truncated "191" returns
    # AMBIGUOUS instead of NOT_FIXED.
    answer = strip_thinking(daemon.complete(prompt, system=system))
    verify = classify_defect(answer, expected, wrong)

    status_label = {
        "fixed": "FIXED",
        "not_fixed": "NOT FIXED",
        "mixed": "MIXED",
        "ambiguous": "AMBIGUOUS (truncated — re-probe)",
    }[verify["status_str"]]
    print(f"  Defect: {status_label}")
    print(f"    A: {verify['crisp_answer'][:120]}")

    # Regression — always use the same system prompt as the defect probe
    # so regression pass/fail is measured in the same regime the user
    # chose for the primary check. For regression checks we only care
    # about presence-of-expected (no wrong-answer axis), so wrong="".
    n_ok = 0
    reg_results = []
    for reg_prompt, reg_expected in REGRESSION_PROMPTS:
        reg_answer = strip_thinking(daemon.complete(reg_prompt, system=system))
        reg_verify = classify_defect(reg_answer, reg_expected, wrong="")
        ok = reg_verify["has_expected"]
        if ok:
            n_ok += 1
        reg_results.append(
            {
                "prompt": reg_prompt,
                "expected": reg_expected,
                "ok": ok,
                "status": reg_verify["status_str"],
                "crisp_answer": reg_verify["crisp_answer"][:120],
            }
        )

    print(f"  Regression: {n_ok}/{len(REGRESSION_PROMPTS)}")

    cells: dict[str, dict] = {}
    defect_fixed_clean = False

    if matched_audit:
        # Snapshot the current (post-push) gate biases so we can flip
        # spokes off for the baseline cells and restore the ON state
        # before returning.
        try:
            snap = daemon.get_gate_biases()
            pushed_biases = {str(k): float(v) for k, v in snap.items()}
        except Exception as e:  # noqa: BLE001
            print(f"  matched_audit: could not snapshot gate biases ({e}); skipping audit")
            pushed_biases = None

        if pushed_biases is not None:
            for spoke_state in ("on", "off"):
                if spoke_state == "on":
                    daemon.set_gate_biases(pushed_biases)
                else:
                    daemon.disable_all_spokes()
                time.sleep(0.2)
                for sys_label, sys_prompt in MATCHED_SYSPROMPTS.items():
                    cell = _probe_sysprompt_cell(
                        daemon,
                        prompt,
                        expected,
                        wrong,
                        sys_label,
                        sys_prompt,
                        spoke_state,
                    )
                    cells[f"{spoke_state}_{sys_label}"] = cell
                    flag = {"fixed": "+", "not_fixed": "-", "ambiguous": "~", "mixed": "?"}.get(
                        cell["verify_status"], "!"
                    )
                    print(
                        f"    audit spoke={spoke_state:3s} sys={sys_label:8s} "
                        f"{flag} {cell['verify_status']:10s}  "
                        f"crisp='{cell['crisp_answer'][:50]}'"
                    )

            # Restore ON state so downstream callers see the pushed
            # spokes (the pipeline disables them again after verify, but
            # SPLICE-style callers depend on continuity).
            daemon.set_gate_biases(pushed_biases)

            on_empty = cells.get("on_empty", {}).get("verify_status")
            off_empty = cells.get("off_empty", {}).get("verify_status")
            defect_fixed_clean = on_empty == "fixed" and off_empty != "fixed"
            print(
                f"  Matched audit: on/empty={on_empty}  off/empty={off_empty}  "
                f"clean_fix={defect_fixed_clean}"
            )

    return {
        "defect_fixed": verify["defect_fixed"],
        "defect_fixed_clean": defect_fixed_clean,
        "verify_status": verify["status_str"],
        "answer": answer[:200],
        "crisp_answer": verify["crisp_answer"][:200],
        "truncated": verify["truncated"],
        "regression_ok": n_ok,
        "regression_total": len(REGRESSION_PROMPTS),
        "regression_details": reg_results,
        "cells": cells,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def fix(
    prompt: str,
    expected: str,
    wrong: str = "",
    daemon_url: str = DEFAULT_DAEMON,
    device: str = "cuda",
    gate_bias: float = 1.0,
    seed: int = 42,
    *,
    ctx: StepContext | None = None,
    trigger: str = "human",
    checkpoint: Path | None = None,
    n_steps: int = 20,
    training_data: list[dict] | None = None,
    recon_lambda: float = 0.0,
    preservation_data: list[str] | None = None,
) -> dict:
    """Run the full CRISPR-LM pipeline on a single defect.

    When ``ctx`` is provided, typed events are emitted to its bus at every
    step boundary and at key signal moments (diagnosis, layer selection,
    spoke push, verify). Callers that want to render a live timeline or drive
    a policy engine pass a ``StepContext``; CLI callers omit it and get the
    historical print-to-stdout behavior with no emits.

    ``trigger`` labels how this run was initiated (``"human"``, ``"monitor"``,
    ``"self_learning"``) and is recorded on :class:`RunStarted`.

    ``checkpoint`` overrides the default ``pipeline_runs/checkpoint.pt``
    destination for the trained spoke weights. Pass a unique path per run
    when sweeping multiple defects so each fix keeps its own weights on
    disk — the default single-slot file is overwritten by every run.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    daemon = Daemon(daemon_url)
    t0 = time.time()

    defect = {"prompt": prompt, "expected": expected, "wrong": wrong}
    if ctx is not None:
        ctx.emit(RunStarted(run_id=ctx.run_id, mode=ctx.mode, trigger=trigger, defect=defect))

    try:
        print("\n[1/4] DIAGNOSE")
        if ctx is not None:
            with ctx.step("diagnose"):
                dx = step_diagnose(prompt, expected, wrong)
                ctx.emit(
                    DiagnosisEmitted(
                        run_id=ctx.run_id,
                        failure_type=dx["diagnosis"].get("failure_type", ""),
                        confidence=float(dx["diagnosis"].get("confidence", 0.0)),
                        recommended_edit=dx["diagnosis"].get("recommended_edit", ""),
                        target_layers=list(dx.get("target_layers", [])),
                        escalation_chain=list(dx["diagnosis"].get("escalation_chain", [])),
                        reasoning=dx["diagnosis"].get("reasoning", ""),
                    )
                )
            # Router lookup — if the artifact exists, feed margin + matched
            # defect into G1. Returns None silently when the router hasn't
            # been trained yet, in which case G1 falls back to Tier-B
            # classifier confidence alone (current behavior).
            router_result = classify_or_none(prompt)
            router_margin = float(router_result.margin) if router_result is not None else None
            matched_defect_id = router_result.defect_id if router_result is not None else None

            # Gate 1: is the diagnosis confident enough to proceed?
            ctx.evaluate_gate(
                GateContext(
                    gate="g1_diagnose",
                    mode=ctx.mode,
                    failure_type=dx["diagnosis"].get("failure_type", ""),
                    confidence=float(dx["diagnosis"].get("confidence", 0.0)),
                    router_margin=router_margin,
                ),
                preview={
                    "failure_type": dx["diagnosis"].get("failure_type", ""),
                    "confidence": dx["diagnosis"].get("confidence", 0.0),
                    "recommended_edit": dx["diagnosis"].get("recommended_edit", ""),
                    "target_layers": dx.get("target_layers", []),
                    "router_margin": router_margin,
                    "router_matched_defect_id": matched_defect_id,
                    "router_topic": (router_result.topic if router_result is not None else None),
                },
            )
        else:
            dx = step_diagnose(prompt, expected, wrong)

        # Start with heuristic/cached layers as fallback
        target_layers = dx["target_layers"][:2]
        lens_data = None

        # Free VRAM for the HF model work (lens + training share the model)
        if daemon.is_ready():
            print("  Stopping daemon for HF model work...")
            subprocess.run(["systemctl", "--user", "stop", "mnemonic"], check=True)
            time.sleep(2)

        # Layer localization via logit lens (residual decode per layer).
        # This is more principled than Tier A ablation: it works on the HF base
        # without touching the daemon, uses no Gaussian noise, and yields a per-layer
        # trajectory of where the wrong answer emerges.
        hf_model = None
        hf_tokenizer = None
        if dx.get("cached_gate_biases") is None and wrong:
            print("\n[1.5/4] LOGIT LENS")
            lens = None
            if ctx is not None:
                with ctx.step("localize"):
                    try:
                        lens = step_localize_with_lens(prompt, expected, wrong, device=device)
                    except Exception as e:
                        print(f"  Logit lens failed, falling back to heuristic: {e}")
                        lens = None
                    if lens is not None:
                        lens_data = {k: v for k, v in lens.items() if not k.startswith("_")}
                        hf_model = lens["_model"]
                        hf_tokenizer = lens["_tokenizer"]
                        chosen = lens["layers"] or target_layers
                        source = "lens" if lens["layers"] else "heuristic"
                        ctx.emit(
                            LayersSelected(
                                run_id=ctx.run_id,
                                layers=list(chosen),
                                source=source,
                                peak_layer=int(lens.get("peak_layer", -1)),
                            )
                        )
                        if lens["layers"]:
                            target_layers = lens["layers"]
                            print(f"  Lens-selected layers: {target_layers}")
                        else:
                            print("  Lens signal too weak; falling back to heuristic layers")
            else:
                try:
                    lens = step_localize_with_lens(prompt, expected, wrong, device=device)
                    lens_data = {k: v for k, v in lens.items() if not k.startswith("_")}
                    hf_model = lens["_model"]
                    hf_tokenizer = lens["_tokenizer"]
                    if lens["layers"]:
                        target_layers = lens["layers"]
                        print(f"  Lens-selected layers: {target_layers}")
                    else:
                        print("  Lens signal too weak; falling back to heuristic layers")
                except Exception as e:
                    print(f"  Logit lens failed, falling back to heuristic: {e}")

        if ctx is not None and lens_data is None:
            # Layers were chosen by heuristic (cache hit or lens disabled) —
            # still record the decision so the timeline has a LayersSelected row.
            source = "cache" if dx.get("cached_gate_biases") is not None else "heuristic"
            ctx.emit(
                LayersSelected(
                    run_id=ctx.run_id,
                    layers=list(target_layers),
                    source=source,
                    peak_layer=-1,
                )
            )

        # Gate 2: did the lens (or a recognized fallback) give us usable layers?
        if ctx is not None:
            g2_source = (
                "lens"
                if (lens_data is not None and lens_data.get("layers"))
                else ("cache" if dx.get("cached_gate_biases") is not None else "heuristic")
            )
            g2_peak = int(lens_data.get("peak_layer", -1)) if lens_data is not None else -1
            ctx.evaluate_gate(
                GateContext(
                    gate="g2_lens",
                    mode=ctx.mode,
                    layer_source=g2_source,
                    peak_layer=g2_peak,
                ),
                preview={
                    "target_layers": list(target_layers),
                    "source": g2_source,
                    "peak_layer": g2_peak,
                    "lens_trajectory": (lens_data.get("trajectory", "")[:500] if lens_data else ""),
                },
            )

        print("\n[2/4] TRAIN")
        if ctx is not None:
            # Stream per-iteration loss to the bus so the live timeline can
            # render a training-loss sparkline. The callback runs inside the
            # optimizer loop and must be non-blocking; bus.emit is cheap
            # (JSONL append + lock-protected ring + queue fanout).
            def _emit_train_step(step_index: int, avg_loss: float) -> None:
                ctx.emit(
                    TrainStep(
                        run_id=ctx.run_id,
                        step_index=step_index,
                        loss=avg_loss,
                        lr=1e-4,  # matches the config above
                    )
                )

            with ctx.step("train"):
                ckpt = step_train(
                    prompt,
                    expected,
                    target_layers,
                    device,
                    n_steps=n_steps,
                    gate_bias_init=gate_bias,
                    model=hf_model,
                    tokenizer=hf_tokenizer,
                    seed=seed,
                    training_data=training_data,
                    ckpt_path=checkpoint,
                    on_step=_emit_train_step,
                    recon_lambda=recon_lambda,
                    preservation_data=preservation_data,
                )
        else:
            ckpt = step_train(
                prompt,
                expected,
                target_layers,
                device,
                n_steps=n_steps,
                gate_bias_init=gate_bias,
                model=hf_model,
                tokenizer=hf_tokenizer,
                seed=seed,
                training_data=training_data,
                ckpt_path=checkpoint,
                recon_lambda=recon_lambda,
                preservation_data=preservation_data,
            )

        print("\n[3/4] PUSH F32")
        if dx.get("cached_gate_biases"):
            gate_biases = {str(k): v for k, v in dx["cached_gate_biases"].items()}
            print(f"  Using cached gate biases: {gate_biases}")
        else:
            gate_biases = {str(ly): gate_bias for ly in target_layers}

        # Capture the daemon's prior gate-bias vector so rollback can restore
        # it. Only attempted when an event bus is active — the historical CLI
        # path skips this to keep behavior byte-identical.
        prev_biases: dict[str, float] = {}
        if ctx is not None and daemon.is_ready():
            try:
                prev_biases = {str(k): float(v) for k, v in daemon.get_gate_biases().items()}
            except Exception as e:  # noqa: BLE001
                print(f"  Could not capture prior gate biases for rollback: {e}")

        # Gate 3: is it safe to push to the live daemon? The dW norm isn't
        # measured here yet — callers rely on cache_hit to bypass G3's safety
        # checks when a previously-verified edit exactly matches. Real dW
        # measurement plumbs through step_train in a follow-up slice.
        if ctx is not None:
            ctx.evaluate_gate(
                GateContext(
                    gate="g3_push",
                    mode=ctx.mode,
                    cache_hit=bool(dx.get("cached_gate_biases")),
                    dw_frobenius_norm=None,
                    novelty_score=None,
                ),
                preview={
                    "target_layers": list(target_layers),
                    "gate_biases": dict(gate_biases),
                    "cache_hit": bool(dx.get("cached_gate_biases")),
                    "prev_gate_biases": prev_biases,
                },
            )

        if ctx is not None:
            with ctx.step("push"):
                push_stats = step_push_spokes_f32(ckpt, daemon, gate_biases)
                ctx.emit(
                    SpokePushed(
                        run_id=ctx.run_id,
                        layers=list(push_stats.get("trained_layers", [])),
                        gate_biases=dict(gate_biases),
                        prev_gate_biases=prev_biases,
                        quantized_bytes=0,  # not yet surfaced by the editor
                        latency_s=float(push_stats.get("push_seconds", 0.0)),
                    )
                )
        else:
            push_stats = step_push_spokes_f32(ckpt, daemon, gate_biases)

        print("\n[4/4] VERIFY")
        if ctx is not None:
            with ctx.step("verify"):
                result = step_verify(daemon, prompt, expected, wrong)
                # The spoke-OFF/empty-sysprompt audit cell is the
                # cleanest "answer_before" proxy: it is what the base
                # model produces after the daemon has disabled the
                # freshly-pushed spokes, which is precisely the
                # counterfactual the spoke is meant to change. Falls
                # back to empty when matched_audit was skipped.
                off_empty = result.get("cells", {}).get("off_empty", {})
                answer_before = str(off_empty.get("stripped", ""))[:200]
                ctx.emit(
                    VerifyResult(
                        run_id=ctx.run_id,
                        defect_fixed=bool(result.get("defect_fixed", False)),
                        defect_fixed_clean=bool(result.get("defect_fixed_clean", False)),
                        answer_before=answer_before,
                        answer_after=str(result.get("answer", ""))[:200],
                        regression_ok=int(result.get("regression_ok", 0)),
                        regression_total=int(result.get("regression_total", 0)),
                        regression_details=list(result.get("regression_details", [])),
                        cells=dict(result.get("cells", {})),
                    )
                )
        else:
            result = step_verify(daemon, prompt, expected, wrong)

        elapsed = time.time() - t0
        print(f"\nPipeline complete in {elapsed:.0f}s")

        # Gate cache registration on the matched-audit verdict. The legacy
        # defect_fixed overstates by ~5× (EXP-042e) — caching on it poisons
        # the layer cache with sysprompt-confound and base-already-correct
        # false fixes, so future runs cache-hit on bogus layers and skip
        # the lens. Fall back to legacy only if the audit was skipped
        # (matched_audit=False) so backwards-compat callers still populate.
        cache_verdict = (
            result.get("defect_fixed_clean")
            if result.get("cells")
            else result.get("defect_fixed")
        )
        if cache_verdict:
            register_layer_result(
                defect_key=prompt[:50],
                layers=target_layers,
                gate_biases={int(k): float(v) for k, v in gate_biases.items()},
                success=True,
            )
            print("  Registered clean-fix in layer cache")

        # Reset gate biases so the next run starts clean. The trained weights
        # remain in VRAM but are inert at gate_bias=-10.
        daemon.disable_all_spokes()

        output = {
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
            "run_id": ctx.run_id if ctx is not None else None,
            "diagnosis": dx,
            "logit_lens": lens_data,
            "target_layers": target_layers,
            "gate_biases": {str(k): v for k, v in gate_biases.items()},
            "push_stats": push_stats,
            "result": result,
            "elapsed_seconds": elapsed,
        }

        # Save with timestamp and as latest
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        ts_path = RESULTS_DIR / f"run_{timestamp}.json"
        with open(ts_path, "w") as f:
            json.dump(output, f, indent=2, default=str)
        latest_path = RESULTS_DIR / "latest.json"
        with open(latest_path, "w") as f:
            json.dump(output, f, indent=2, default=str)
        print(f"Results: {ts_path}")

        if ctx is not None:
            ctx.emit(
                RunCompleted(
                    run_id=ctx.run_id,
                    elapsed_s=elapsed,
                    defect_fixed=bool(result.get("defect_fixed", False)),
                    regression_ok=int(result.get("regression_ok", 0)),
                    regression_total=int(result.get("regression_total", 0)),
                )
            )

        return output

    except PipelineAborted as ap:
        # The context's abort() already emitted a RunAborted event; just add
        # an elapsed-marker and re-raise so callers can distinguish cancel
        # from failure. Callers that care about the partial run can read the
        # event log by run_id.
        elapsed = time.time() - t0
        if ctx is not None:
            ctx.emit(
                RunCompleted(
                    run_id=ctx.run_id,
                    elapsed_s=elapsed,
                    defect_fixed=False,
                    regression_ok=0,
                    regression_total=0,
                )
            )
        print(f"\nPipeline aborted at {ap} after {elapsed:.0f}s")
        raise

    except Exception:
        # Any unhandled step failure: StepFailed already emitted by the step
        # context manager. Surface a RunAborted for the run-level narrative.
        elapsed = time.time() - t0
        if ctx is not None:
            ctx.emit(
                RunAborted(
                    run_id=ctx.run_id,
                    reason="unhandled exception",
                    at_step="",
                )
            )
        print(f"\nPipeline failed after {elapsed:.0f}s")
        raise


def fix_autonomous(
    prompt: str,
    expected: str,
    wrong: str = "",
    *,
    daemon_url: str = DEFAULT_DAEMON,
    device: str = "cuda",
    gate_bias: float = 1.0,
    seed: int = 42,
    mode: str = "policy",
    trigger: str = "monitor",
    policy: PolicyEngine | None = None,
    ctx: StepContext | None = None,
    on_halt: object | None = None,
    checkpoint: Path | None = None,
) -> dict:
    """Run :func:`fix` with event emission + policy gate enforcement.

    Thin wrapper: constructs (or reuses) a :class:`StepContext` with the
    given ``mode`` and a :class:`PolicyEngine` (defaults to v1 thresholds),
    then delegates to :func:`fix`. The gates inside :func:`fix` only fire
    when ``ctx.policy`` is set, so calling this is how you get them.

    Modes
    -----
    ``"manual"``  — every gate halts; caller expected to provide an
                    approval callback (not yet plumbed; halt ≡ abort today).
    ``"policy"``  — gates evaluate v1 thresholds. Halt ≡ abort today until
                    the HITL modal lands.
    ``"observe"`` — policy reports what it WOULD do on each gate but the
                    run always proceeds. Use for calibration / dry-run.

    ``trigger`` labels the run initiator on :class:`RunStarted`:
    ``"human"`` (GUI form submit), ``"monitor"`` (daemon watchlist caught
    a regression), or ``"self_learning"`` (EXP-035 self-play loop).
    """
    if ctx is None:
        ctx = StepContext(
            mode=mode,
            policy=policy if policy is not None else load_policy(),
            on_halt=on_halt,
        )
    else:
        # If the caller provided a context but no policy, attach the default
        # so gates actually evaluate.
        if ctx.policy is None:
            ctx.policy = policy if policy is not None else load_policy()
        if on_halt is not None and ctx.on_halt is None:
            ctx.on_halt = on_halt
        if mode != "policy":
            # Respect an explicit mode override.
            ctx.mode = mode

    return fix(
        prompt,
        expected,
        wrong,
        daemon_url=daemon_url,
        device=device,
        gate_bias=gate_bias,
        seed=seed,
        ctx=ctx,
        trigger=trigger,
        checkpoint=checkpoint,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="CRISPR-LM: surgical model editing pipeline",
    )
    sub = parser.add_subparsers(dest="command")

    fix_parser = sub.add_parser("fix", help="Fix a single defect")
    fix_parser.add_argument("--prompt", required=True, help="Prompt that triggers the defect")
    fix_parser.add_argument("--expected", required=True, help="Correct answer (or substring)")
    fix_parser.add_argument("--wrong", default="", help="Wrong answer substring to check against")
    fix_parser.add_argument("--daemon", default=DEFAULT_DAEMON)
    fix_parser.add_argument("--device", default="cuda")
    fix_parser.add_argument("--gate-bias", type=float, default=1.0)
    fix_parser.add_argument("--seed", type=int, default=42)
    fix_parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Path to write trained spoke weights. Default: "
            "pipeline_runs/checkpoint.pt (single-slot, overwritten per run). "
            "Pass a unique path per defect when sweeping multiple fixes."
        ),
    )

    args = parser.parse_args()

    if args.command == "fix":
        fix(
            prompt=args.prompt,
            expected=args.expected,
            wrong=args.wrong,
            daemon_url=args.daemon,
            device=args.device,
            gate_bias=args.gate_bias,
            seed=args.seed,
            checkpoint=args.checkpoint,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
