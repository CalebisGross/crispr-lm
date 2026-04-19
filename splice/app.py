"""SPLICE FastAPI app — v0.1: daemon status + gate-bias overview.

Mounts at ``/``. Templates live in ``splice/templates``; static assets are
delivered via CDN (Tailwind, HTMX) so there is no build pipeline.

Each route is intentionally thin — backend logic lives in
``crispr_lm/`` (daemon_tools, pipeline, diagnosis). Routes compose those
primitives and render Jinja fragments. HTMX does the partial swaps.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import requests
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from crispr_lm.self_correct.daemon_tools import (
    DEFAULT_DAEMON,
    complete,
    get_gate_biases,
)

SYSTEM_THINK = "<|think|>\nAnswer concisely."
SYSTEM_DIRECT = "Answer concisely."
DAEMON_STOP_CMD = ["systemctl", "--user", "stop", "mnemonic"]
DAEMON_START_CMD = ["systemctl", "--user", "start", "mnemonic"]
DAEMON_READY_TIMEOUT_S = 60

HERE = Path(__file__).parent
TEMPLATE_DIR = HERE / "templates"
STATIC_DIR = HERE / "static"

app = FastAPI(title="SPLICE", version="0.1.0")

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


async def _hf_worker(config: dict, timeout_s: int = 600) -> dict:
    """Run a single HF-model task in a subprocess and return its JSON result.

    The long-running uvicorn process never loads transformers itself, so
    every GPU-backed call (logit lens, spoke training) releases its full
    VRAM footprint back to the OS on worker exit. Runs on a thread so
    the async event loop keeps serving HTMX health/gate polls during
    the (up to several-minute) worker lifetime.

    Raises RuntimeError with the worker's stderr/stdout tail on failure.
    """
    cmd = [sys.executable, "-m", "crispr_lm.hf_worker"]
    payload = json.dumps(config)

    def _blocking_run() -> subprocess.CompletedProcess:
        return subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )

    proc = await asyncio.to_thread(_blocking_run)
    if proc.returncode != 0 and not proc.stdout.strip():
        tail = (proc.stderr or "")[-1000:]
        raise RuntimeError(f"hf_worker exited {proc.returncode} with no output. stderr tail:\n{tail}")
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        tail = (proc.stdout or "")[-400:]
        err_tail = (proc.stderr or "")[-400:]
        raise RuntimeError(
            f"hf_worker produced non-JSON stdout ({exc}).\nstdout tail: {tail}\nstderr tail: {err_tail}"
        ) from exc
    if not out.get("ok"):
        raise RuntimeError(out.get("error", "hf_worker failed with no error"))
    return out["result"]


def _daemon_health(daemon_url: str = DEFAULT_DAEMON) -> dict:
    """Fetch mnemonic daemon health. Never raises — returns a structured
    error so the UI can render a disconnected state cleanly."""
    try:
        r = requests.get(f"{daemon_url}/api/v1/health", timeout=2)
        r.raise_for_status()
        return {"ok": True, "data": r.json()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _gate_state(daemon_url: str = DEFAULT_DAEMON) -> dict:
    """Gate-bias vector as {layer: {bias, sigmoid}} sorted by layer index."""
    try:
        biases = get_gate_biases(daemon_url=daemon_url)
    except Exception as exc:
        return {"ok": False, "error": str(exc), "layers": []}
    import math
    layers = []
    for layer, bias in sorted(biases.items()):
        sig = 1.0 / (1.0 + math.exp(-bias))
        layers.append({"layer": layer, "bias": bias, "sigmoid": sig})
    return {"ok": True, "layers": layers}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "health": _daemon_health(),
            "gates": _gate_state(),
            "daemon_url": DEFAULT_DAEMON,
        },
    )


@app.get("/partial/health", response_class=HTMLResponse)
async def partial_health(request: Request):
    return templates.TemplateResponse(
        request, "_health.html", {"health": _daemon_health()}
    )


@app.get("/partial/gates", response_class=HTMLResponse)
async def partial_gates(request: Request):
    return templates.TemplateResponse(
        request, "_gates.html", {"gates": _gate_state()}
    )


def _split_thinking(content: str) -> tuple[str, str]:
    """Return (thinking_trace, final_answer) from a daemon completion.

    Daemon thinking-mode format: ``<|channel>thought\\n...<channel|>final``.
    Empty thinking if no opening; empty final if truncated before close.
    """
    if "<channel|>" in content:
        head, tail = content.rsplit("<channel|>", 1)
        thinking = head.replace("<|channel>", "").strip()
        return thinking, tail.strip()
    if "<|channel>" in content:
        return content.replace("<|channel>", "").strip(), ""
    return "", content.strip()


def _classify(final: str, expected: str, wrong: str) -> dict:
    """Assess whether the final answer contains expected / wrong substrings."""
    fl = final.lower()
    has_expected = bool(expected) and expected.lower() in fl
    has_wrong = bool(wrong) and wrong.lower() in fl
    if has_expected and not has_wrong:
        status, label = "fixed", "CORRECT"
    elif has_wrong and not has_expected:
        status, label = "wrong", "WRONG"
    elif has_expected and has_wrong:
        status, label = "mixed", "MIXED"
    else:
        status, label = "unknown", "NEITHER"
    return {"status": status, "label": label, "has_expected": has_expected, "has_wrong": has_wrong}


def _stop_daemon() -> None:
    subprocess.run(DAEMON_STOP_CMD, check=False)
    time.sleep(2)


def _start_daemon_and_wait() -> bool:
    subprocess.run(DAEMON_START_CMD, check=False)
    t0 = time.time()
    while time.time() - t0 < DAEMON_READY_TIMEOUT_S:
        try:
            r = requests.get(f"{DEFAULT_DAEMON}/api/v1/health", timeout=2)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


@app.post("/diagnose", response_class=HTMLResponse)
async def diagnose(
    request: Request,
    prompt: str = Form(...),
    expected: str = Form(...),
    wrong: str = Form(...),
    top_k: int = Form(5),
    lens_suffix: str = Form(""),
    thinking_mode: str = Form("on"),
):
    """Run the logit lens on HF base to localize the defect on this prompt.

    Side-effect: cycles the mnemonic daemon (stop -> HF work -> start) because
    both compete for VRAM. Blocks the request for 10-25s per invocation.
    A future iteration will hold HF in a persistent worker to avoid the
    repeated load cost.
    """
    prompt = prompt.strip()
    expected = expected.strip()
    wrong = wrong.strip()
    error = None
    payload = None
    t_total_start = time.time()

    _stop_daemon()
    try:
        lens_result = await _hf_worker({
            "op": "lens",
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
            "device": "cuda",
            "top_k": top_k,
            "lens_suffix": lens_suffix,
        })
        payload = {
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
            "lens_suffix": lens_suffix,
            "thinking_mode": thinking_mode,
            **lens_result,
        }
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        daemon_back_up = _start_daemon_and_wait()

    total_s = time.time() - t_total_start
    return templates.TemplateResponse(
        request,
        "_diagnose_result.html",
        {
            "result": payload,
            "error": error,
            "elapsed_s": total_s,
            "daemon_back_up": daemon_back_up,
        },
    )


@app.post("/edit", response_class=HTMLResponse)
async def edit(
    request: Request,
    prompt: str = Form(...),
    expected: str = Form(...),
    wrong: str = Form(...),
    layers: list[int] = Form(...),
    gate_bias: float = Form(1.0),
    seed: int = Form(42),
    thinking_mode: str = Form("on"),
    training_recipe: str = Form("thinking_scaffold"),
):
    """Train corrective spokes at the user-selected layers, push them
    to the daemon, and run verify. Returns a before/after partial with
    regression.

    Expects the daemon to be up on entry (baseline probe). Cycles it for
    the HF train step, restarts it, and runs verify against the live
    daemon.
    """
    prompt = prompt.strip()
    expected = expected.strip()
    wrong = wrong.strip()
    error = None
    result = None
    t0 = time.time()

    system = SYSTEM_THINK if thinking_mode == "on" else SYSTEM_DIRECT
    try:
        # Capture BEFORE answer against the current daemon state.
        pre_resp = complete(prompt, system=system, max_tokens=600)
        _, pre_final = _split_thinking(pre_resp.get("content", ""))
        pre_classification = _classify(pre_final, expected, wrong)

        _stop_daemon()

        # Train spokes in a subprocess so the full HF model's VRAM is
        # returned to the OS on worker exit (see _hf_worker). EXP-025
        # confirmed thinking-scaffolded training strictly dominates flat
        # on the EXP-011 set — default to scaffolded.
        train_result = await _hf_worker({
            "op": "train",
            "prompt": prompt,
            "expected": expected,
            "layers": list(layers),
            "device": "cuda",
            "gate_bias": float(gate_bias),
            "seed": int(seed),
            "training_recipe": training_recipe,
        })
        ckpt_path = Path(train_result["ckpt_path"])

        from crispr_lm.pipeline import Daemon, step_push_spokes_f32, step_verify

        daemon = Daemon(DEFAULT_DAEMON)
        if not daemon.is_ready():
            subprocess.run(DAEMON_START_CMD, check=False)
            _start_daemon_and_wait()

        gate_biases_map = {str(L): float(gate_bias) for L in layers}
        push_stats = step_push_spokes_f32(
            ckpt_path, daemon, gate_biases_map, clear_existing=False
        )

        verify_out = step_verify(daemon, prompt, expected, wrong, system=system)
        post_final = verify_out.get("answer", "")
        post_classification = _classify(post_final, expected, wrong)

        result = {
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
            "layers": list(layers),
            "gate_bias": gate_bias,
            "pre": {"final": pre_final, "classification": pre_classification},
            "post": {"final": post_final, "classification": post_classification},
            "regression": verify_out.get("regression_details") or [],
            "regression_ok": verify_out.get("regression_ok"),
            "regression_total": verify_out.get("regression_total"),
            "push_stats": push_stats,
            "defect_fixed": verify_out.get("defect_fixed"),
        }
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        # Ensure daemon is up so the rest of the UI stays functional.
        try:
            r = requests.get(f"{DEFAULT_DAEMON}/api/v1/health", timeout=2)
            if r.status_code != 200:
                _start_daemon_and_wait()
        except Exception:
            _start_daemon_and_wait()

    total_s = time.time() - t0
    return templates.TemplateResponse(
        request,
        "_edit_result.html",
        {"result": result, "error": error, "elapsed_s": total_s},
    )


@app.post("/rollback", response_class=HTMLResponse)
async def rollback(request: Request):
    """Disable all pushed spokes by driving their gate biases to their
    EXP-31 defaults (linear ramp from -2.0 to +2.0 across 35 layers). This
    does not remove the pushed spoke tensors; it just makes them inert.
    """
    error = None
    try:
        # EXP-31 default gate ramp: -2.0 at L0 to +2.0 at L34, linear.
        default_ramp = {i: -2.0 + (i * 4.0 / 34.0) for i in range(35)}
        from crispr_lm.self_correct.daemon_tools import set_gate_biases
        set_gate_biases(default_ramp)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    return templates.TemplateResponse(
        request,
        "_rollback_result.html",
        {"error": error},
    )


@app.post("/baseline", response_class=HTMLResponse)
async def baseline_probe(
    request: Request,
    prompt: str = Form(...),
    expected: str = Form(""),
    wrong: str = Form(""),
    thinking_mode: str = Form("on"),
):
    """Probe the deployed daemon for a baseline answer to the given defect.

    ``thinking_mode`` controls the system prompt. When "on" (default), uses
    ``SYSTEM_THINK`` to match EXP-011/EXP-020 configs. When "off", uses a
    plain "Answer concisely." and the daemon emits a direct answer without
    the thinking-trace detour. Many Phase 0 "defects" disappear when
    thinking is off — a sign the failure was a reasoning-trace artifact,
    not broken knowledge.
    """
    prompt = prompt.strip()
    expected = expected.strip()
    wrong = wrong.strip()
    error = None
    result = None
    system = SYSTEM_THINK if thinking_mode == "on" else SYSTEM_DIRECT
    try:
        resp = complete(prompt, system=system, max_tokens=800)
        thinking, final = _split_thinking(resp.get("content", ""))
        # When thinking mode is off the daemon returns a plain response with
        # no <|channel> wrapping; _split_thinking already returns the whole
        # content as ``final`` in that case.
        result = {
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
            "thinking_mode": thinking_mode,
            "thinking": thinking,
            "final": final,
            "elapsed_ms": resp.get("elapsed_ms"),
            "tokens_used": resp.get("tokens_used"),
            "mean_prob": resp.get("mean_prob"),
            "classification": _classify(final, expected, wrong),
        }
    except Exception as exc:
        error = str(exc)
    return templates.TemplateResponse(
        request,
        "_baseline_result.html",
        {"result": result, "error": error},
    )
