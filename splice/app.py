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
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from crispr_lm.events import (
    DiagnosisEmitted,
    EventBus,
    HumanDecision,
    LayersSelected,
    RunAborted,
    RunCompleted,
    RunStarted,
    SpokePushed,
    StepContext,
    VerifyResult,
    get_default_bus,
)
from crispr_lm.monitor import AblationProber, ConsistencyProber, Prober, Watchlist
from crispr_lm.monitor.ablation_client import (
    MnemonicAblateClient,
    get_non_zero_gate_bias_layers,
)
from crispr_lm.self_correct.daemon_tools import (
    DEFAULT_DAEMON,
    complete,
    get_gate_biases,
)

_log = logging.getLogger(__name__)

SYSTEM_THINK = "<|think|>\nAnswer concisely."
SYSTEM_DIRECT = "Answer concisely."
DAEMON_STOP_CMD = ["systemctl", "--user", "stop", "mnemonic"]
DAEMON_START_CMD = ["systemctl", "--user", "start", "mnemonic"]
DAEMON_READY_TIMEOUT_S = 60

# Mnemonic's /complete returns ``mean_prob`` — the mean token probability of the
# generated tokens. Low values mean the daemon was making it up. Threshold
# picked conservatively; tune with a pre-registered calibration study later.
LOW_CONFIDENCE_THRESHOLD = 0.40

HERE = Path(__file__).parent
TEMPLATE_DIR = HERE / "templates"
STATIC_DIR = HERE / "static"

app = FastAPI(title="SPLICE", version="0.1.0")

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))

# ── Event substrate ─────────────────────────────────────────────────────────

# Process-wide bus. Shared with any emitter (pipeline.fix(ctx=...), monitor,
# policy engine). Tests can substitute via a fresh EventBus and ``ACTIVE_RUNS``
# lookup via app.dependency_overrides if needed.
EVENT_BUS: EventBus = get_default_bus()

# Active StepContext objects keyed by run_id — the /runs/<id>/abort endpoint
# looks up the context here and flips its abort_event. Entries are inserted
# by /edit (and eventually /fix_autonomous) at run start and removed on
# completion via the finally blocks there.
ACTIVE_RUNS: dict[str, StepContext] = {}
_ACTIVE_RUNS_LOCK = threading.Lock()


def _register_active_run(ctx: StepContext) -> None:
    with _ACTIVE_RUNS_LOCK:
        ACTIVE_RUNS[ctx.run_id] = ctx


def _unregister_active_run(run_id: str) -> None:
    with _ACTIVE_RUNS_LOCK:
        ACTIVE_RUNS.pop(run_id, None)


# Pending approvals: keyed by the seq of the ApprovalRequested event.
# Each entry is {"event": threading.Event, "decision": "approve"|"reject",
# "run_id": str, "gate": str, "reason": str}. The pipeline thread (running
# inside asyncio.to_thread or a BackgroundTask) blocks on the event; the
# /approve/{seq} or /reject/{seq} HTTP handler sets the decision and
# releases the event.
PENDING_APPROVALS: dict[int, dict[str, Any]] = {}
_PENDING_LOCK = threading.Lock()

# Default timeout for a pending approval. Tunable per call; 5 min is long
# enough that a user can inspect + click, short enough that an orphaned
# run doesn't pin VRAM forever.
APPROVAL_TIMEOUT_S = 300.0


def _wait_for_approval(gate: str, approval_seq: int, preview: dict[str, Any]) -> str:
    """Block until the human clicks approve/reject on the given approval, or
    timeout. Returns ``"approve"`` or ``"reject"``.

    Called as the ``on_halt`` callback on a :class:`StepContext` the GUI
    routes construct for autonomous runs. Must be safe to invoke from a
    worker thread; doesn't touch the event loop directly.
    """
    ev = threading.Event()
    entry = {
        "event": ev,
        "decision": "reject",  # default on timeout
        "gate": gate,
        "preview": preview,
    }
    with _PENDING_LOCK:
        PENDING_APPROVALS[approval_seq] = entry
    try:
        if ev.wait(timeout=APPROVAL_TIMEOUT_S):
            return entry["decision"]
        _log.warning(
            "approval %s at gate %s timed out after %.0fs — rejecting",
            approval_seq,
            gate,
            APPROVAL_TIMEOUT_S,
        )
        return "reject"
    finally:
        with _PENDING_LOCK:
            PENDING_APPROVALS.pop(approval_seq, None)


def _render_event(event: dict[str, Any]) -> str:
    """Render one event to its HTML row via per-type template dispatch.

    Looks for ``events/_<event_type>.html``; falls back to ``events/_generic.html``
    for unknown types. The rendered fragment is inserted into the timeline
    container by HTMX (either as an initial hydration inside a replay
    response, or as the body of an SSE ``data:`` line).
    """
    event_type = event.get("event_type", "")
    template_name = f"events/_{event_type}.html"
    try:
        tmpl = templates.get_template(template_name)
    except Exception:
        tmpl = templates.get_template("events/_generic.html")
    return tmpl.render(event=event)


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

    Emits a typed narrative to the event bus (RunStarted, per-step
    Started/Finished, LayersSelected, SpokePushed, VerifyResult,
    RunCompleted) so the live timeline reflects progress in real time
    while this request is blocked waiting on the HF worker + verify.
    """
    prompt = prompt.strip()
    expected = expected.strip()
    wrong = wrong.strip()
    error = None
    result = None
    t0 = time.time()

    system = SYSTEM_THINK if thinking_mode == "on" else SYSTEM_DIRECT

    # One StepContext per /edit call. Registered so POST /runs/<id>/abort
    # can flip the abort signal; the inner steps don't yet cooperatively
    # poll it, but emitting the RunAborted event is still meaningful and
    # callers can interpret it as "the user asked us to stop, verify at
    # your own risk if this run completes anyway".
    ctx = StepContext(
        bus=EVENT_BUS,
        mode="manual",
    )
    _register_active_run(ctx)
    ctx.emit(
        RunStarted(
            run_id=ctx.run_id,
            mode=ctx.mode,
            trigger="human",
            defect={"prompt": prompt, "expected": expected, "wrong": wrong},
        )
    )
    # The layers are user-selected here (from the diagnose SVG), so emit
    # a LayersSelected with source="user" to make that provenance explicit
    # in the timeline.
    ctx.emit(
        LayersSelected(
            run_id=ctx.run_id,
            layers=list(layers),
            source="user",
            peak_layer=-1,
        )
    )

    defect_fixed = False
    reg_ok = 0
    reg_total = 0
    try:
        # Capture BEFORE answer against the current daemon state.
        with ctx.step("baseline_probe"):
            pre_resp = complete(prompt, system=system, max_tokens=600)
            _, pre_final = _split_thinking(pre_resp.get("content", ""))
            pre_classification = _classify(pre_final, expected, wrong)
            # DiagnosisEmitted here carries the pre-edit classification as
            # the "failure_type" payload so the timeline shows what the
            # user was trying to fix before training starts.
            ctx.emit(
                DiagnosisEmitted(
                    run_id=ctx.run_id,
                    failure_type=pre_classification.get("label", ""),
                    confidence=1.0 if pre_classification.get("has_wrong") else 0.5,
                    recommended_edit="spoke_training",
                    target_layers=list(layers),
                    escalation_chain=["spoke_training"],
                    reasoning=f"pre-edit answer: {pre_final[:120]}",
                )
            )

        with ctx.step("train"):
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

        # Capture prior gate biases for rollback provenance.
        prev_biases: dict[str, float] = {}
        try:
            prev_biases = {str(k): float(v) for k, v in daemon.get_gate_biases().items()}
        except Exception as exc:  # noqa: BLE001
            _log.debug("prior gate-bias capture failed: %s", exc)

        with ctx.step("push"):
            push_stats = step_push_spokes_f32(
                ckpt_path, daemon, gate_biases_map, clear_existing=False
            )
            ctx.emit(
                SpokePushed(
                    run_id=ctx.run_id,
                    layers=list(push_stats.get("trained_layers", [])),
                    gate_biases=dict(gate_biases_map),
                    prev_gate_biases=prev_biases,
                    quantized_bytes=0,
                    latency_s=float(push_stats.get("push_seconds", 0.0)),
                )
            )

        with ctx.step("verify"):
            verify_out = step_verify(daemon, prompt, expected, wrong, system=system)
            post_final = verify_out.get("answer", "")
            post_classification = _classify(post_final, expected, wrong)
            defect_fixed = bool(verify_out.get("defect_fixed"))
            defect_fixed_clean = bool(verify_out.get("defect_fixed_clean"))
            reg_ok = int(verify_out.get("regression_ok", 0))
            reg_total = int(verify_out.get("regression_total", 0))
            ctx.emit(
                VerifyResult(
                    run_id=ctx.run_id,
                    defect_fixed=defect_fixed,
                    defect_fixed_clean=defect_fixed_clean,
                    answer_before=pre_final[:200],
                    answer_after=post_final[:200],
                    regression_ok=reg_ok,
                    regression_total=reg_total,
                    regression_details=verify_out.get("regression_details") or [],
                    cells=dict(verify_out.get("cells", {})),
                )
            )

        result = {
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
            "run_id": ctx.run_id,
            "layers": list(layers),
            "gate_bias": gate_bias,
            "pre": {"final": pre_final, "classification": pre_classification},
            "post": {"final": post_final, "classification": post_classification},
            "regression": verify_out.get("regression_details") or [],
            "regression_ok": reg_ok,
            "regression_total": reg_total,
            "push_stats": push_stats,
            "defect_fixed": defect_fixed,
            "defect_fixed_clean": defect_fixed_clean,
            "cells": verify_out.get("cells", {}),
        }
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        ctx.emit(
            RunAborted(
                run_id=ctx.run_id,
                reason=error,
                at_step="",
            )
        )
    finally:
        # Ensure daemon is up so the rest of the UI stays functional.
        try:
            r = requests.get(f"{DEFAULT_DAEMON}/api/v1/health", timeout=2)
            if r.status_code != 200:
                _start_daemon_and_wait()
        except Exception:
            _start_daemon_and_wait()
        ctx.emit(
            RunCompleted(
                run_id=ctx.run_id,
                elapsed_s=time.time() - t0,
                defect_fixed=defect_fixed,
                regression_ok=reg_ok,
                regression_total=reg_total,
            )
        )
        _unregister_active_run(ctx.run_id)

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


# ── Event stream + replay ────────────────────────────────────────────────

SSE_KEEPALIVE_S = 15.0


@app.get("/events/stream")
async def events_stream(request: Request, run_id: str | None = None, since: int = -2):
    """Server-Sent Events stream of pipeline events.

    Each SSE message is named with the event's ``event_type`` (HTMX ``sse-swap``
    can target specific types) and its ``data:`` payload is the pre-rendered
    HTML row. Clients append rows to the timeline with ``hx-swap="beforeend"``.

    Query parameters:
      ``run_id``: if present, only events for that run are streamed.
      ``since``:  last seq the client has. -2 (default) = no backlog, live only;
                  -1 = include everything in the ring buffer; N ≥ 0 = include
                  events with seq > N.
    """

    # Translate the HTTP-friendly ``since`` into the bus API contract.
    if since == -2:
        replay_since: int | None = None
    else:
        replay_since = since

    async def _generator():
        # Send an initial comment so the EventSource fires onopen immediately
        # — otherwise the client sits in "connecting" state until the first
        # real event arrives, which can feel like "the stream is broken".
        yield ": connected\n\n"
        last_ping = time.time()
        try:
            async with EVENT_BUS.subscribe(replay_since=replay_since) as stream:
                async for event in stream:
                    if await request.is_disconnected():
                        break
                    if run_id is not None and event.get("run_id") != run_id:
                        continue
                    html = _render_event(event)
                    # HTML may contain literal newlines — SSE requires each
                    # line be prefixed with "data: ". Avoid that complexity
                    # by stripping newlines (the template emits a single
                    # <div>…</div> with no line breaks we care about).
                    html_single = html.replace("\n", "")
                    yield f"event: {event.get('event_type','message')}\ndata: {html_single}\n\n"
                    now = time.time()
                    if now - last_ping > SSE_KEEPALIVE_S:
                        yield ": keepalive\n\n"
                        last_ping = now
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _log.warning("SSE stream error: %s", exc)
            yield f": error {exc!s}\n\n"

    return StreamingResponse(
        _generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering if proxied
        },
    )


@app.get("/events/replay", response_class=HTMLResponse)
async def events_replay(run_id: str | None = None, since: int = -1, limit: int = 200):
    """Cold-start hydration: pre-rendered HTML fragment of historical events.

    Used on page load to populate the timeline with the last N events (or a
    specific run_id) before the live SSE stream attaches. Returns a concatenated
    string of per-event rows — the template simply dumps this into the timeline
    container and the subsequent SSE-appended rows line up beneath.
    """
    events = EVENT_BUS.replay(since=since, run_id=run_id)
    if limit and len(events) > limit:
        events = events[-limit:]
    rows = [_render_event(e) for e in events]
    return HTMLResponse("".join(rows))


@app.get("/events/replay.json", response_class=JSONResponse)
async def events_replay_json(run_id: str | None = None, since: int = -1, limit: int = 500):
    """Machine-readable replay (for non-HTML consumers and tests)."""
    events = EVENT_BUS.replay(since=since, run_id=run_id)
    if limit and len(events) > limit:
        events = events[-limit:]
    return JSONResponse({"events": events, "count": len(events)})


@app.post("/runs/{run_id}/abort", response_class=JSONResponse)
async def abort_run(run_id: str, reason: str = Form("user requested stop")):
    """Flip the abort signal on an in-flight run.

    The orchestrator checks ``ctx.abort_event`` at every step boundary and
    unwinds with a :class:`~crispr_lm.events.PipelineAborted` exception,
    which emits a ``RunAborted`` event the GUI already knows how to render.
    """
    with _ACTIVE_RUNS_LOCK:
        ctx = ACTIVE_RUNS.get(run_id)
    if ctx is None:
        raise HTTPException(
            status_code=404,
            detail=f"no active run with id {run_id!r} (completed or never existed)",
        )
    ctx.abort(reason=reason)
    return {"ok": True, "run_id": run_id, "reason": reason}


# ── HITL approvals ───────────────────────────────────────────────────────


def _resolve_approval(
    seq: int, decision: str, reason: str = ""
) -> dict[str, Any]:
    """Shared body for /approve and /reject. Emits HumanDecision and
    unblocks the waiting pipeline thread. Raises 404 if the approval isn't
    pending (already resolved, timed out, or never existed).
    """
    with _PENDING_LOCK:
        entry = PENDING_APPROVALS.get(seq)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"no pending approval with seq={seq}",
            )
        # Look up run_id from the ApprovalRequested event on disk.
        run_id = ""
        for evt in EVENT_BUS.replay(since=seq - 1):
            if evt.get("seq") == seq:
                run_id = evt.get("run_id", "")
                break
        entry["decision"] = decision
        entry["event"].set()
    gate_name = entry.get("gate", "")
    EVENT_BUS.emit(
        HumanDecision(
            run_id=run_id,
            gate=gate_name,
            decision=decision,
            reason=reason,
        )
    )
    return {
        "ok": True,
        "seq": seq,
        "decision": decision,
        "run_id": run_id,
        "gate": gate_name,
    }


def _approval_html(seq: int, decision: str, run_id: str, gate: str) -> HTMLResponse:
    """Small fragment that hx-swap places where the approval row used to be."""
    colour = "emerald" if decision == "approve" else "rose"
    label = "✓ APPROVED" if decision == "approve" else "✗ REJECTED"
    row_cls = (
        f"timeline-row font-mono text-xs border-b border-slate-800 "
        f"py-1.5 px-2 bg-{colour}-900/20"
    )
    rid_pill = (
        f'<span class="inline-block px-1.5 rounded bg-indigo-950 '
        f'text-indigo-300 mr-2">{run_id[:8]}</span>'
    )
    badge = (
        f'<span class="inline-block px-1.5 rounded bg-{colour}-800 '
        f'text-{colour}-100 mr-2">{label}</span>'
    )
    return HTMLResponse(
        f'<div class="{row_cls}">'
        f'  <span class="text-slate-500 mr-2">#{seq}</span>'
        f"  {rid_pill}"
        f"  {badge}"
        f'  <span class="text-slate-400 mr-2">{gate}</span>'
        f'  <span class="text-[10px] text-slate-500">decision recorded</span>'
        f"</div>"
    )


@app.post("/approve/{seq}")
async def approve_gate(request: Request, seq: int, reason: str = Form("")):
    """Approve a pending policy halt. Unblocks the pipeline to proceed.

    Returns an HTML fragment for HTMX callers (timeline Approve button),
    else a JSON body for programmatic callers.
    """
    out = _resolve_approval(seq, "approve", reason)
    if request.headers.get("HX-Request"):
        return _approval_html(seq, "approve", out["run_id"], out.get("gate", "") or "")
    return JSONResponse(out)


@app.post("/reject/{seq}")
async def reject_gate(request: Request, seq: int, reason: str = Form("")):
    """Reject a pending policy halt. Aborts the run cleanly."""
    out = _resolve_approval(seq, "reject", reason)
    if request.headers.get("HX-Request"):
        return _approval_html(seq, "reject", out["run_id"], out.get("gate", "") or "")
    return JSONResponse(out)


# ── Monitor (watchlist + prober) ─────────────────────────────────────────

WATCHLIST = Watchlist()

MONITOR_STATUS: dict[str, Any] = {
    "running": False,
    "interval_s": 60,
    "last_sweep_at": 0.0,
    "last_summary": {"checked": 0, "skipped": 0, "triggered": [], "errors": {}},
    "task": None,  # asyncio.Task reference, not serialized
}
_MONITOR_LOCK = threading.Lock()

# ── Consistency probe (Feature #3) ───────────────────────────────────────
# Self-consistency probing of ambient prompts. Runs inline with /baseline
# when enabled: every Nth user-facing answer gets a paraphrased re-ask and
# the answers are compared via bge-small-en-v1.5 cosine. Calibrated at
# θ=0.75 by EXP-038 (PARTIAL: macro-F1=0.780, FPR=0.180). Events surface
# in the timeline; GUI surfaces similarity numerically so the user can
# calibrate their own trust given the known 18% FPR.
CONSISTENCY_STATUS: dict[str, Any] = {
    "enabled": False,
    "sample_rate": 20,  # 1-in-N ambient prompts
    "similarity_threshold": 0.75,  # EXP-038 best-θ
    "max_tokens": 20,  # paraphrase re-ask cap (verbose-FP guard, handoff 2026-04-21)
    "sampled": 0,  # total ambient prompts sampled for probing
    "emitted": 0,  # total inconsistency events emitted this process lifetime
    "last_reason": "",  # reason string from last maybe_probe call
    "last_emitted_at": 0.0,
}
_CONSISTENCY_LOCK = threading.Lock()
_CONSISTENCY_PROBER: ConsistencyProber | None = None


def _get_consistency_prober() -> ConsistencyProber:
    """Lazy singleton — built on first enable (paraphrase bank load is ~2s)."""
    global _CONSISTENCY_PROBER
    if _CONSISTENCY_PROBER is None:
        from crispr_lm.pipeline import DEFAULT_DAEMON as PIPE_DEFAULT_DAEMON
        from crispr_lm.pipeline import Daemon as PipelineDaemon

        with _CONSISTENCY_LOCK:
            sample_rate = int(CONSISTENCY_STATUS["sample_rate"])
            threshold = float(CONSISTENCY_STATUS["similarity_threshold"])
            max_tokens = int(CONSISTENCY_STATUS["max_tokens"])
        _CONSISTENCY_PROBER = ConsistencyProber(
            daemon_factory=lambda: PipelineDaemon(PIPE_DEFAULT_DAEMON),
            bus=EVENT_BUS,
            sample_rate=sample_rate,
            similarity_threshold=threshold,
            max_tokens=max_tokens,
        )
    return _CONSISTENCY_PROBER


def _make_prober() -> Prober:
    """Factory for a fresh Prober bound to the process-wide bus + daemon."""
    from crispr_lm.pipeline import DEFAULT_DAEMON as PIPE_DEFAULT_DAEMON
    from crispr_lm.pipeline import Daemon as PipelineDaemon

    daemon_url = PIPE_DEFAULT_DAEMON
    return Prober(
        watchlist=WATCHLIST,
        daemon_factory=lambda: PipelineDaemon(daemon_url),
        bus=EVENT_BUS,
    )


# ── Ablation probe (Feature #4) ──────────────────────────────────────────
# Gate-bias ablation disagreement probing of ambient prompts. Runs inline
# with /baseline when enabled: every Nth user-facing answer triggers a
# paired plain/ablated completion over M paraphrase variants, and an
# AblationDisagreement event fires when ≥K of M variants disagree under
# the EXP-038c substring-override comparator. The set of layers to ablate
# is resolved on /ablation/start from /api/v1/splice/status so the probe
# targets the deployed spoke stack exactly; restart the probe after
# editing biases to pick up a new target set.
ABLATION_STATUS: dict[str, Any] = {
    "enabled": False,
    "sample_rate": 50,  # 1-in-N ambient prompts (2×M daemon calls per probe)
    "n_variants": 3,  # M in N-of-M voting
    "k_threshold": 2,  # K in N-of-M
    "ablate_layers": [],  # resolved on start; empty → probe won't run
    "sampled": 0,
    "emitted": 0,
    "last_reason": "",
    "last_emitted_at": 0.0,
}
_ABLATION_LOCK = threading.Lock()
_ABLATION_PROBER: AblationProber | None = None


def _get_ablation_prober() -> AblationProber | None:
    """Lazy singleton — built on first enable with the layers snapshotted
    at start time. Returns ``None`` when no layers are configured to
    ablate; the dispatcher treats that as a no-op.
    """
    global _ABLATION_PROBER
    if _ABLATION_PROBER is None:
        with _ABLATION_LOCK:
            sample_rate = int(ABLATION_STATUS["sample_rate"])
            n_variants = int(ABLATION_STATUS["n_variants"])
            k_threshold = int(ABLATION_STATUS["k_threshold"])
            layers = list(ABLATION_STATUS["ablate_layers"])
        if not layers:
            return None
        _ABLATION_PROBER = AblationProber(
            client_factory=lambda: MnemonicAblateClient(),
            bus=EVENT_BUS,
            sample_rate=sample_rate,
            n_variants=n_variants,
            disagreement_threshold=k_threshold,
            ablate_layers=layers,
        )
    return _ABLATION_PROBER


async def _monitor_loop() -> None:
    """Background task: sweep the watchlist every ``interval_s`` seconds."""
    prober = _make_prober()
    while True:
        interval = 60
        try:
            with _MONITOR_LOCK:
                if not MONITOR_STATUS["running"]:
                    return
                interval = int(MONITOR_STATUS["interval_s"])
            # Run sweep in a thread so the event loop keeps serving.
            result = await asyncio.to_thread(prober.sweep)
            with _MONITOR_LOCK:
                MONITOR_STATUS["last_sweep_at"] = time.time()
                MONITOR_STATUS["last_summary"] = {
                    "checked": result.checked,
                    "skipped": result.skipped,
                    "triggered": list(result.triggered),
                    "errors": dict(result.errors),
                }
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            _log.exception("monitor loop error: %s", exc)
        await asyncio.sleep(max(5, interval))


@app.post("/monitor/start", response_class=HTMLResponse)
async def monitor_start(interval_s: int = Form(60)):
    """Start the daemon monitor loop."""
    with _MONITOR_LOCK:
        if MONITOR_STATUS["running"]:
            return HTMLResponse(_render_monitor_status_html())
        MONITOR_STATUS["running"] = True
        MONITOR_STATUS["interval_s"] = max(5, int(interval_s))
        MONITOR_STATUS["task"] = asyncio.create_task(_monitor_loop())
    return HTMLResponse(_render_monitor_status_html())


@app.post("/monitor/stop", response_class=HTMLResponse)
async def monitor_stop():
    """Stop the monitor loop. Cancels the running task cleanly."""
    with _MONITOR_LOCK:
        MONITOR_STATUS["running"] = False
        task = MONITOR_STATUS.get("task")
        MONITOR_STATUS["task"] = None
    if task is not None:
        task.cancel()
    return HTMLResponse(_render_monitor_status_html())


@app.get("/partial/monitor/status", response_class=HTMLResponse)
async def partial_monitor_status():
    return HTMLResponse(_render_monitor_status_html())


def _render_monitor_status_html() -> str:
    with _MONITOR_LOCK:
        s = dict(MONITOR_STATUS)
    running = bool(s["running"])
    interval = int(s["interval_s"])
    last_at = float(s.get("last_sweep_at", 0.0))
    summary = s.get("last_summary", {})
    last_str = (
        f"last sweep {int(time.time() - last_at)}s ago"
        if last_at > 0
        else "no sweeps yet"
    )
    if running:
        button = (
            '<button class="px-3 py-1 rounded bg-rose-700 hover:bg-rose-600 '
            'text-rose-100 text-[11px] mono" hx-post="/monitor/stop" '
            'hx-target="#monitor-status" hx-swap="innerHTML">Stop monitor</button>'
        )
        state_label = (
            '<span class="text-emerald-300">● running</span>'
            f'<span class="text-emerald-500 ml-2">every {interval}s</span>'
        )
    else:
        button = (
            '<button class="px-3 py-1 rounded bg-indigo-600 hover:bg-indigo-500 '
            'text-indigo-100 text-[11px] mono" hx-post="/monitor/start" '
            'hx-target="#monitor-status" hx-swap="innerHTML" '
            f'hx-vals=\'{{"interval_s": {interval}}}\'>Start monitor</button>'
        )
        state_label = '<span class="text-zinc-400">○ stopped</span>'

    checked = int(summary.get("checked", 0))
    skipped = int(summary.get("skipped", 0))
    triggered = summary.get("triggered") or []
    trig_str = f" · {len(triggered)} triggered" if triggered else ""

    wrapper_attrs = (
        'hx-get="/partial/monitor/status" hx-trigger="every 5s" hx-swap="innerHTML"'
        if running
        else ""
    )
    return (
        f'<div class="rounded bg-zinc-900 border border-zinc-700 p-3 '
        f'text-xs mono flex items-center justify-between" {wrapper_attrs}>'
        f"  <div>{state_label}"
        f'    <span class="text-zinc-500 ml-3">{last_str}'
        f" · {checked} checked · {skipped} skipped{trig_str}</span></div>"
        f"  {button}"
        "</div>"
    )


@app.post("/consistency/start", response_class=HTMLResponse)
async def consistency_start(
    sample_rate: int = Form(20),
    similarity_threshold: float = Form(0.75),
    max_tokens: int = Form(20),
):
    """Enable the self-consistency probe.

    The probe runs inline with /baseline — every Nth ambient prompt gets a
    paraphrased re-ask and the answers are compared. EXP-038 calibrated
    θ=0.75 as the best-F1 point (PARTIAL verdict: macro-F1=0.780, 18% FPR).
    ``max_tokens`` caps the paraphrase response length to guard against
    the verbose-answer FPs logged in the EXP-038c pilot (handoff
    2026-04-21). The user can dial any of the three knobs via the GUI.
    """
    with _CONSISTENCY_LOCK:
        CONSISTENCY_STATUS["enabled"] = True
        CONSISTENCY_STATUS["sample_rate"] = max(1, int(sample_rate))
        CONSISTENCY_STATUS["similarity_threshold"] = float(similarity_threshold)
        CONSISTENCY_STATUS["max_tokens"] = max(1, int(max_tokens))
    # Reset the singleton so the new knobs take effect on the next probe.
    global _CONSISTENCY_PROBER
    _CONSISTENCY_PROBER = None
    return HTMLResponse(_render_consistency_status_html())


@app.post("/consistency/stop", response_class=HTMLResponse)
async def consistency_stop():
    """Disable the self-consistency probe. In-flight probes still finish."""
    with _CONSISTENCY_LOCK:
        CONSISTENCY_STATUS["enabled"] = False
    return HTMLResponse(_render_consistency_status_html())


@app.get("/partial/consistency/status", response_class=HTMLResponse)
async def partial_consistency_status():
    return HTMLResponse(_render_consistency_status_html())


def _render_consistency_status_html() -> str:
    with _CONSISTENCY_LOCK:
        s = dict(CONSISTENCY_STATUS)
    enabled = bool(s["enabled"])
    rate = int(s["sample_rate"])
    theta = float(s["similarity_threshold"])
    max_tokens = int(s["max_tokens"])
    sampled = int(s["sampled"])
    emitted = int(s["emitted"])
    last_reason = str(s.get("last_reason", ""))

    if enabled:
        button = (
            '<button class="px-3 py-1 rounded bg-rose-700 hover:bg-rose-600 '
            'text-rose-100 text-[11px] mono" hx-post="/consistency/stop" '
            'hx-target="#consistency-status" hx-swap="innerHTML">Stop probe</button>'
        )
        state_label = (
            '<span class="text-amber-300">● probing</span>'
            f'<span class="text-amber-500 ml-2">1/{rate} · θ={theta:.2f} · ≤{max_tokens}t</span>'
        )
    else:
        button = (
            '<button class="px-3 py-1 rounded bg-amber-700 hover:bg-amber-600 '
            'text-amber-100 text-[11px] mono" hx-post="/consistency/start" '
            'hx-target="#consistency-status" hx-swap="innerHTML" '
            f"hx-vals='{{\"sample_rate\": {rate}, "
            f'"similarity_threshold": {theta}, "max_tokens": {max_tokens}}}\'>'
            "Start probe</button>"
        )
        state_label = '<span class="text-zinc-400">○ idle</span>'

    last_str = f" · last: {last_reason}" if last_reason else ""
    return (
        '<div class="rounded bg-zinc-900 border border-zinc-700 p-3 '
        'text-xs mono flex items-center justify-between">'
        f"  <div>{state_label}"
        f'    <span class="text-zinc-500 ml-3">{sampled} sampled · '
        f"{emitted} flagged{last_str}</span></div>"
        f"  {button}"
        "</div>"
    )


def _run_consistency_probe_sync(prompt: str, answer: str) -> None:
    """Fire-and-forget one probe pass; updates CONSISTENCY_STATUS counters.

    Called from /baseline inside a thread so the HTTP response doesn't block
    on the paraphrase re-ask (which hits the daemon for ~1-3s).
    """
    try:
        prober = _get_consistency_prober()
        result = prober.maybe_probe(prompt, answer)
    except Exception as exc:  # noqa: BLE001
        _log.warning("consistency: probe failed: %s", exc)
        with _CONSISTENCY_LOCK:
            CONSISTENCY_STATUS["last_reason"] = f"error: {exc}"
        return

    with _CONSISTENCY_LOCK:
        if result.sampled:
            CONSISTENCY_STATUS["sampled"] = int(CONSISTENCY_STATUS["sampled"]) + 1
        if result.emitted:
            CONSISTENCY_STATUS["emitted"] = int(CONSISTENCY_STATUS["emitted"]) + 1
            CONSISTENCY_STATUS["last_emitted_at"] = time.time()
        CONSISTENCY_STATUS["last_reason"] = result.reason


def _maybe_dispatch_consistency_probe(prompt: str, answer: str) -> None:
    """If the probe is enabled, schedule one probe asynchronously."""
    with _CONSISTENCY_LOCK:
        enabled = bool(CONSISTENCY_STATUS["enabled"])
    if not enabled or not prompt or not answer:
        return
    # Run off the request path so /baseline returns immediately.
    asyncio.create_task(
        asyncio.to_thread(_run_consistency_probe_sync, prompt, answer)
    )


# ── Ablation probe endpoints ─────────────────────────────────────────────


@app.post("/ablation/start", response_class=HTMLResponse)
async def ablation_start(
    sample_rate: int = Form(50),
    n_variants: int = Form(3),
    k_threshold: int = Form(2),
):
    """Enable the gate-bias ablation disagreement probe.

    The probe runs inline with /baseline — every Nth ambient prompt gets a
    paired plain/ablated completion over M paraphrase variants, and an
    ``AblationDisagreement`` event fires when ≥K of M variants disagree.

    Layers to ablate are resolved at start time from the daemon's current
    non-zero gate biases via ``/api/v1/splice/status`` — restart the probe
    after editing biases to re-pick the target set.
    """
    try:
        layers = get_non_zero_gate_bias_layers()
    except Exception as exc:  # noqa: BLE001
        _log.warning("ablation: layer discovery failed: %s", exc)
        layers = []

    with _ABLATION_LOCK:
        ABLATION_STATUS["enabled"] = bool(layers)
        ABLATION_STATUS["sample_rate"] = max(1, int(sample_rate))
        ABLATION_STATUS["n_variants"] = max(1, int(n_variants))
        ABLATION_STATUS["k_threshold"] = max(1, min(int(k_threshold), int(n_variants)))
        ABLATION_STATUS["ablate_layers"] = list(layers)
        if not layers:
            ABLATION_STATUS["last_reason"] = "no-active-spoke-layers"
    # Reset the singleton so the new knobs + layers take effect on the
    # next probe.
    global _ABLATION_PROBER
    _ABLATION_PROBER = None
    return HTMLResponse(_render_ablation_status_html())


@app.post("/ablation/stop", response_class=HTMLResponse)
async def ablation_stop():
    """Disable the ablation probe. In-flight probes still finish."""
    with _ABLATION_LOCK:
        ABLATION_STATUS["enabled"] = False
    return HTMLResponse(_render_ablation_status_html())


@app.get("/partial/ablation/status", response_class=HTMLResponse)
async def partial_ablation_status():
    return HTMLResponse(_render_ablation_status_html())


def _render_ablation_status_html() -> str:
    with _ABLATION_LOCK:
        s = dict(ABLATION_STATUS)
    enabled = bool(s["enabled"])
    rate = int(s["sample_rate"])
    m = int(s["n_variants"])
    k = int(s["k_threshold"])
    layers = list(s["ablate_layers"])
    sampled = int(s["sampled"])
    emitted = int(s["emitted"])
    last_reason = str(s.get("last_reason", ""))

    if enabled:
        button = (
            '<button class="px-3 py-1 rounded bg-rose-700 hover:bg-rose-600 '
            'text-rose-100 text-[11px] mono" hx-post="/ablation/stop" '
            'hx-target="#ablation-status" hx-swap="innerHTML">Stop probe</button>'
        )
        layer_str = ",".join(str(x) for x in layers) if layers else "—"
        state_label = (
            '<span class="text-cyan-300">● probing</span>'
            f'<span class="text-cyan-500 ml-2">1/{rate} · {k}-of-{m} · L=[{layer_str}]</span>'
        )
    else:
        button = (
            '<button class="px-3 py-1 rounded bg-cyan-700 hover:bg-cyan-600 '
            'text-cyan-100 text-[11px] mono" hx-post="/ablation/start" '
            'hx-target="#ablation-status" hx-swap="innerHTML" '
            f"hx-vals='{{\"sample_rate\": {rate}, "
            f'"n_variants": {m}, "k_threshold": {k}}}\'>Start probe</button>'
        )
        state_label = '<span class="text-zinc-400">○ idle</span>'

    last_str = f" · last: {last_reason}" if last_reason else ""
    return (
        '<div class="rounded bg-zinc-900 border border-zinc-700 p-3 '
        'text-xs mono flex items-center justify-between">'
        f"  <div>{state_label}"
        f'    <span class="text-zinc-500 ml-3">{sampled} sampled · '
        f"{emitted} flagged{last_str}</span></div>"
        f"  {button}"
        "</div>"
    )


def _run_ablation_probe_sync(prompt: str) -> None:
    """Fire-and-forget one ablation probe pass; updates ABLATION_STATUS counters.

    Called from /baseline inside a thread so the HTTP response doesn't block
    on the 2×M daemon calls this probe issues (~2-6s typical).
    """
    try:
        prober = _get_ablation_prober()
    except Exception as exc:  # noqa: BLE001
        _log.warning("ablation: factory failed: %s", exc)
        with _ABLATION_LOCK:
            ABLATION_STATUS["last_reason"] = f"factory-error: {exc}"
        return
    if prober is None:
        with _ABLATION_LOCK:
            ABLATION_STATUS["last_reason"] = "no-active-spoke-layers"
        return

    try:
        result = prober.maybe_probe(prompt)
    except Exception as exc:  # noqa: BLE001
        _log.warning("ablation: probe failed: %s", exc)
        with _ABLATION_LOCK:
            ABLATION_STATUS["last_reason"] = f"error: {exc}"
        return

    with _ABLATION_LOCK:
        if result.sampled:
            ABLATION_STATUS["sampled"] = int(ABLATION_STATUS["sampled"]) + 1
        if result.emitted:
            ABLATION_STATUS["emitted"] = int(ABLATION_STATUS["emitted"]) + 1
            ABLATION_STATUS["last_emitted_at"] = time.time()
        ABLATION_STATUS["last_reason"] = result.reason


def _maybe_dispatch_ablation_probe(prompt: str) -> None:
    """If the probe is enabled, schedule one ablation probe asynchronously."""
    with _ABLATION_LOCK:
        enabled = bool(ABLATION_STATUS["enabled"])
    if not enabled or not prompt:
        return
    asyncio.create_task(asyncio.to_thread(_run_ablation_probe_sync, prompt))


# ── Watchlist CRUD UI ────────────────────────────────────────────────────


@app.get("/partial/watchlist", response_class=HTMLResponse)
async def partial_watchlist():
    entries = WATCHLIST.list_all()
    rows = []
    for e in entries:
        status_colour = {
            "fixed": "emerald",
            "wrong": "rose",
            "mixed": "amber",
            "neither": "amber",
            "unknown": "slate",
        }.get(e.last_status, "slate")
        rows.append(
            f'<div class="flex items-center justify-between gap-2 '
            f'px-2 py-1 border-b border-slate-800 text-xs mono" data-id="{e.id}">'
            f'  <div class="flex items-center gap-2 min-w-0 flex-1">'
            f'    <span class="inline-block w-16 text-center px-1 rounded '
            f'bg-{status_colour}-900 text-{status_colour}-200">{e.last_status}</span>'
            f'    <span class="text-slate-300 truncate" title="{e.prompt}">{e.prompt}</span>'
            f'    <span class="text-slate-500">→ {e.expected}</span>'
            f'    <span class="text-slate-600"> · wrong={e.wrong}</span>'
            f"  </div>"
            f'  <div class="flex items-center gap-2 shrink-0">'
            f'    <span class="text-slate-600 text-[10px]">fails={e.consecutive_failures}</span>'
            f'    <button class="px-1.5 py-0.5 rounded bg-rose-900 hover:bg-rose-800 '
            f'text-rose-200 text-[10px]" hx-delete="/watchlist/{e.id}" '
            f'hx-target="#watchlist-body" hx-swap="innerHTML" '
            f'hx-confirm="Remove this watchlist entry?">×</button>'
            f"  </div>"
            "</div>"
        )
    if not rows:
        rows.append(
            '<div class="px-3 py-4 text-center text-xs text-slate-500 mono">'
            "watchlist empty — add a defect above to start monitoring</div>"
        )
    return HTMLResponse("\n".join(rows))


@app.post("/watchlist/add", response_class=HTMLResponse)
async def watchlist_add(
    prompt: str = Form(...),
    expected: str = Form(...),
    wrong: str = Form(...),
    category: str = Form(""),
):
    WATCHLIST.add(
        prompt=prompt.strip(),
        expected=expected.strip(),
        wrong=wrong.strip(),
        category=category.strip(),
    )
    return await partial_watchlist()


@app.delete("/watchlist/{entry_id}", response_class=HTMLResponse)
async def watchlist_remove(entry_id: str):
    WATCHLIST.remove(entry_id)
    return await partial_watchlist()


@app.post("/watchlist/triage", response_class=HTMLResponse)
async def watchlist_triage_open(
    prompt: str = Form(...),
    observed: str = Form(...),
):
    """Feature #1 entrypoint: user clicks 👎 on a daemon answer.

    Renders an inline form prefilled with the prompt + the observed answer
    (treated as the 'wrong' substring). User fills in what the answer
    should have been, clicks confirm, and we add it to the watchlist in
    one step. No copy-paste, no CLI.
    """
    safe_prompt = prompt[:2000]
    safe_observed = observed[:500]
    return HTMLResponse(
        '<div class="mt-2 rounded border border-rose-800 bg-rose-950/40 p-3 text-xs mono">'
        '  <form hx-post="/watchlist/triage/confirm" hx-target="this" '
        '        hx-swap="outerHTML" class="space-y-2">'
        f'    <input type="hidden" name="prompt" value="{_html_escape(safe_prompt)}" />'
        f'    <input type="hidden" name="wrong" value="{_html_escape(safe_observed)}" />'
        '    <div class="text-rose-300">'
        '      Flagged as wrong. What should the answer have been?'
        "    </div>"
        '    <input type="text" name="expected" required autofocus '
        '      placeholder="the correct answer (short substring)" '
        '      class="w-full rounded bg-zinc-950 border border-zinc-700 '
        'focus:border-emerald-600 focus:outline-none px-2 py-1" />'
        '    <div class="flex gap-2">'
        '      <button type="submit" '
        '        class="px-3 py-1 rounded bg-emerald-700 hover:bg-emerald-600 '
        'text-emerald-50 text-[11px]">Add to watchlist</button>'
        '      <button type="button" '
        '        class="px-3 py-1 rounded bg-zinc-800 hover:bg-zinc-700 '
        'text-zinc-300 text-[11px]" '
        '        onclick="this.closest(\'div.mt-2\').remove()">Cancel</button>'
        "    </div>"
        "  </form>"
        "</div>"
    )


@app.post("/watchlist/triage/confirm", response_class=HTMLResponse)
async def watchlist_triage_confirm(
    prompt: str = Form(...),
    wrong: str = Form(...),
    expected: str = Form(...),
):
    """User confirmed the correction. Add it to the watchlist."""
    entry = WATCHLIST.add(
        prompt=prompt.strip(),
        expected=expected.strip(),
        wrong=wrong.strip(),
        category="triage",
    )
    return HTMLResponse(
        '<div class="mt-2 rounded border border-emerald-800 bg-emerald-950/40 '
        'p-2 text-[11px] mono text-emerald-300">'
        f"  ✓ added to watchlist as <span class='text-emerald-100'>{entry.id[:8]}</span>"
        "  · the monitor will re-check it on the next sweep."
        "</div>"
    )


def _html_escape(s: str) -> str:
    """Minimal HTML escape for attribute values. Avoids pulling in a full
    templating layer for one-shot inline fragments."""
    return (
        s.replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# ── Router admin (train + status) ────────────────────────────────────────

# Simple state machine for router training. One train at a time; the button
# is disabled in the UI while state == "training".
ROUTER_STATUS: dict[str, Any] = {
    "state": "unknown",  # unknown | idle | training | ready | failed
    "message": "",
    "started_at": 0.0,
    "finished_at": 0.0,
    "n_defects": 0,
    "artifact_path": "",
}
_ROUTER_LOCK = threading.Lock()


def _refresh_router_status() -> None:
    """Inspect disk + cached singleton to initialize/refresh the admin state.

    Called from the status partial on every render so the card reflects
    reality even if the server just restarted.
    """
    from crispr_lm.policy.router import DEFAULT_CACHE_PATH

    with _ROUTER_LOCK:
        if ROUTER_STATUS["state"] == "training":
            return  # mid-train: leave status alone
        if DEFAULT_CACHE_PATH.exists():
            try:
                stat = DEFAULT_CACHE_PATH.stat()
                ROUTER_STATUS["state"] = "ready"
                ROUTER_STATUS["artifact_path"] = str(DEFAULT_CACHE_PATH)
                ROUTER_STATUS["message"] = (
                    f"{DEFAULT_CACHE_PATH.name} · {stat.st_size // 1024} KB"
                )
                ROUTER_STATUS.setdefault("finished_at", stat.st_mtime)
            except OSError as e:  # noqa: BLE001
                ROUTER_STATUS["state"] = "failed"
                ROUTER_STATUS["message"] = str(e)
        else:
            ROUTER_STATUS["state"] = "idle"
            ROUTER_STATUS["message"] = "no router artifact on disk"


def _render_router_status_html() -> str:
    _refresh_router_status()
    with _ROUTER_LOCK:
        s = dict(ROUTER_STATUS)

    state = s["state"]
    if state == "training":
        elapsed = int(time.time() - s["started_at"])
        return (
            '<div class="rounded bg-amber-900/30 border border-amber-700 '
            'p-3 text-xs mono flex items-center justify-between" '
            'hx-get="/partial/router/status" hx-trigger="every 2s" '
            'hx-swap="outerHTML">'
            '  <div><span class="text-amber-200">● training router</span> '
            f'    <span class="text-amber-400">({elapsed}s elapsed)</span></div>'
            '  <div class="text-amber-500">{}</div>'.format(s["message"])
            + "</div>"
        )
    if state == "ready":
        return (
            '<div class="rounded bg-emerald-900/30 border border-emerald-800 '
            'p-3 text-xs mono flex items-center justify-between">'
            '  <div><span class="text-emerald-200">● router loaded</span> '
            f'    <span class="text-emerald-400">{s["message"]}</span></div>'
            '  <button class="px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 '
            'text-zinc-300 text-[10px]" hx-post="/train/router" '
            'hx-target="#router-status" hx-swap="innerHTML">Retrain</button>'
            "</div>"
        )
    if state == "failed":
        return (
            '<div class="rounded bg-rose-900/30 border border-rose-700 '
            'p-3 text-xs mono flex items-center justify-between">'
            f'  <div><span class="text-rose-200">● router failed</span> '
            f'    <span class="text-rose-400">{s["message"]}</span></div>'
            '  <button class="px-2 py-0.5 rounded bg-rose-800 hover:bg-rose-700 '
            'text-rose-100 text-[10px]" hx-post="/train/router" '
            'hx-target="#router-status" hx-swap="innerHTML">Retry</button>'
            "</div>"
        )
    # idle
    return (
        '<div class="rounded bg-zinc-900 border border-zinc-700 '
        'p-3 text-xs mono flex items-center justify-between">'
        '  <div><span class="text-zinc-400">○ router not trained</span> '
        '    <span class="text-zinc-500">G1 falls back to Tier-B '
        "confidence only</span></div>"
        '  <button class="px-2 py-0.5 rounded bg-indigo-700 hover:bg-indigo-600 '
        'text-indigo-100 text-[10px]" hx-post="/train/router" '
        'hx-target="#router-status" hx-swap="innerHTML">Train router</button>'
        "</div>"
    )


@app.get("/partial/router/status", response_class=HTMLResponse)
async def partial_router_status():
    """Live router-status card. Polls itself every 2s while training."""
    return HTMLResponse(_render_router_status_html())


@app.post("/train/router", response_class=HTMLResponse)
async def train_router():
    """Kick off MiniLM router training in a background thread.

    Matches the EXP-034b recipe: MiniLM-L6-v2 embeddings +
    LogisticRegression over the 50-defect library in
    studies/exp033_classifier_scale/defect_library.json. Takes ~5-30s
    depending on GPU. The card re-renders itself every 2s while training
    and lands on 'ready' or 'failed' when done.
    """
    with _ROUTER_LOCK:
        if ROUTER_STATUS["state"] == "training":
            return HTMLResponse(_render_router_status_html())
        ROUTER_STATUS.update({
            "state": "training",
            "message": "loading MiniLM + fitting classifier…",
            "started_at": time.time(),
            "finished_at": 0.0,
        })

    def _worker() -> None:
        from crispr_lm.policy.router import (
            DEFAULT_CACHE_PATH,
            MiniLMRouter,
            set_cached_router,
        )

        try:
            router = MiniLMRouter.fit_from_library()
            router.save(DEFAULT_CACHE_PATH)
            # Install in-process so the next autonomous run uses it
            # without a server restart.
            set_cached_router(router)
            with _ROUTER_LOCK:
                ROUTER_STATUS.update({
                    "state": "ready",
                    "message": (
                        f"fitted on {len(router.library)} defects · "
                        f"saved to {DEFAULT_CACHE_PATH.name}"
                    ),
                    "n_defects": len(router.library),
                    "artifact_path": str(DEFAULT_CACHE_PATH),
                    "finished_at": time.time(),
                })
        except Exception as exc:  # noqa: BLE001
            _log.exception("router training failed")
            with _ROUTER_LOCK:
                ROUTER_STATUS.update({
                    "state": "failed",
                    "message": f"{type(exc).__name__}: {exc}",
                    "finished_at": time.time(),
                })

    asyncio.create_task(asyncio.to_thread(_worker))
    return HTMLResponse(_render_router_status_html())


# ── Autonomous run launcher ──────────────────────────────────────────────


@app.post("/run/autonomous", response_class=HTMLResponse)
async def launch_autonomous_run(
    request: Request,
    prompt: str = Form(...),
    expected: str = Form(...),
    wrong: str = Form(...),
    mode: str = Form("policy"),
    gate_bias: float = Form(1.0),
    seed: int = Form(42),
):
    """Kick off fix_autonomous in a background thread.

    Returns a tiny "launched" fragment immediately — the run's progress
    shows up in the pinned run-progress card and the live timeline as
    events arrive over SSE. The user never leaves the page.
    """
    from crispr_lm.events import StepContext
    from crispr_lm.pipeline import fix_autonomous as _fix_autonomous
    from crispr_lm.policy import load_policy

    prompt = prompt.strip()
    expected = expected.strip()
    wrong = wrong.strip()

    # Pre-create the StepContext so we have the run_id to return to the
    # browser before the worker thread starts. The context is registered
    # in ACTIVE_RUNS so /runs/<id>/abort can find it.
    ctx = StepContext(
        bus=EVENT_BUS,
        mode=mode if mode in ("manual", "policy", "observe") else "policy",
        policy=load_policy(),
        on_halt=_wait_for_approval,
    )
    _register_active_run(ctx)

    def _worker() -> None:
        try:
            _fix_autonomous(
                prompt=prompt,
                expected=expected,
                wrong=wrong,
                gate_bias=gate_bias,
                seed=seed,
                ctx=ctx,
                trigger="human",
            )
        except Exception as exc:  # noqa: BLE001
            # fix_autonomous already emits RunAborted on exception; the
            # timeline surfaces the reason. Log as well so server operators
            # see the tail even if the UI is closed.
            _log.exception("autonomous run %s failed: %s", ctx.run_id, exc)
        finally:
            _unregister_active_run(ctx.run_id)

    # asyncio.to_thread returns immediately from this handler; the worker
    # thread carries on. Keep a reference so the task isn't GC'd.
    asyncio.create_task(asyncio.to_thread(_worker))

    run_id = ctx.run_id
    # Inline launched fragment — minimal because the run-progress card
    # (above the timeline) will populate on the first emitted event.
    html = (
        '<div class="rounded bg-indigo-900/30 border border-indigo-700 '
        'p-3 text-xs mono">'
        f'<span class="text-indigo-200">▶ launched run </span>'
        f'<span class="text-white">{run_id}</span>'
        f'<span class="text-indigo-300"> · mode={ctx.mode} · watch '
        "the Timeline below for live events. Loads HF in-process — "
        "daemon will briefly cycle.</span>"
        "</div>"
    )
    return HTMLResponse(html)


@app.get("/approvals", response_class=JSONResponse)
async def list_approvals():
    """List currently pending approvals (for the GUI's pending-edits card)."""
    with _PENDING_LOCK:
        out = []
        for seq, entry in PENDING_APPROVALS.items():
            out.append({
                "seq": seq,
                "gate": entry.get("gate", ""),
                "preview": entry.get("preview", {}),
            })
    return {"pending": out, "count": len(out)}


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
        mean_prob = resp.get("mean_prob")
        result = {
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
            "thinking_mode": thinking_mode,
            "thinking": thinking,
            "final": final,
            "elapsed_ms": resp.get("elapsed_ms"),
            "tokens_used": resp.get("tokens_used"),
            "mean_prob": mean_prob,
            # Feature #2: flag daemon self-confidence below threshold as a
            # candidate hallucination. Visible badge in the template; the
            # user then decides whether to flag and add to the watchlist.
            "low_confidence": (
                mean_prob is not None and mean_prob < LOW_CONFIDENCE_THRESHOLD
            ),
            "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
            "classification": _classify(final, expected, wrong),
        }
        # Feature #3: self-consistency probe. Dispatched fire-and-forget
        # so the baseline response returns immediately; the probe
        # independently emits InconsistencyDetected to the timeline.
        _maybe_dispatch_consistency_probe(prompt, final)
        # Feature #4: gate-bias ablation disagreement probe. Also
        # fire-and-forget; emits AblationDisagreement when ≥K of M
        # paraphrase variants show different answers with spokes on vs
        # gate-biases zeroed.
        _maybe_dispatch_ablation_probe(prompt)
    except Exception as exc:
        error = str(exc)
    return templates.TemplateResponse(
        request,
        "_baseline_result.html",
        {"result": result, "error": error},
    )
