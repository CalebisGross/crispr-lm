"""SPLICE FastAPI app — v0.1: daemon status + gate-bias overview.

Mounts at ``/``. Templates live in ``splice/templates``; static assets are
delivered via CDN (Tailwind, HTMX) so there is no build pipeline.

Each route is intentionally thin — backend logic lives in
``crispr_lm/`` (daemon_tools, pipeline, diagnosis). Routes compose those
primitives and render Jinja fragments. HTMX does the partial swaps.
"""

from __future__ import annotations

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

HERE = Path(__file__).parent
TEMPLATE_DIR = HERE / "templates"
STATIC_DIR = HERE / "static"

app = FastAPI(title="SPLICE", version="0.1.0")

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

templates = Jinja2Templates(directory=str(TEMPLATE_DIR))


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


@app.post("/baseline", response_class=HTMLResponse)
async def baseline_probe(
    request: Request,
    prompt: str = Form(...),
    expected: str = Form(""),
    wrong: str = Form(""),
):
    """Probe the deployed daemon for a baseline answer to the given defect."""
    prompt = prompt.strip()
    expected = expected.strip()
    wrong = wrong.strip()
    error = None
    result = None
    try:
        resp = complete(prompt, system=SYSTEM_THINK, max_tokens=800)
        thinking, final = _split_thinking(resp.get("content", ""))
        result = {
            "prompt": prompt,
            "expected": expected,
            "wrong": wrong,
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
