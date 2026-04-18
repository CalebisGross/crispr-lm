"""Thin wrappers over the mnemonic daemon's HTTP surface.

Two classes of calls:
  - ``/api/v1/complete`` for raw generation
  - ``/api/v1/splice/*`` for runtime gate-bias manipulation
  - ``/mcp`` JSON-RPC for memory tools (recall, remember, amend, ...)

Each function is a pure wrapper — no retries, no caching. Callers compose.
"""

from __future__ import annotations

import json
from typing import Any

import requests

DEFAULT_DAEMON = "http://localhost:9999"
DEFAULT_TIMEOUT = 60


def complete(
    prompt: str,
    *,
    system: str = "",
    max_tokens: int = 400,
    temperature: float = 0.0,
    daemon_url: str = DEFAULT_DAEMON,
) -> dict:
    """Raw completion endpoint. Returns the full response dict (content, elapsed_ms, ...).

    Defaults to ``temperature=0`` so baselines are as deterministic as the
    daemon allows — consistent with the Daemon class in pipeline.py. Without
    this, cold-daemon restarts produce different answers for the same prompt
    and SPLICE baselines become noise.
    """
    resp = requests.post(
        f"{daemon_url}/api/v1/complete",
        json={
            "prompt": prompt,
            "system": system,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def get_gate_biases(daemon_url: str = DEFAULT_DAEMON) -> dict[int, float]:
    """Read the full 35-layer gate-bias vector."""
    resp = requests.get(f"{daemon_url}/api/v1/splice/status", timeout=DEFAULT_TIMEOUT)
    resp.raise_for_status()
    status = resp.json()
    return {int(k): float(v["gate_bias"]) for k, v in status["layers"].items()}


def set_gate_biases(
    biases: dict[int, float],
    *,
    daemon_url: str = DEFAULT_DAEMON,
) -> dict:
    """Push a partial or full gate-bias map. Unlisted layers keep their current bias."""
    payload = {"gate_biases": {str(k): float(v) for k, v in biases.items()}}
    resp = requests.post(
        f"{daemon_url}/api/v1/splice/edit",
        json=payload,
        timeout=DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


def mcp_call(
    tool: str,
    arguments: dict,
    *,
    daemon_url: str = DEFAULT_DAEMON,
    timeout: int = DEFAULT_TIMEOUT,
) -> Any:
    """Invoke an MCP tool via the daemon's JSON-RPC endpoint.

    Returns the parsed ``result.content[0].text`` (JSON-decoded if possible,
    raw string otherwise). MCP tools on mnemonic return a single text block
    that is usually a JSON document — we try to decode it transparently.
    """
    resp = requests.post(
        f"{daemon_url}/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    envelope = resp.json()
    if "error" in envelope:
        raise RuntimeError(f"MCP error from {tool}: {envelope['error']}")
    blocks = envelope.get("result", {}).get("content", [])
    if not blocks:
        return None
    text = blocks[0].get("text", "")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def recall(
    query: str,
    *,
    limit: int = 5,
    project: str | None = None,
    min_salience: float | None = None,
    include_abstractions: bool = False,
    include_patterns: bool = False,
    daemon_url: str = DEFAULT_DAEMON,
) -> dict:
    """Retrieve relevant memories. Returns the full structured payload."""
    args: dict[str, Any] = {
        "query": query,
        "limit": limit,
        "format": "json",
        "include_abstractions": include_abstractions,
        "include_patterns": include_patterns,
    }
    if project is not None:
        args["project"] = project
    if min_salience is not None:
        args["min_salience"] = min_salience
    result = mcp_call("recall", args, daemon_url=daemon_url)
    return result if isinstance(result, dict) else {"raw": result}


def remember(
    text: str,
    *,
    type: str = "general",  # noqa: A002
    project: str | None = None,
    daemon_url: str = DEFAULT_DAEMON,
) -> Any:
    """Store a memory."""
    args: dict[str, Any] = {"text": text, "type": type}
    if project is not None:
        args["project"] = project
    return mcp_call("remember", args, daemon_url=daemon_url)
