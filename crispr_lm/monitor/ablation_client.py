"""HTTP adapter for :class:`AblateClientProto`.

Wraps the mnemonic daemon's ``/api/v1/complete`` endpoint — including the
new ``ablate_layers`` field that landed in mnemonic PR #432 — so
:class:`~crispr_lm.monitor.AblationProber` can drive live pairs against
a running daemon.

Separate from :mod:`crispr_lm.self_correct.daemon_tools` on purpose:
that module is the library of one-shot helpers; this is the specific
client shape the prober's :class:`~crispr_lm.monitor.AblateClientProto`
requires (``is_ready`` + ``complete`` + ``complete_ablated``). Kept
narrow and injectable so tests never import ``requests``.
"""

from __future__ import annotations

import requests

from crispr_lm.monitor.ablation_prober import AblateResponse

DEFAULT_DAEMON = "http://localhost:9999"
DEFAULT_TIMEOUT = 60


class MnemonicAblateClient:
    """Concrete :class:`AblateClientProto` hitting a mnemonic daemon over HTTP.

    Parameters
    ----------
    daemon_url
        Base URL of the daemon (no trailing slash). Defaults to the
        standard local bind ``http://localhost:9999``.
    timeout
        Per-request timeout in seconds. Default 60; ablate calls are
        typically comparable in latency to plain ``/complete`` since the
        envelope runs inside the existing backend mutex.
    """

    def __init__(
        self,
        daemon_url: str = DEFAULT_DAEMON,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        self.daemon_url = daemon_url.rstrip("/")
        self.timeout = timeout

    def is_ready(self) -> bool:
        """Return True iff the daemon reports a loaded LLM.

        Uses ``/api/v1/health`` which reports ``llm_available`` directly.
        Any network failure is treated as not-ready — the caller's
        ``maybe_probe`` loop degrades gracefully with a "daemon-not-ready"
        reason rather than propagating the exception.
        """
        try:
            r = requests.get(f"{self.daemon_url}/api/v1/health", timeout=self.timeout)
            r.raise_for_status()
            payload = r.json()
        except (requests.RequestException, ValueError):
            return False
        return bool(payload.get("llm_available"))

    def complete(self, prompt: str, system: str = "", max_tokens: int = 400) -> str:
        """Plain ``/complete`` (spokes active). Returns the content string."""
        resp = requests.post(
            f"{self.daemon_url}/api/v1/complete",
            json={
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": 0.0,
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return str(resp.json().get("content", ""))

    def complete_ablated(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 400,
        ablate_layers: list[int] | None = None,
    ) -> AblateResponse:
        """Ablate-flagged ``/complete``.

        The daemon zeroes ``ablate_layers`` for the duration of this call
        and restores them afterwards (see mnemonic ``internal/llm/ablate.go``).
        Returns the content + echoed ``ablated_layers`` in an
        :class:`AblateResponse`.
        """
        if not ablate_layers:
            raise ValueError("complete_ablated requires a non-empty ablate_layers list")
        resp = requests.post(
            f"{self.daemon_url}/api/v1/complete",
            json={
                "prompt": prompt,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "ablate_layers": list(ablate_layers),
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        return AblateResponse(
            content=str(body.get("content", "")),
            ablated_layers=[int(x) for x in body.get("ablated_layers") or []],
        )


def get_non_zero_gate_bias_layers(daemon_url: str = DEFAULT_DAEMON) -> list[int]:
    """Query ``/api/v1/splice/status`` and return the layers with non-zero bias.

    The mnemonic ablate flag doesn't auto-detect "all active layers" — the
    caller is responsible for supplying the list. This helper centralizes
    the enumeration against the running daemon's spoke stack so the pilot
    + future :class:`AblationProber` factory stay in sync with whatever
    model is loaded.
    """
    r = requests.get(f"{daemon_url}/api/v1/splice/status", timeout=DEFAULT_TIMEOUT)
    r.raise_for_status()
    status = r.json()
    layers = status.get("layers", {})
    nonzero: list[int] = []
    for key, layer_info in layers.items():
        bias = float(layer_info.get("gate_bias", 0.0))
        if bias != 0.0:
            nonzero.append(int(key))
    return sorted(nonzero)
