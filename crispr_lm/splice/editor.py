"""SPLICE Editor: HTTP client for hot-swapping spoke tensors in mnemonic.

Connects to the mnemonic daemon's SPLICE API endpoints to read and modify
spoke gate biases and weight tensors in the running model.

Usage:
    editor = SpliceEditor("http://localhost:8080")
    status = editor.get_status()
    editor.push_gate_biases({17: -10.0})  # disable layer 17 spoke
    editor.push_gate_biases({17: 0.04})   # restore
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


@dataclass
class SpokeLayerStatus:
    """Status of a single spoke layer."""

    layer: int
    gate_bias: float
    sigmoid: float

    @property
    def active_pct(self) -> float:
        """Percentage of spoke influence (0-100)."""
        return self.sigmoid * 100


@dataclass
class SpokeCheckpoint:
    """Parsed spoke checkpoint from a PyTorch .pt file."""

    config: dict[str, Any]
    gate_biases: dict[int, float]
    n_layers: int
    n_spokes: int
    spoke_rank: int


class SpliceEditor:
    """HTTP client for SPLICE spoke editing on a running mnemonic daemon."""

    def __init__(self, daemon_url: str, token: str | None = None):
        self.base_url = daemon_url.rstrip("/")
        self.session = requests.Session()
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def get_status(self) -> dict[int, SpokeLayerStatus]:
        """Read current gate bias values for all spoke layers.

        Returns dict mapping layer index to SpokeLayerStatus.
        """
        resp = self.session.get(f"{self.base_url}/api/v1/splice/status")
        resp.raise_for_status()
        data = resp.json()

        layers = {}
        for layer_str, info in data.get("layers", {}).items():
            layer = int(layer_str)
            layers[layer] = SpokeLayerStatus(
                layer=layer,
                gate_bias=info["gate_bias"],
                sigmoid=info["sigmoid"],
            )
        return layers

    def push_gate_biases(self, biases: dict[int, float]) -> dict[str, Any]:
        """Set gate biases for specified layers.

        Parameters
        ----------
        biases : dict[int, float]
            Mapping of layer index to new gate_bias value.
            sigmoid(-10) ~ 0% active, sigmoid(+10) ~ 100% active.

        Returns
        -------
        dict with 'applied' count and 'elapsed_us'.
        """
        payload = {"gate_biases": {str(k): v for k, v in biases.items()}}
        resp = self.session.post(
            f"{self.base_url}/api/v1/splice/edit",
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    def disable_all_spokes(self) -> dict[str, Any]:
        """Disable all spoke layers by setting gate biases to -10."""
        status = self.get_status()
        biases = {layer: -10.0 for layer in status}
        return self.push_gate_biases(biases)

    def restore_gate_biases(self, saved: dict[int, SpokeLayerStatus]) -> dict[str, Any]:
        """Restore gate biases from a previously saved status."""
        biases = {layer: s.gate_bias for layer, s in saved.items()}
        return self.push_gate_biases(biases)

    def push_tensor(self, name: str, data: bytes) -> dict[str, Any]:
        """Set a spoke tensor by name.

        Parameters
        ----------
        name : str
            GGUF tensor name, e.g. "blk.5.spoke.w_up_fused.weight".
        data : bytes
            Raw tensor bytes matching the tensor's type and shape.

        Returns
        -------
        dict with 'name', 'bytes', and 'elapsed_us'.
        """
        import base64

        payload = {"name": name, "data": base64.b64encode(data).decode("ascii")}
        resp = self.session.post(
            f"{self.base_url}/api/v1/splice/tensor",
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    def push_tensor_f32(self, name: str, floats: Any) -> dict[str, Any]:
        """Set a spoke tensor by name, pushing F32 data that the daemon
        auto-quantizes to the tensor's native type (F16, RQ4, etc.).

        This is the fast path for deploying trained spokes: no GGUF rebuild,
        no model swap — push each tensor in ~12ms.

        Parameters
        ----------
        name : str
            GGUF tensor name, e.g. "blk.5.spoke.w_up_fused.weight".
        floats : array-like
            F32 values in the tensor's storage layout (row-major). Accepts
            a numpy array, torch tensor, or bytes of little-endian F32.

        Returns
        -------
        dict with 'name', 'nelem', 'dtype', and 'elapsed_us'.
        """
        import base64

        import numpy as np

        if isinstance(floats, bytes):
            data = floats
        else:
            arr = np.ascontiguousarray(floats, dtype=np.float32)
            data = arr.tobytes()

        if len(data) % 4 != 0:
            raise ValueError(f"f32 payload must be a multiple of 4 bytes, got {len(data)}")

        payload = {
            "name": name,
            "data": base64.b64encode(data).decode("ascii"),
            "dtype": "f32",
        }
        resp = self.session.post(
            f"{self.base_url}/api/v1/splice/tensor",
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    def push_spoke_weights_f32(
        self,
        layer: int,
        w_up: Any = None,
        w_down: Any = None,
        norm: Any = None,
        gate_bias: float | None = None,
    ) -> list[dict[str, Any]]:
        """Push F32 spoke tensors for a single layer, auto-quantized by the daemon.

        Parameters
        ----------
        layer : int
            Layer index.
        w_up, w_down, norm : array-like, optional
            F32 tensors in storage layout. Shapes:
            - w_up_fused: [d_model, fused_rank]
            - w_down_fused: [fused_rank, d_model]
            - norm: [d_model]
        gate_bias : float, optional
            Scalar gate bias (pre-sigmoid). Pushed via the tensor endpoint
            as a length-1 F32 array.

        Returns
        -------
        list of per-tensor response dicts.
        """
        import numpy as np

        results = []
        tensors: list[tuple[str, Any]] = []
        if w_up is not None:
            tensors.append((f"blk.{layer}.spoke.w_up_fused.weight", w_up))
        if w_down is not None:
            tensors.append((f"blk.{layer}.spoke.w_down_fused.weight", w_down))
        if norm is not None:
            tensors.append((f"blk.{layer}.spoke.norm.weight", norm))
        if gate_bias is not None:
            tensors.append(
                (f"blk.{layer}.spoke.gate_bias", np.array([gate_bias], dtype=np.float32))
            )

        for name, data in tensors:
            results.append(self.push_tensor_f32(name, data))
        return results

    def push_spoke_weights(
        self,
        layer: int,
        w_up: bytes | None = None,
        w_down: bytes | None = None,
        norm: bytes | None = None,
    ) -> list[dict[str, Any]]:
        """Push spoke weight tensors for a specific layer.

        Parameters
        ----------
        layer : int
            Layer index (0-34 for Gemma 4).
        w_up : bytes, optional
            Raw bytes for blk.{layer}.spoke.w_up_fused.weight.
        w_down : bytes, optional
            Raw bytes for blk.{layer}.spoke.w_down_fused.weight.
        norm : bytes, optional
            Raw bytes for blk.{layer}.spoke.norm.weight.

        Returns
        -------
        list of dicts with results for each tensor pushed.
        """
        results = []
        tensors = {
            f"blk.{layer}.spoke.w_up_fused.weight": w_up,
            f"blk.{layer}.spoke.w_down_fused.weight": w_down,
            f"blk.{layer}.spoke.norm.weight": norm,
        }
        for name, raw in tensors.items():
            if raw is not None:
                results.append(self.push_tensor(name, raw))
        return results

    def print_status(self) -> None:
        """Print a formatted table of spoke layer status."""
        status = self.get_status()
        print(f"{'Layer':>5}  {'gate_bias':>10}  {'sigmoid':>8}  {'bar'}")
        print("-" * 50)
        for layer in sorted(status):
            s = status[layer]
            bar_len = int(s.sigmoid * 30)
            bar = "#" * bar_len + "." * (30 - bar_len)
            print(f"{s.layer:5d}  {s.gate_bias:10.4f}  {s.sigmoid:8.3f}  {bar}")


def read_checkpoint(path: str | Path) -> SpokeCheckpoint:
    """Load a PyTorch spoke checkpoint and extract gate biases.

    Parameters
    ----------
    path : str or Path
        Path to a .pt file with spoke_config and spoke_state_dict.

    Returns
    -------
    SpokeCheckpoint with config and gate biases extracted.
    """
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)

    config = data.get("spoke_config", {})
    state = data.get("spoke_state_dict", {})

    n_spokes = config.get("num_spokes", 4)
    spoke_rank = config.get("spoke_rank", 64)

    # Extract gate biases: keys are "{layer_idx}.gate_bias"
    gate_biases = {}
    max_layer = -1
    for key, tensor in state.items():
        if key.endswith(".gate_bias"):
            layer = int(key.split(".")[0])
            gate_biases[layer] = tensor.item()
            max_layer = max(max_layer, layer)

    n_layers = max_layer + 1 if max_layer >= 0 else 0

    return SpokeCheckpoint(
        config=config,
        gate_biases=gate_biases,
        n_layers=n_layers,
        n_spokes=n_spokes,
        spoke_rank=spoke_rank,
    )
