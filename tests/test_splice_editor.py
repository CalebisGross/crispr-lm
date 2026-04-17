"""Tests for SPLICE editor: checkpoint parsing and SpliceEditor client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from crispr_lm.splice.editor import SpliceEditor, SpokeCheckpoint, SpokeLayerStatus, read_checkpoint

# ---------------------------------------------------------------------------
# SpokeLayerStatus tests
# ---------------------------------------------------------------------------


class TestSpokeLayerStatus:
    def test_active_pct(self):
        s = SpokeLayerStatus(layer=0, gate_bias=-2.0, sigmoid=0.12)
        assert abs(s.active_pct - 12.0) < 0.01

    def test_fully_active(self):
        s = SpokeLayerStatus(layer=34, gate_bias=10.0, sigmoid=0.99995)
        assert s.active_pct > 99.0

    def test_fully_disabled(self):
        s = SpokeLayerStatus(layer=0, gate_bias=-10.0, sigmoid=0.00005)
        assert s.active_pct < 0.01


# ---------------------------------------------------------------------------
# SpliceEditor tests (mocked HTTP)
# ---------------------------------------------------------------------------


class TestSpliceEditor:
    def setup_method(self):
        self.editor = SpliceEditor("http://localhost:8080")

    @patch.object(SpliceEditor, "get_status")
    def test_disable_all_spokes(self, mock_status):
        mock_status.return_value = {
            0: SpokeLayerStatus(0, -2.0, 0.12),
            1: SpokeLayerStatus(1, -1.0, 0.27),
        }
        with patch.object(self.editor, "push_gate_biases") as mock_push:
            mock_push.return_value = {"status": "ok", "applied": 2}
            result = self.editor.disable_all_spokes()
            mock_push.assert_called_once_with({0: -10.0, 1: -10.0})
            assert result["applied"] == 2

    @patch.object(SpliceEditor, "get_status")
    def test_restore_gate_biases(self, mock_status):
        saved = {
            0: SpokeLayerStatus(0, -2.0, 0.12),
            17: SpokeLayerStatus(17, 0.04, 0.51),
        }
        with patch.object(self.editor, "push_gate_biases") as mock_push:
            mock_push.return_value = {"status": "ok", "applied": 2}
            self.editor.restore_gate_biases(saved)
            mock_push.assert_called_once_with({0: -2.0, 17: 0.04})


# ---------------------------------------------------------------------------
# F32 tensor push tests (mocked HTTP)
# ---------------------------------------------------------------------------


class TestPushTensorF32:
    def setup_method(self):
        self.editor = SpliceEditor("http://localhost:9999")

    def test_numpy_array_payload_is_f32(self):
        import base64

        import numpy as np

        arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        with patch.object(self.editor.session, "post") as mock_post:
            mock_post.return_value.json.return_value = {
                "status": "ok",
                "nelem": 4,
                "dtype": "f32",
                "elapsed_us": 123,
            }
            mock_post.return_value.raise_for_status = lambda: None
            self.editor.push_tensor_f32("blk.5.spoke.norm.weight", arr)

            args, kwargs = mock_post.call_args
            assert args[0].endswith("/api/v1/splice/tensor")
            payload = kwargs["json"]
            assert payload["name"] == "blk.5.spoke.norm.weight"
            assert payload["dtype"] == "f32"
            decoded = base64.b64decode(payload["data"])
            assert decoded == arr.tobytes()

    def test_non_f32_array_is_cast(self):
        import base64

        import numpy as np

        arr_f64 = np.array([1.0, 2.0], dtype=np.float64)
        with patch.object(self.editor.session, "post") as mock_post:
            mock_post.return_value.json.return_value = {"status": "ok"}
            mock_post.return_value.raise_for_status = lambda: None
            self.editor.push_tensor_f32("blk.0.spoke.norm.weight", arr_f64)
            payload = mock_post.call_args.kwargs["json"]
            decoded = base64.b64decode(payload["data"])
            assert len(decoded) == 8  # 2 floats x 4 bytes
            recovered = np.frombuffer(decoded, dtype=np.float32)
            np.testing.assert_allclose(recovered, [1.0, 2.0])

    def test_bytes_passthrough(self):
        import base64

        import numpy as np

        raw = np.array([7.5, 8.25], dtype=np.float32).tobytes()
        with patch.object(self.editor.session, "post") as mock_post:
            mock_post.return_value.json.return_value = {"status": "ok"}
            mock_post.return_value.raise_for_status = lambda: None
            self.editor.push_tensor_f32("blk.1.spoke.gate_bias", raw)
            payload = mock_post.call_args.kwargs["json"]
            assert base64.b64decode(payload["data"]) == raw

    def test_rejects_misaligned_bytes(self):
        with pytest.raises(ValueError, match="multiple of 4"):
            self.editor.push_tensor_f32("blk.0.spoke.norm.weight", b"\x00\x01\x02")


class TestPushSpokeWeightsF32:
    def setup_method(self):
        self.editor = SpliceEditor("http://localhost:9999")

    def test_pushes_only_provided_tensors(self):
        import numpy as np

        w_up = np.zeros((8, 4), dtype=np.float32)
        w_down = np.zeros((4, 8), dtype=np.float32)
        norm = np.ones(8, dtype=np.float32)
        with patch.object(self.editor, "push_tensor_f32") as mock_push:
            mock_push.return_value = {"status": "ok"}
            results = self.editor.push_spoke_weights_f32(
                layer=3, w_up=w_up, w_down=w_down, norm=norm
            )
        assert len(results) == 3
        names = [call.args[0] for call in mock_push.call_args_list]
        assert names == [
            "blk.3.spoke.w_up_fused.weight",
            "blk.3.spoke.w_down_fused.weight",
            "blk.3.spoke.norm.weight",
        ]

    def test_gate_bias_sent_as_length1_array(self):
        import numpy as np

        with patch.object(self.editor, "push_tensor_f32") as mock_push:
            mock_push.return_value = {"status": "ok"}
            self.editor.push_spoke_weights_f32(layer=7, gate_bias=1.5)
        assert mock_push.call_count == 1
        name, payload = mock_push.call_args.args
        assert name == "blk.7.spoke.gate_bias"
        assert isinstance(payload, np.ndarray)
        assert payload.shape == (1,)
        assert payload.dtype == np.float32
        assert payload[0] == 1.5

    def test_skips_none_tensors(self):
        with patch.object(self.editor, "push_tensor_f32") as mock_push:
            mock_push.return_value = {"status": "ok"}
            results = self.editor.push_spoke_weights_f32(layer=0)
        assert results == []
        mock_push.assert_not_called()


# ---------------------------------------------------------------------------
# Checkpoint parsing tests
# ---------------------------------------------------------------------------

CHECKPOINT_PATH = Path.home() / "Projects/mem/checkpoints/exp31_gemma4_fixed/best_spokes.pt"


@pytest.mark.skipif(
    not CHECKPOINT_PATH.exists(),
    reason="spoke checkpoint not available",
)
class TestReadCheckpoint:
    def test_loads_gate_biases(self):
        cp = read_checkpoint(CHECKPOINT_PATH)
        assert isinstance(cp, SpokeCheckpoint)
        assert cp.n_layers > 0
        assert len(cp.gate_biases) == cp.n_layers

    def test_gate_bias_values_reasonable(self):
        cp = read_checkpoint(CHECKPOINT_PATH)
        for layer, bias in cp.gate_biases.items():
            assert isinstance(layer, int)
            assert isinstance(bias, float)
            # Gate biases should be in a reasonable range
            assert -10.0 < bias < 10.0, f"layer {layer} gate_bias={bias} out of range"

    def test_config_fields(self):
        cp = read_checkpoint(CHECKPOINT_PATH)
        assert cp.n_spokes >= 1
        assert cp.spoke_rank >= 1

    def test_linear_ramp_pattern(self):
        """Gate biases should roughly increase from layer 0 to last layer."""
        cp = read_checkpoint(CHECKPOINT_PATH)
        if cp.n_layers < 5:
            pytest.skip("too few layers")
        first_few = [cp.gate_biases[i] for i in range(3)]
        last_few = [cp.gate_biases[cp.n_layers - 1 - i] for i in range(3)]
        # First layers should have lower (more negative) biases than last layers
        assert sum(first_few) / 3 < sum(last_few) / 3
