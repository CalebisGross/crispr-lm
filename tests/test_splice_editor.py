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
