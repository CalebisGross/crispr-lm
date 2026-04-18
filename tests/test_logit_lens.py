"""Tests for crispr_lm.diagnosis.logit_lens.

The heavy path (actual model forward + hook capture) is exercised only under
a GPU+model fixture to avoid bloating CI. Unit tests cover:
- find_commitment_layers rise detection on synthetic trajectories
- format_trajectory rendering
- _first_token_id boundary behavior
- logit_lens end-to-end on a tiny GPT-2 model (CPU-fine, small download)
"""

from __future__ import annotations

import pytest

from crispr_lm.diagnosis.logit_lens import (
    LogitLensResult,
    _first_token_id,
    find_commitment_layers,
    format_trajectory,
)


def _synthetic_result(
    n_layers: int,
    p_correct: list[float],
    p_wrong: list[float],
    correct: str = " 12",
    wrong: str = " one",
) -> LogitLensResult:
    """Build a LogitLensResult with controlled trajectories."""
    return LogitLensResult(
        prompt="synthetic",
        candidates=[(correct, 100), (wrong, 200)],
        probs={correct: p_correct, wrong: p_wrong},
        top_tokens=[""] * n_layers,
        final_output_token="<eos>",
        layer_indices=list(range(n_layers)),
    )


class TestFindCommitmentLayers:
    def test_detects_rise(self):
        """The layer where delta spikes upward should be in the top result."""
        n = 10
        # P(wrong) stays 0 until layer 5, then jumps to 1.0 and stays.
        pw = [0.0] * 5 + [1.0] * 5
        pc = [0.0] * n
        res = _synthetic_result(n, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=1)
        assert layers == [5]

    def test_top_k_returns_multiple_layers(self):
        """top_k=3 should return 3 layers, sorted ascending."""
        n = 12
        pw = [0.0, 0.0, 0.3, 0.3, 0.7, 0.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        pc = [0.0] * n
        res = _synthetic_result(n, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=3)
        assert len(layers) == 3
        assert layers == sorted(layers)
        assert 6 in layers  # biggest jump 0.7 -> 1.0

    def test_raises_on_missing_candidate(self):
        res = _synthetic_result(5, [0.0] * 5, [0.0] * 5)
        with pytest.raises(KeyError):
            find_commitment_layers(res, correct=" 42", wrong=" something", top_k=1)

    def test_identifies_negative_rise_by_abs(self):
        """If P(correct) rises sharply while P(wrong) stays high, the layer
        where correct starts winning should still surface (abs rise)."""
        n = 8
        pw = [1.0] * n
        pc = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        res = _synthetic_result(n, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=1)
        assert layers == [4]


class TestBaseCorrectBranch:
    """When P(correct) dominates at the final layer, rank by P(correct)
    magnitude instead of steepest-rise. Prior bug: early-layer transient
    P(wrong) blips got picked even though late layers carry the correct
    signal (observed for scotland under HF thinking mode, lens -> [3,4,5,6,34]).
    """

    def test_selects_late_layers_where_correct_dominates(self):
        """Correct answer rises and locks in at late layers; those are the targets."""
        n = 10
        pc = [0.0] * 5 + [0.9] * 5
        pw = [0.2] * n
        res = _synthetic_result(n, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=3)
        assert all(L >= 5 for L in layers), f"expected late layers only, got {layers}"

    def test_ignores_early_transient_wrong_blip(self):
        """Early P(wrong) spike must NOT override clear late-layer correctness."""
        n = 10
        pc = [0.1] * 5 + [0.8] * 5
        pw = [0.0, 0.3, 0.0, 0.0, 0.0] + [0.1] * 5  # transient spike at layer 1
        res = _synthetic_result(n, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=3)
        assert 1 not in layers, f"early transient layer 1 leaked through: {layers}"
        assert all(L >= 5 for L in layers), f"expected late layers, got {layers}"

    def test_margin_threshold_keeps_old_behavior_when_tied(self):
        """If P(correct) barely edges P(wrong) at the final layer, stay in the
        default steepest-rise regime (the signal isn't strong enough to switch)."""
        n = 10
        # Final: pc=0.30, pw=0.25 -> margin 0.05 < _BASE_CORRECT_MARGIN=0.10
        pc = [0.0] * 5 + [0.30] * 5
        pw = [0.0, 0.0, 0.0, 0.8, 0.5] + [0.25] * 5  # clear steepest rise at layer 3
        res = _synthetic_result(n, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=1)
        assert layers == [3], f"expected steepest-rise layer 3, got {layers}"

    def test_floor_threshold_keeps_old_behavior_when_both_near_zero(self):
        """If both probs are near zero, don't trigger base-correct branch."""
        n = 10
        # Final: pc=0.05, pw=0.0 -> pc below _BASE_CORRECT_FLOOR=0.10
        pc = [0.0] * 9 + [0.05]
        pw = [0.0, 0.0, 0.0, 0.8, 0.5] + [0.0] * 5  # clear steepest rise at layer 3
        res = _synthetic_result(n, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=1)
        assert layers == [3], f"expected steepest-rise layer 3, got {layers}"


class TestFormatTrajectory:
    def test_renders_header_and_rows(self):
        res = _synthetic_result(3, [0.0, 0.5, 1.0], [1.0, 0.5, 0.0])
        res.top_tokens = ["a", "b", "c"]
        chart = format_trajectory(res, width=10)
        assert "synthetic" in chart
        assert "top1" in chart
        assert "0.5000" in chart

    def test_handles_all_zero_probs(self):
        res = _synthetic_result(3, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        res.top_tokens = ["x"] * 3
        chart = format_trajectory(res)
        assert "max observed P" in chart


class TestFirstTokenId:
    def test_returns_first_token(self):
        class MiniTok:
            def encode(self, s, add_special_tokens=False):
                return [7, 8, 9] if s else []

            def decode(self, ids):
                return "tok"

        tid, decoded = _first_token_id(MiniTok(), "hello")
        assert tid == 7
        assert decoded == "tok"

    def test_empty_encoding_returns_none(self):
        class MiniTok:
            def encode(self, s, add_special_tokens=False):
                return []

            def decode(self, ids):
                return ""

        tid, decoded = _first_token_id(MiniTok(), "")
        assert tid is None
        assert decoded == ""


class TestSyntheticCommitmentDetection:
    """End-to-end synthetic: the crossover layer is where P(wrong) overtakes P(correct)."""

    def test_france_like_trajectory(self):
        """Mimics the observed Gemma 4 France trajectory: P(wrong) peaks mid-layer,
        P(correct) stays low, then P(wrong) falls as the digit translation kicks in."""
        # Layers 0-15: noise, 16-23: wrong rises, 24: peak 1.0, 25-29: still high, 30+: falls.
        pw = (
            [0.0] * 16
            + [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 0.9, 0.95]
            + [1.0, 0.95, 0.9, 0.8, 0.5, 0.2]
            + [0.05] * 5
        )
        pc = [0.0] * 35
        res = _synthetic_result(
            35, pc[: len(pw)] + [0.0] * (35 - len(pw)), pw + [0.0] * (35 - len(pw))
        )
        # Truncate/pad to exactly 35 layers
        pw = (pw + [0.0] * 35)[:35]
        pc = [0.0] * 35
        res = _synthetic_result(35, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=5)
        # The biggest rise is around 20-23 where P(wrong) climbs fastest.
        assert any(17 <= L <= 24 for L in layers), f"expected rising-region layer, got {layers}"

    def test_stability_under_plateau(self):
        """If P(wrong) is constant high across many layers, no layer stands out —
        top_k should still return distinct indices (no crashes)."""
        pw = [0.9] * 20
        pc = [0.05] * 20
        res = _synthetic_result(20, pc, pw)
        layers = find_commitment_layers(res, correct=" 12", wrong=" one", top_k=3)
        assert len(layers) == 3
        assert layers == sorted(layers)


class TestLogitLensOnGPT2:
    """Real integration on a tiny model. Skipped if network/HF cache not available."""

    def test_gpt2_basic_forward(self):
        pytest.importorskip("transformers")
        import os

        if not os.environ.get("CRISPRLM_RUN_GPU_TESTS"):
            pytest.skip("GPU-dependent integration test; set CRISPRLM_RUN_GPU_TESTS=1")

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from crispr_lm.diagnosis.logit_lens import logit_lens

        model_id = "sshleifer/tiny-gpt2"
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        model.eval()

        res = logit_lens(model, tok, "The answer is", [" 12", " one"])
        assert len(res.layer_indices) > 0
        assert " 12" in res.probs
        # Probabilities must be valid per layer (they're single tokens)
        for layer in res.layer_indices:
            for cand, _tid in res.candidates:
                p = res.probs[cand][layer]
                assert 0.0 <= p <= 1.0
