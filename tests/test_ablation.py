"""Tests for Tier A ablation scan."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from crispr_lm.diagnosis.ablation import (
    AblationScanResult,
    _jaccard_similarity,
    _strip_thinking,
    ablation_scan,
)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

N_LAYERS = 35
DEFAULT_BIASES = {i: -2.0 + (i * 4.0 / 34) for i in range(N_LAYERS)}


def _make_daemon(responses: list[str], biases: dict[int, float] | None = None):
    """Create a mock Daemon returning canned completions."""
    daemon = MagicMock()
    daemon.complete = MagicMock(side_effect=list(responses))
    daemon.get_gate_biases = MagicMock(return_value=biases or dict(DEFAULT_BIASES))
    daemon.set_gate_biases = MagicMock(return_value={"status": "ok"})
    return daemon


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------


class TestStripThinking:
    def test_strips_channel_block(self):
        assert _strip_thinking("thinking...<channel|>answer") == "answer"

    def test_no_channel_block(self):
        assert _strip_thinking("plain answer") == "plain answer"

    def test_multiple_channel_blocks(self):
        assert _strip_thinking("a<channel|>b<channel|>c") == "c"

    def test_empty(self):
        assert _strip_thinking("") == ""

    def test_full_daemon_format(self):
        # Real daemon output: opening <|channel>thought... and closing <channel|>final
        raw = "<|channel>thought\n1. Analyze...\n2. Conclude.<channel|>Paris"
        assert _strip_thinking(raw) == "Paris"

    def test_orphaned_opening_preserves_content(self):
        # Updated 2026-04-21: prior behavior blanked the content to "" when
        # the response hit its token budget mid-thought. That silently broke
        # pipeline.py's verify step on successfully-patched defects because
        # the daemon often emits the final answer mid-trace when the
        # corrective spoke has overridden the thinking-vs-final distinction.
        # New behavior: strip the ``<|channel>NAME\n`` opening marker and
        # return what the model DID produce. Downstream trivial-substring
        # matches are still meaningful — if the model's reasoning says
        # "the answer is 1914", that's a genuine positive signal.
        raw = "<|channel>thought\nThe answer is Vatican City based on area."
        got = _strip_thinking(raw)
        assert "Vatican City" in got
        assert got != ""
        assert "<|channel>" not in got


class TestJaccardSimilarity:
    def test_identical(self):
        assert _jaccard_similarity("hello world", "hello world") == 1.0

    def test_disjoint(self):
        assert _jaccard_similarity("hello world", "foo bar") == 0.0

    def test_partial(self):
        # {hello, world} & {hello, there} = {hello}, union = {hello, world, there}
        assert abs(_jaccard_similarity("hello world", "hello there") - 1 / 3) < 0.01

    def test_empty_both(self):
        assert _jaccard_similarity("", "") == 1.0

    def test_empty_one(self):
        assert _jaccard_similarity("hello", "") == 0.0


# ---------------------------------------------------------------------------
# Ablation scan tests
# ---------------------------------------------------------------------------


class TestAblationScan:
    def test_finds_fixing_layer(self):
        """Layer 20 returns the correct answer when its spoke is disabled."""
        baseline = "France has one time zone."
        responses = [baseline]  # baseline query
        for i in range(N_LAYERS):
            if i == 20:
                responses.append("France has 12 time zones.")
            else:
                responses.append(baseline)

        daemon = _make_daemon(responses)
        result = ablation_scan(
            daemon, "How many time zones?", "12", "one time zone", n_layers=N_LAYERS
        )

        assert 20 in result.fixing_layers
        assert result.ranked_layers[0] == 20
        assert isinstance(result, AblationScanResult)

    def test_ranks_by_change_when_no_fix(self):
        """No layer fixes it, but layer 15 changes output the most."""
        baseline = "France has one time zone."
        responses = [baseline]
        for i in range(N_LAYERS):
            if i == 15:
                responses.append("France has several time zones across its territories.")
            else:
                responses.append(baseline)

        daemon = _make_daemon(responses)
        result = ablation_scan(
            daemon, "How many time zones?", "12", "one time zone", n_layers=N_LAYERS
        )

        assert len(result.fixing_layers) == 0
        assert 15 in result.changing_layers
        assert result.ranked_layers[0] == 15

    def test_returns_empty_when_no_change(self):
        """All layers produce identical output."""
        baseline = "France has one time zone."
        responses = [baseline] * (N_LAYERS + 1)

        daemon = _make_daemon(responses)
        result = ablation_scan(
            daemon, "How many time zones?", "12", "one time zone", n_layers=N_LAYERS
        )

        assert len(result.fixing_layers) == 0
        assert len(result.ranked_layers) == 0

    def test_restores_biases_on_error(self):
        """Verify bias is restored even if complete() raises."""
        responses = ["baseline"]
        # First ablation call succeeds, second raises
        responses.append("ok")

        daemon = _make_daemon(responses)
        daemon.complete = MagicMock(side_effect=["baseline", ConnectionError("daemon died")])

        with pytest.raises(ConnectionError):
            ablation_scan(daemon, "test", "expected", "wrong", n_layers=N_LAYERS)

        # Verify restore was called for layer 0 (the one that errored mid-flight)
        restore_calls = [
            c for c in daemon.set_gate_biases.call_args_list if c.args[0] != {str(0): -10.0}
        ]
        assert len(restore_calls) >= 1

    def test_strips_thinking_in_output(self):
        """Thinking blocks are stripped before comparison."""
        baseline = "thinking stuff<channel|>France has one time zone."
        fixed = "more thinking<channel|>France has 12 time zones."
        responses = [baseline]
        for i in range(N_LAYERS):
            if i == 10:
                responses.append(fixed)
            else:
                responses.append(baseline)

        daemon = _make_daemon(responses)
        result = ablation_scan(
            daemon, "How many time zones?", "12", "one time zone", n_layers=N_LAYERS
        )

        assert 10 in result.fixing_layers

    def test_multiple_fixing_layers(self):
        """Multiple layers can fix the defect; all are ranked."""
        baseline = "wrong answer"
        responses = [baseline]
        for i in range(N_LAYERS):
            if i in (5, 15, 25):
                responses.append("correct expected answer")
            else:
                responses.append(baseline)

        daemon = _make_daemon(responses)
        result = ablation_scan(daemon, "test", "expected", "wrong", n_layers=N_LAYERS)

        assert set(result.fixing_layers) == {5, 15, 25}
        assert len(result.ranked_layers) >= 3

    def test_no_wrong_substring(self):
        """Works correctly when no wrong substring is provided."""
        baseline = "some answer"
        responses = [baseline]
        for i in range(N_LAYERS):
            if i == 7:
                responses.append("the expected result")
            else:
                responses.append(baseline)

        daemon = _make_daemon(responses)
        result = ablation_scan(daemon, "test", "expected", "", n_layers=N_LAYERS)

        assert 7 in result.fixing_layers

    def test_layer_details_populated(self):
        """Every layer gets an entry in layer_details."""
        responses = ["baseline"] * (N_LAYERS + 1)
        daemon = _make_daemon(responses)
        result = ablation_scan(daemon, "test", "expected", "wrong", n_layers=N_LAYERS)

        assert len(result.layer_details) == N_LAYERS
        for layer in range(N_LAYERS):
            detail = result.layer_details[layer]
            assert "output" in detail
            assert "fixed" in detail
            assert "similarity" in detail
            assert "original_bias" in detail

    def test_activates_ramp_when_all_disabled(self):
        """When all spokes are disabled (-10), scan restores ramp before ablating."""
        all_disabled = {i: -10.0 for i in range(N_LAYERS)}
        baseline = "wrong answer"
        responses = [baseline]  # baseline after ramp activation
        for i in range(N_LAYERS):
            if i == 20:
                responses.append("correct expected answer")
            else:
                responses.append(baseline)

        daemon = _make_daemon(responses, biases=all_disabled)
        result = ablation_scan(daemon, "test", "expected", "wrong", n_layers=N_LAYERS)

        # Should have activated ramp (set_gate_biases called with ramp values)
        ramp_call = None
        for call in daemon.set_gate_biases.call_args_list:
            args = call.args[0] if call.args else call.kwargs.get("biases", {})
            if len(args) == N_LAYERS:
                ramp_call = args
                break
        assert ramp_call is not None, "Should have set ramp biases"
        assert float(ramp_call["0"]) == pytest.approx(-2.0, abs=0.01)
        assert float(ramp_call["34"]) == pytest.approx(2.0, abs=0.01)

        # Should still find the fixing layer
        assert 20 in result.fixing_layers

        # Should restore all-disabled at the end
        last_full_call = None
        for call in reversed(daemon.set_gate_biases.call_args_list):
            args = call.args[0] if call.args else {}
            if len(args) == N_LAYERS:
                last_full_call = args
                break
        assert last_full_call is not None
        assert all(float(v) == -10.0 for v in last_full_call.values())
