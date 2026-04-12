"""Tests for CCI (Causal Concentration Index) metric."""

import numpy as np
import pytest

from crispr_lm.metrics.cci import aggregate_cci, cci_at_k, cci_summary


class TestCciAtK:
    """Tests for cci_at_k."""

    def test_all_effect_in_one_component(self):
        """CCI@1 == 1.0 when all effect is in one component."""
        effects = np.array([10.0, 0.0, 0.0, 0.0, 0.0])
        assert cci_at_k(effects, 1) == 1.0

    def test_uniform_effects(self):
        """CCI@k == k/n when all effects are equal."""
        n = 10
        effects = np.ones(n)
        assert cci_at_k(effects, 5) == pytest.approx(0.5)
        assert cci_at_k(effects, 1) == pytest.approx(0.1)
        assert cci_at_k(effects, 10) == pytest.approx(1.0)

    def test_known_example(self):
        """Hand-computed CCI."""
        # Effects: [5, 3, 2, 1, 0.5, 0.5] -> total = 12
        # Top 2: 5 + 3 = 8 -> CCI@2 = 8/12 = 0.6667
        effects = np.array([2.0, 5.0, 0.5, 3.0, 1.0, 0.5])
        assert cci_at_k(effects, 2) == pytest.approx(8.0 / 12.0)

    def test_zero_effects(self):
        """CCI is 0.0 when all effects are zero."""
        effects = np.zeros(5)
        assert cci_at_k(effects, 3) == 0.0

    def test_negative_effects_clipped(self):
        """Negative effects are clipped to zero by default."""
        effects = np.array([10.0, -2.0, 3.0, -1.0, 5.0])
        # After clipping: [10, 0, 3, 0, 5] -> total = 18
        # Top 2: 10 + 5 = 15 -> CCI@2 = 15/18
        assert cci_at_k(effects, 2) == pytest.approx(15.0 / 18.0)

    def test_negative_effects_raise(self):
        """Negative effects raise ValueError when clip_negative=False."""
        effects = np.array([10.0, -2.0, 3.0])
        with pytest.raises(ValueError, match="Negative causal effects"):
            cci_at_k(effects, 1, clip_negative=False)

    def test_k_equals_n(self):
        """CCI@n == 1.0 always (all components included)."""
        effects = np.array([5.0, 3.0, 2.0])
        assert cci_at_k(effects, 3) == pytest.approx(1.0)

    def test_k_too_large(self):
        """k > n raises ValueError."""
        effects = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="k .* > number of components"):
            cci_at_k(effects, 5)

    def test_k_zero(self):
        """k < 1 raises ValueError."""
        effects = np.array([1.0, 2.0])
        with pytest.raises(ValueError, match="k must be >= 1"):
            cci_at_k(effects, 0)

    def test_empty_array(self):
        """Empty array raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            cci_at_k(np.array([]), 1)

    def test_monotonic_in_k(self):
        """CCI is non-decreasing as k increases."""
        effects = np.random.default_rng(42).random(20)
        values = [cci_at_k(effects, k) for k in range(1, 21)]
        for i in range(1, len(values)):
            assert values[i] >= values[i - 1] - 1e-12


class TestCciSummary:
    """Tests for cci_summary."""

    def test_default_ks(self):
        """Returns CCI@5 and CCI@10 by default."""
        effects = np.ones(20)
        result = cci_summary(effects)
        assert "cci@5" in result
        assert "cci@10" in result
        assert result["cci@5"] == pytest.approx(0.25)
        assert result["cci@10"] == pytest.approx(0.50)

    def test_custom_ks(self):
        """Works with custom k values."""
        effects = np.ones(10)
        result = cci_summary(effects, ks=(1, 3, 7))
        assert set(result.keys()) == {"cci@1", "cci@3", "cci@7"}


class TestAggregateCci:
    """Tests for aggregate_cci."""

    def test_known_values(self):
        """Hand-verified aggregate statistics."""
        values = [0.3, 0.5, 0.7, 0.9, 0.1]
        result = aggregate_cci(values)
        assert result["median"] == pytest.approx(0.5)
        assert result["n"] == 5
        assert result["mean"] == pytest.approx(0.5)
        assert result["q25"] == pytest.approx(0.3)
        assert result["q75"] == pytest.approx(0.7)
        assert result["iqr"] == pytest.approx(0.4)

    def test_single_value(self):
        """Works with a single CCI value."""
        result = aggregate_cci([0.6])
        assert result["median"] == pytest.approx(0.6)
        assert result["n"] == 1
        assert result["std"] == pytest.approx(0.0)

    def test_empty_raises(self):
        """Empty list raises ValueError."""
        with pytest.raises(ValueError, match="must not be empty"):
            aggregate_cci([])
