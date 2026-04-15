"""Tests for diagnostic metrics (EXP-002a)."""

import numpy as np
import pytest

from crispr_lm.metrics.diagnostics import (
    ComponentInfo,
    DiagnosticProfile,
    aggregate_diagnostic_profiles,
    compute_diagnostic_profile,
    effect_magnitude,
    layer_depth_centroid,
    layer_depth_spread,
    mlp_dominance_ratio,
    negative_effect_fraction,
    parse_component_info,
    peak_effect_ratio,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_names(n_layers: int) -> list[str]:
    """Generate Qwen-style component names for n layers."""
    names = []
    for i in range(n_layers):
        names.append(f"model.layers.{i}.self_attn")
        names.append(f"model.layers.{i}.mlp")
    return names


def _make_info(n_layers: int) -> list[ComponentInfo]:
    """Generate ComponentInfo for n layers (attn, mlp per layer)."""
    info = []
    for i in range(n_layers):
        info.append(ComponentInfo(layer_idx=i, component_type="attn"))
        info.append(ComponentInfo(layer_idx=i, component_type="mlp"))
    return info


# ---------------------------------------------------------------------------
# parse_component_info
# ---------------------------------------------------------------------------


class TestParseComponentInfo:
    def test_qwen_style(self):
        names = ["model.layers.0.self_attn", "model.layers.0.mlp"]
        info = parse_component_info(names)
        assert info[0] == ComponentInfo(0, "attn")
        assert info[1] == ComponentInfo(0, "mlp")

    def test_deep_path(self):
        """Handles model.language_model.layers.X style paths."""
        names = ["model.language_model.layers.12.self_attn"]
        info = parse_component_info(names)
        assert info[0].layer_idx == 12
        assert info[0].component_type == "attn"

    def test_multiple_layers(self):
        names = _make_names(3)
        info = parse_component_info(names)
        assert len(info) == 6
        assert info[4].layer_idx == 2
        assert info[5].component_type == "mlp"

    def test_attention_variants(self):
        """Recognizes 'attention' as well as 'attn'."""
        info = parse_component_info(["model.layers.0.attention"])
        assert info[0].component_type == "attn"

    def test_invalid_no_layer(self):
        with pytest.raises(ValueError, match="Cannot extract layer index"):
            parse_component_info(["model.embed_tokens"])

    def test_invalid_unknown_type(self):
        with pytest.raises(ValueError, match="Cannot determine component type"):
            parse_component_info(["model.layers.0.layernorm"])


# ---------------------------------------------------------------------------
# layer_depth_centroid
# ---------------------------------------------------------------------------


class TestLayerDepthCentroid:
    def test_all_in_layer_zero(self):
        """All effect in layer 0 -> LDC = 0."""
        info = _make_info(4)
        effects = np.zeros(8)
        effects[0] = 1.0  # layer 0 attn
        effects[1] = 1.0  # layer 0 mlp
        assert layer_depth_centroid(effects, info, 4) == pytest.approx(0.0)

    def test_all_in_last_layer(self):
        """All effect in last layer -> LDC = 1."""
        info = _make_info(4)
        effects = np.zeros(8)
        effects[6] = 1.0  # layer 3 attn
        effects[7] = 1.0  # layer 3 mlp
        assert layer_depth_centroid(effects, info, 4) == pytest.approx(1.0)

    def test_uniform(self):
        """Equal effects across layers -> LDC = 0.5 for even n_layers."""
        info = _make_info(4)
        effects = np.ones(8)
        # layers: 0,0,1,1,2,2,3,3 -> weighted mean = (0+0+1+1+2+2+3+3)/8 = 1.5
        # normalized: 1.5 / 3 = 0.5
        assert layer_depth_centroid(effects, info, 4) == pytest.approx(0.5)

    def test_zero_effects(self):
        info = _make_info(4)
        effects = np.zeros(8)
        assert layer_depth_centroid(effects, info, 4) == 0.0

    def test_negative_effects_use_absolute(self):
        """Negative effects contribute via absolute value."""
        info = _make_info(2)
        # layer 0: -5, layer 1: 5 -> |e| weights are equal -> centroid = 0.5
        effects = np.array([-5.0, 0.0, 5.0, 0.0])
        assert layer_depth_centroid(effects, info, 2) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# layer_depth_spread
# ---------------------------------------------------------------------------


class TestLayerDepthSpread:
    def test_single_layer(self):
        """All effects in one layer -> LDS = 0."""
        info = _make_info(4)
        effects = np.zeros(8)
        effects[2] = 10.0  # layer 1 attn
        effects[3] = 10.0  # layer 1 mlp
        assert layer_depth_spread(effects, info, 4) == pytest.approx(0.0)

    def test_bimodal(self):
        """Effects only in first and last layers -> high LDS."""
        info = _make_info(4)
        effects = np.zeros(8)
        effects[0] = 1.0  # layer 0
        effects[7] = 1.0  # layer 3
        # Normalized layers: 0/3=0, 3/3=1. Centroid = 0.5.
        # Variance = 0.5*(0-0.5)^2 + 0.5*(1-0.5)^2 = 0.25
        # Spread = sqrt(0.25) = 0.5
        assert layer_depth_spread(effects, info, 4) == pytest.approx(0.5)

    def test_zero_effects(self):
        info = _make_info(4)
        assert layer_depth_spread(np.zeros(8), info, 4) == 0.0


# ---------------------------------------------------------------------------
# effect_magnitude
# ---------------------------------------------------------------------------


class TestEffectMagnitude:
    def test_known_values(self):
        effects = np.array([0.1, -0.2, 0.3])
        assert effect_magnitude(effects) == pytest.approx(0.2)

    def test_all_positive(self):
        effects = np.array([1.0, 2.0, 3.0])
        assert effect_magnitude(effects) == pytest.approx(2.0)

    def test_all_zero(self):
        assert effect_magnitude(np.zeros(5)) == 0.0


# ---------------------------------------------------------------------------
# negative_effect_fraction
# ---------------------------------------------------------------------------


class TestNegativeEffectFraction:
    def test_all_positive(self):
        assert negative_effect_fraction(np.array([1.0, 2.0, 3.0])) == 0.0

    def test_all_negative(self):
        assert negative_effect_fraction(np.array([-1.0, -2.0, -3.0])) == pytest.approx(1.0)

    def test_mixed(self):
        effects = np.array([1.0, -1.0, 2.0, -2.0, 0.0])
        assert negative_effect_fraction(effects) == pytest.approx(2.0 / 5.0)

    def test_near_zero_ignored(self):
        """Values very close to zero aren't counted as negative."""
        effects = np.array([1.0, -1e-12, 0.0])
        assert negative_effect_fraction(effects) == 0.0

    def test_clearly_negative_counted(self):
        effects = np.array([1.0, -1e-5, 0.0])
        assert negative_effect_fraction(effects) == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# mlp_dominance_ratio
# ---------------------------------------------------------------------------


class TestMLPDominanceRatio:
    def test_all_mlp(self):
        info = _make_info(2)
        effects = np.array([0.0, 5.0, 0.0, 5.0])  # only mlp slots nonzero
        assert mlp_dominance_ratio(effects, info) == pytest.approx(1.0)

    def test_all_attn(self):
        info = _make_info(2)
        effects = np.array([5.0, 0.0, 5.0, 0.0])  # only attn slots nonzero
        assert mlp_dominance_ratio(effects, info) == pytest.approx(0.0)

    def test_equal(self):
        info = _make_info(2)
        effects = np.array([1.0, 1.0, 1.0, 1.0])
        assert mlp_dominance_ratio(effects, info) == pytest.approx(0.5)

    def test_zero_effects(self):
        info = _make_info(2)
        assert mlp_dominance_ratio(np.zeros(4), info) == 0.0

    def test_negative_uses_absolute(self):
        info = _make_info(2)
        effects = np.array([-3.0, 3.0, -3.0, 3.0])
        # |attn| = 6, |mlp| = 6 -> ratio = 0.5
        assert mlp_dominance_ratio(effects, info) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# peak_effect_ratio
# ---------------------------------------------------------------------------


class TestPeakEffectRatio:
    def test_uniform(self):
        """All equal -> PER = 1."""
        assert peak_effect_ratio(np.ones(10)) == pytest.approx(1.0)

    def test_one_spike(self):
        """One nonzero value among zeros -> PER = N."""
        effects = np.zeros(10)
        effects[5] = 1.0
        assert peak_effect_ratio(effects) == pytest.approx(10.0)

    def test_known_example(self):
        effects = np.array([10.0, 1.0, 1.0, 1.0])
        # mean(|e|) = 13/4 = 3.25, max = 10 -> PER = 10/3.25
        assert peak_effect_ratio(effects) == pytest.approx(10.0 / 3.25)

    def test_zero_effects(self):
        assert peak_effect_ratio(np.zeros(5)) == 0.0


# ---------------------------------------------------------------------------
# compute_diagnostic_profile
# ---------------------------------------------------------------------------


class TestComputeDiagnosticProfile:
    def test_returns_profile(self):
        names = _make_names(4)
        effects = np.random.default_rng(42).standard_normal(8)
        profile = compute_diagnostic_profile(
            effects, names, n_layers=4, cci_absolute=0.8, cci_contrastive=0.6
        )
        assert isinstance(profile, DiagnosticProfile)
        assert profile.ccd == pytest.approx(0.2)

    def test_to_dict_keys(self):
        names = _make_names(2)
        effects = np.ones(4)
        profile = compute_diagnostic_profile(effects, names, 2, 0.5, 0.5)
        d = profile.to_dict()
        assert set(d.keys()) == {"ldc", "lds", "em", "nef", "mdr", "ccd", "per"}


# ---------------------------------------------------------------------------
# aggregate_diagnostic_profiles
# ---------------------------------------------------------------------------


class TestAggregateDiagnosticProfiles:
    def test_keys(self):
        profiles = [
            DiagnosticProfile(0.1, 0.2, 0.3, 0.0, 0.5, 0.1, 2.0),
            DiagnosticProfile(0.3, 0.4, 0.5, 0.2, 0.6, 0.2, 3.0),
        ]
        result = aggregate_diagnostic_profiles(profiles)
        for metric in ("ldc", "lds", "em", "nef", "mdr", "ccd", "per"):
            assert metric in result
            assert set(result[metric].keys()) == {"median", "q25", "q75", "iqr", "mean", "std", "n"}
            assert result[metric]["n"] == 2

    def test_single_profile(self):
        p = DiagnosticProfile(0.5, 0.1, 0.01, 0.0, 0.5, 0.05, 5.0)
        result = aggregate_diagnostic_profiles([p])
        assert result["ldc"]["median"] == pytest.approx(0.5)
        assert result["em"]["std"] == pytest.approx(0.0)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            aggregate_diagnostic_profiles([])
