"""Diagnostic metrics for characterizing causal effect patterns.

CCI@5 captures concentration magnitude but collapses spatial structure,
effect magnitude, and interference signals. These metrics capture what
CCI misses -- the *character* of localization, not just the *degree*.

Each metric is computed per-case from the existing causal_effects arrays
and component_names produced by causal_trace(). No model loading needed.

Metrics:
    LDC  -- Layer Depth Centroid: where effects concentrate (early/late)
    LDS  -- Layer Depth Spread: how distributed across layers
    EM   -- Effect Magnitude: mean absolute causal effect
    NEF  -- Negative Effect Fraction: interference signal
    MDR  -- MLP Dominance Ratio: attention vs MLP balance
    CCD  -- CCI Divergence: absolute vs contrastive CCI gap
    PER  -- Peak Effect Ratio: how spiky the distribution is
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Component name parsing
# ---------------------------------------------------------------------------

_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")


@dataclass(frozen=True)
class ComponentInfo:
    """Parsed metadata for a single traced component."""

    layer_idx: int
    component_type: str  # "attn" or "mlp"


def parse_component_info(component_names: list[str]) -> list[ComponentInfo]:
    """Extract layer index and component type from module path names.

    Parameters
    ----------
    component_names : list[str]
        Module paths like "model.layers.5.self_attn" or "model.layers.5.mlp".

    Returns
    -------
    list[ComponentInfo]
        One entry per component, same order as input.

    Raises
    ------
    ValueError
        If a name can't be parsed (no layer index or unknown type).
    """
    result = []
    for name in component_names:
        m = _LAYER_RE.search(name)
        if m is None:
            raise ValueError(f"Cannot extract layer index from '{name}'")
        layer_idx = int(m.group(1))

        lower = name.lower()
        if "mlp" in lower:
            ctype = "mlp"
        elif "attn" in lower or "attention" in lower:
            ctype = "attn"
        else:
            raise ValueError(f"Cannot determine component type from '{name}'")

        result.append(ComponentInfo(layer_idx=layer_idx, component_type=ctype))
    return result


# ---------------------------------------------------------------------------
# Individual metrics
# ---------------------------------------------------------------------------


def layer_depth_centroid(
    effects: np.ndarray,
    component_info: list[ComponentInfo],
    n_layers: int,
) -> float:
    """Weighted average layer depth, normalized to [0, 1].

    LDC = sum(|e_i| * layer(i)) / sum(|e_i|) / (n_layers - 1)

    LDC near 0 = early-layer concentration; near 1 = late-layer.

    Returns 0.0 if all effects are zero.
    """
    e = np.abs(np.asarray(effects, dtype=np.float64))
    layers = np.array([c.layer_idx for c in component_info], dtype=np.float64)
    total = e.sum()
    if total == 0.0:
        return 0.0
    denom = max(n_layers - 1, 1)
    return float((e * layers).sum() / total / denom)


def layer_depth_spread(
    effects: np.ndarray,
    component_info: list[ComponentInfo],
    n_layers: int,
) -> float:
    """Weighted std of layer depth, normalized by (n_layers - 1).

    High LDS = bimodal or distributed; low LDS = tightly concentrated.

    Returns 0.0 if all effects are zero.
    """
    e = np.abs(np.asarray(effects, dtype=np.float64))
    total = e.sum()
    if total == 0.0:
        return 0.0
    denom = max(n_layers - 1, 1)
    layers = np.array([c.layer_idx for c in component_info], dtype=np.float64) / denom
    centroid = (e * layers).sum() / total
    variance = (e * (layers - centroid) ** 2).sum() / total
    return float(np.sqrt(variance))


def effect_magnitude(effects: np.ndarray) -> float:
    """Mean absolute causal effect.

    High EM suggests the model "tries harder" on these cases (e.g., capability
    gap). Low EM suggests a specific knowledge lookup failing.
    """
    return float(np.abs(np.asarray(effects, dtype=np.float64)).mean())


def negative_effect_fraction(effects: np.ndarray, epsilon: float = 1e-10) -> float:
    """Fraction of components with negative causal effect.

    Negative effect = restoring clean activation makes output *worse*.
    High NEF indicates inter-component interference.
    """
    e = np.asarray(effects, dtype=np.float64)
    return float(np.sum(e < -epsilon) / e.size)


def mlp_dominance_ratio(
    effects: np.ndarray,
    component_info: list[ComponentInfo],
) -> float:
    """Fraction of total absolute effect in MLP components.

    MDR > 0.5 = MLP-dominated; MDR < 0.5 = attention-dominated.

    Returns 0.0 if all effects are zero.
    """
    e = np.abs(np.asarray(effects, dtype=np.float64))
    total = e.sum()
    if total == 0.0:
        return 0.0
    mlp_mask = np.array([c.component_type == "mlp" for c in component_info])
    return float(e[mlp_mask].sum() / total)


def peak_effect_ratio(effects: np.ndarray) -> float:
    """Ratio of maximum to mean absolute effect.

    High PER = one dominant component (spiky); low PER = flat distribution.
    PER >= 1 always. PER = 1 when all effects are equal.

    Returns 0.0 if all effects are zero.
    """
    e = np.abs(np.asarray(effects, dtype=np.float64))
    mean_e = e.mean()
    if mean_e == 0.0:
        return 0.0
    return float(e.max() / mean_e)


# ---------------------------------------------------------------------------
# Diagnostic profile
# ---------------------------------------------------------------------------


@dataclass
class DiagnosticProfile:
    """Complete diagnostic fingerprint for one failure case."""

    ldc: float  # Layer Depth Centroid
    lds: float  # Layer Depth Spread
    em: float  # Effect Magnitude
    nef: float  # Negative Effect Fraction
    mdr: float  # MLP Dominance Ratio
    ccd: float  # CCI Divergence (absolute - contrastive)
    per: float  # Peak Effect Ratio

    def to_dict(self) -> dict[str, float]:
        """Convert to plain dict for JSON serialization."""
        return {
            "ldc": self.ldc,
            "lds": self.lds,
            "em": self.em,
            "nef": self.nef,
            "mdr": self.mdr,
            "ccd": self.ccd,
            "per": self.per,
        }


METRIC_NAMES = ("ldc", "lds", "em", "nef", "mdr", "ccd", "per")


def compute_diagnostic_profile(
    causal_effects: np.ndarray,
    component_names: list[str],
    n_layers: int,
    cci_absolute: float,
    cci_contrastive: float,
) -> DiagnosticProfile:
    """Compute all diagnostic metrics for a single failure case.

    Parameters
    ----------
    causal_effects : np.ndarray
        Per-component causal effects (NOT clipped — negatives are signal).
    component_names : list[str]
        Module paths for each component.
    n_layers : int
        Total number of layers in the model.
    cci_absolute : float
        CCI@5 computed with absolute causal effects.
    cci_contrastive : float
        CCI@5 computed with contrastive effects.

    Returns
    -------
    DiagnosticProfile
    """
    effects = np.asarray(causal_effects, dtype=np.float64)
    info = parse_component_info(component_names)

    return DiagnosticProfile(
        ldc=layer_depth_centroid(effects, info, n_layers),
        lds=layer_depth_spread(effects, info, n_layers),
        em=effect_magnitude(effects),
        nef=negative_effect_fraction(effects),
        mdr=mlp_dominance_ratio(effects, info),
        ccd=cci_absolute - cci_contrastive,
        per=peak_effect_ratio(effects),
    )


def aggregate_diagnostic_profiles(
    profiles: list[DiagnosticProfile],
) -> dict[str, dict[str, float]]:
    """Compute summary statistics for each metric across cases.

    Parameters
    ----------
    profiles : list[DiagnosticProfile]

    Returns
    -------
    dict
        Outer keys = metric names. Inner keys = median, q25, q75, iqr,
        mean, std, n.

    Raises
    ------
    ValueError
        If profiles is empty.
    """
    if not profiles:
        raise ValueError("profiles must not be empty")

    result = {}
    for name in METRIC_NAMES:
        values = np.array([getattr(p, name) for p in profiles], dtype=np.float64)
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        result[name] = {
            "median": float(median),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "n": len(profiles),
        }
    return result
