"""Causal Concentration Index (CCI) — the primary localizability metric.

CCI@k measures what fraction of total causal effect is captured by the top-k
most responsible components. High CCI means the defect is concentrated (and
therefore surgically editable); low CCI means it's diffuse.

    CCI@k = sum(top_k_effects) / sum(all_effects)

References:
    Meng et al. (2022) — causal tracing methodology
    CRISPR-LM design spec — CCI definition
"""

from __future__ import annotations

import numpy as np


def cci_at_k(
    causal_effects: np.ndarray,
    k: int,
    *,
    clip_negative: bool = True,
) -> float:
    """Compute CCI@k: fraction of total causal effect in top-k components.

    Parameters
    ----------
    causal_effects : np.ndarray
        1D array of causal effect scores, one per component.
    k : int
        Number of top components to include.
    clip_negative : bool
        If True (default), clip negative effects to zero before computing.
        If False, raise ValueError on negative effects.

    Returns
    -------
    float
        CCI@k in [0, 1]. Returns 0.0 if sum of all effects is 0.

    Raises
    ------
    ValueError
        If k < 1, k > len(causal_effects), array is empty, or (if clip_negative
        is False) any effect is negative.
    """
    effects = np.asarray(causal_effects, dtype=np.float64).ravel()

    if effects.size == 0:
        raise ValueError("causal_effects must not be empty")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k > effects.size:
        raise ValueError(f"k ({k}) > number of components ({effects.size})")

    if clip_negative:
        effects = np.maximum(effects, 0.0)
    elif np.any(effects < 0):
        raise ValueError("Negative causal effects found and clip_negative=False")

    total = effects.sum()
    if total == 0.0:
        return 0.0

    # Sort descending, sum top k
    top_k_sum = np.sort(effects)[::-1][:k].sum()
    return float(top_k_sum / total)


def cci_summary(
    causal_effects: np.ndarray,
    ks: tuple[int, ...] = (5, 10),
    *,
    clip_negative: bool = True,
) -> dict[str, float]:
    """Compute CCI at multiple k values.

    Parameters
    ----------
    causal_effects : np.ndarray
        1D array of causal effect scores.
    ks : tuple of int
        k values to compute CCI for.
    clip_negative : bool
        If True, clip negative effects to zero.

    Returns
    -------
    dict
        e.g. {"cci@5": 0.73, "cci@10": 0.91}
    """
    return {f"cci@{k}": cci_at_k(causal_effects, k, clip_negative=clip_negative) for k in ks}


def aggregate_cci(cci_values: list[float]) -> dict[str, float]:
    """Compute summary statistics over CCI values from multiple failure cases.

    Parameters
    ----------
    cci_values : list of float
        CCI values from individual cases.

    Returns
    -------
    dict
        Keys: median, q25, q75, iqr, mean, std, n

    Raises
    ------
    ValueError
        If cci_values is empty.
    """
    if not cci_values:
        raise ValueError("cci_values must not be empty")

    arr = np.asarray(cci_values, dtype=np.float64)
    q25, median, q75 = np.percentile(arr, [25, 50, 75])

    return {
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "n": len(cci_values),
    }
