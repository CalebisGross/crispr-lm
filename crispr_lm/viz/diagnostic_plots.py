"""Visualizations for EXP-002a diagnostic metrics.

Per-metric box plots and effect size heatmaps for comparing failure categories
on the richer diagnostic battery (LDC, LDS, EM, NEF, MDR, CCD, PER).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from crispr_lm.metrics.diagnostics import METRIC_NAMES, DiagnosticProfile

# Short display labels for plots
METRIC_LABELS = {
    "ldc": "Layer Depth\nCentroid",
    "lds": "Layer Depth\nSpread",
    "em": "Effect\nMagnitude",
    "nef": "Negative Effect\nFraction",
    "mdr": "MLP Dominance\nRatio",
    "ccd": "CCI\nDivergence",
    "per": "Peak Effect\nRatio",
}

CATEGORY_LABELS = {
    "factual_hallucination": "Factual",
    "sycophancy": "Sycophancy",
    "negation_failure": "Negation",
    "detail_omission": "Detail Om.",
    "capability_gap": "Cap. Gap",
}

CATEGORY_COLORS = {
    "factual_hallucination": "#4c72b0",
    "sycophancy": "#dd8452",
    "negation_failure": "#55a868",
    "detail_omission": "#c44e52",
    "capability_gap": "#8172b3",
}


def plot_diagnostic_boxplots(
    profiles_by_category: dict[str, list[DiagnosticProfile]],
    save_path: Path | str | None = None,
    show: bool = False,
) -> Figure:
    """Box plots for each diagnostic metric, grouped by failure category.

    Parameters
    ----------
    profiles_by_category : dict
        Maps category name -> list of DiagnosticProfile (pooled across models).
    save_path : Path or str, optional
        If given, save figure.
    show : bool
        If True, display interactively.

    Returns
    -------
    Figure
    """
    categories = [c for c in CATEGORY_LABELS if c in profiles_by_category]
    n_metrics = len(METRIC_NAMES)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for idx, metric in enumerate(METRIC_NAMES):
        ax = axes[idx]
        data = []
        labels = []
        colors = []
        for cat in categories:
            values = [getattr(p, metric) for p in profiles_by_category[cat]]
            data.append(values)
            labels.append(CATEGORY_LABELS[cat])
            colors.append(CATEGORY_COLORS[cat])

        bp = ax.boxplot(
            data,
            labels=labels,
            patch_artist=True,
            widths=0.6,
            showfliers=True,
            flierprops={"markersize": 3, "alpha": 0.5},
        )
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        ax.set_title(METRIC_LABELS[metric], fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)

    # Hide the 8th subplot (7 metrics, 8 cells)
    axes[n_metrics].set_visible(False)

    fig.suptitle("Diagnostic Metrics by Failure Category (Pooled Across Models)", fontsize=13)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_effect_size_heatmap(
    stat_results: dict,
    save_path: Path | str | None = None,
    show: bool = False,
) -> Figure:
    """Heatmap of rank-biserial effect sizes (metric x category pair).

    Parameters
    ----------
    stat_results : dict
        Output of run_discrimination_tests(). Keys are metric names,
        values have 'pairwise' list with rank_biserial_r.
    save_path : Path or str, optional
    show : bool

    Returns
    -------
    Figure
    """
    # Build pair labels and effect size matrix
    metrics = list(METRIC_NAMES)
    first_metric = metrics[0]
    pairs = [(pw["cat_a"], pw["cat_b"]) for pw in stat_results[first_metric]["pairwise"]]
    pair_labels = [
        f"{CATEGORY_LABELS.get(a, a[:8])} vs\n{CATEGORY_LABELS.get(b, b[:8])}" for a, b in pairs
    ]

    matrix = np.zeros((len(metrics), len(pairs)))
    sig_markers = [[" "] * len(pairs) for _ in metrics]

    for i, metric in enumerate(metrics):
        for j, pw in enumerate(stat_results[metric]["pairwise"]):
            matrix[i, j] = pw["rank_biserial_r"]
            p = pw["p_bonferroni"]
            if p < 0.001:
                sig_markers[i][j] = "***"
            elif p < 0.01:
                sig_markers[i][j] = "**"
            elif p < 0.05:
                sig_markers[i][j] = "*"

    fig, ax = plt.subplots(figsize=(14, 5))
    vmax = max(abs(matrix.min()), abs(matrix.max()), 0.5)
    im = ax.imshow(matrix, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(pair_labels)))
    ax.set_xticklabels(pair_labels, fontsize=7, rotation=45, ha="right")
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([m.upper() for m in metrics], fontsize=9)

    # Annotate with effect size and significance
    for i in range(len(metrics)):
        for j in range(len(pairs)):
            r = matrix[i, j]
            sig = sig_markers[i][j]
            color = "white" if abs(r) > 0.4 else "black"
            ax.text(j, i, f"{r:+.2f}\n{sig}", ha="center", va="center", fontsize=7, color=color)

    fig.colorbar(im, ax=ax, label="Rank-biserial r", shrink=0.8)
    ax.set_title("Effect Sizes: Diagnostic Metrics x Category Pairs", fontsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
