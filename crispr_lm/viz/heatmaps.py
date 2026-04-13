"""Heatmap and comparison visualizations for causal tracing results.

Produces ROME-style causal effect heatmaps (layer x component type),
CCI comparison plots across failure categories, and multi-model comparison
plots for the full Phase 0 study.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


def plot_causal_heatmap(
    results: list[dict],
    title: str = "Causal Effects",
    save_path: Path | str | None = None,
    show: bool = False,
) -> Figure:
    """Plot layer x component_type causal effect heatmap.

    The classic ROME-style heatmap: rows are layers, columns are [attention, MLP],
    cell values are mean causal effect across all cases.

    Parameters
    ----------
    results : list of dict
        List of result dicts from the pilot runner. Each must have
        'component_names' and 'causal_effects'.
    title : str
        Plot title.
    save_path : Path or str, optional
        If given, save the figure to this path.
    show : bool
        If True, display the plot interactively.

    Returns
    -------
    Figure
        The matplotlib figure.
    """
    if not results:
        raise ValueError("No results to plot")

    # Parse component names to extract layer indices and types
    component_names = results[0]["component_names"]

    # Determine layers and component types
    layers = set()
    comp_types = []  # "attn" or "mlp" for each component
    layer_indices = []

    for name in component_names:
        # Parse layer index from names like "model.layers.{i}.self_attn"
        # or "model.language_model.layers.{i}.mlp"
        parts = name.split(".")
        # Find the numeric part after "layers"
        layer_idx = None
        for j, part in enumerate(parts):
            if part == "layers" and j + 1 < len(parts) and parts[j + 1].isdigit():
                layer_idx = int(parts[j + 1])
                break
        if layer_idx is None:
            raise ValueError(f"Cannot parse layer index from component name: {name}")
        layers.add(layer_idx)
        layer_indices.append(layer_idx)
        if "attn" in parts[-1]:
            comp_types.append("attn")
        else:
            comp_types.append("mlp")

    n_layers = max(layers) + 1

    # Build heatmap matrix: [n_layers, 2] (attn, mlp)
    heatmap = np.zeros((n_layers, 2))
    counts = np.zeros((n_layers, 2))

    for result in results:
        effects = np.array(result["causal_effects"])
        for j, (layer_idx, ctype) in enumerate(zip(layer_indices, comp_types)):
            col = 0 if ctype == "attn" else 1
            heatmap[layer_idx, col] += effects[j]
            counts[layer_idx, col] += 1

    # Average across cases
    mask = counts > 0
    heatmap[mask] /= counts[mask]

    # Plot
    fig, ax = plt.subplots(figsize=(4, max(6, n_layers * 0.3)))
    im = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd", interpolation="nearest")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Attention", "MLP"])
    ax.set_ylabel("Layer")
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels(range(n_layers))
    ax.set_title(title)

    # Add colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Mean causal effect")

    # Add text annotations
    for i in range(n_layers):
        for j in range(2):
            val = heatmap[i, j]
            if val != 0:
                color = "white" if val > heatmap.max() * 0.7 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6, color=color)

    fig.tight_layout()

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_cci_comparison(
    cci_by_category: dict[str, list[float]],
    k: int = 5,
    save_path: Path | str | None = None,
    show: bool = False,
) -> Figure:
    """Box plot comparing CCI@k distributions across failure categories.

    Parameters
    ----------
    cci_by_category : dict
        Maps category name to list of CCI values.
    k : int
        The k value (for axis label).
    save_path : Path or str, optional
        If given, save the figure.
    show : bool
        If True, display interactively.

    Returns
    -------
    Figure
    """
    if not cci_by_category:
        raise ValueError("No data to plot")

    categories = list(cci_by_category.keys())
    data = [cci_by_category[c] for c in categories]

    fig, ax = plt.subplots(figsize=(max(4, len(categories) * 2), 5))

    bp = ax.boxplot(data, labels=categories, patch_artist=True, widths=0.6)

    # Color boxes
    colors = plt.cm.Set2(np.linspace(0, 1, len(categories)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Add individual data points
    for i, values in enumerate(data):
        x = np.random.default_rng(42).normal(i + 1, 0.04, size=len(values))
        ax.scatter(x, values, alpha=0.5, s=20, color="black", zorder=3)

    ax.set_ylabel(f"CCI@{k}")
    ax.set_title(f"Causal Concentration Index @{k} by Failure Category")
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Localizability threshold")
    ax.legend()
    ax.set_ylim(-0.05, 1.05)

    fig.tight_layout()

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


def plot_cci_comparison_multimodel(
    data: dict[str, dict[str, list[float]]],
    k: int = 5,
    save_path: Path | str | None = None,
    show: bool = False,
) -> Figure:
    """Grouped box plot: CCI@k by category, colored by model.

    This is the Table 1 visualization for the paper.

    Parameters
    ----------
    data : dict
        Maps model_slug -> {category -> [cci_values]}.
    k : int
        The k value (for axis label).
    save_path : Path or str, optional
        If given, save the figure.
    show : bool
        If True, display interactively.

    Returns
    -------
    Figure
    """
    if not data:
        raise ValueError("No data to plot")

    model_slugs = list(data.keys())
    # Collect all categories across models
    all_categories: list[str] = []
    for model_data in data.values():
        for cat in model_data:
            if cat not in all_categories:
                all_categories.append(cat)

    n_models = len(model_slugs)
    n_cats = len(all_categories)
    width = 0.7 / n_models
    colors = plt.cm.Set2(np.linspace(0, 1, n_models))

    fig, ax = plt.subplots(figsize=(max(6, n_cats * 2.5), 5))

    for m_idx, slug in enumerate(model_slugs):
        model_data = data[slug]
        positions = []
        box_data = []
        for c_idx, cat in enumerate(all_categories):
            pos = c_idx + (m_idx - n_models / 2 + 0.5) * width
            values = model_data.get(cat, [])
            if values:
                positions.append(pos)
                box_data.append(values)

        if box_data:
            bp = ax.boxplot(
                box_data,
                positions=positions,
                widths=width * 0.8,
                patch_artist=True,
                manage_ticks=False,
            )
            for patch in bp["boxes"]:
                patch.set_facecolor(colors[m_idx])
                patch.set_alpha(0.7)

            # Scatter individual points
            for pos, values in zip(positions, box_data):
                rng = np.random.default_rng(42 + m_idx)
                x = rng.normal(pos, width * 0.1, size=len(values))
                ax.scatter(x, values, alpha=0.4, s=15, color=colors[m_idx], zorder=3)

    # Labels
    ax.set_xticks(range(n_cats))
    ax.set_xticklabels(all_categories, rotation=20, ha="right")
    ax.set_ylabel(f"CCI@{k}")
    ax.set_title(f"Causal Concentration Index @{k} — Multi-Model Comparison")

    # Threshold lines
    ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5, label="Localizability (0.5)")
    ax.axhline(y=0.3, color="orange", linestyle=":", alpha=0.4, label="Moderate (0.3)")

    # Legend for models
    legend_patches = [
        plt.Rectangle((0, 0), 1, 1, fc=colors[i], alpha=0.7, label=slug)
        for i, slug in enumerate(model_slugs)
    ]
    ax.legend(handles=legend_patches, loc="lower left")
    ax.set_ylim(-0.05, 1.05)

    fig.tight_layout()

    if save_path:
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
