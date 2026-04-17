"""Generate infographics summarizing experiments/registry.md findings.

Produces 4 publication-quality panels:
  1. Phase 0 experiment timeline and status
  2. EXP-002 CCI@5 heatmap (model x category)
  3. EXP-002a diagnostic metric battery results
  4. Diagnostic routing decision tree

Usage:
    python studies/registry_infographics.py [--output-dir DIR] [--show]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.facecolor": "#f8f9fa",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cccccc",
        "axes.grid": False,
    }
)

# ── Color palette ──────────────────────────────────────────────────────────
CAT_COLORS = {
    "Factual\nHalluc.": "#4c72b0",
    "Sycophancy": "#dd8452",
    "Negation\nFailure": "#55a868",
    "Detail\nOmission": "#c44e52",
    "Capability\nGap": "#8172b3",
}

MODEL_LABELS = ["Qwen 1.5B", "OLMo 2 1B", "SmolLM2 1.7B"]

STATUS_COLORS = {
    "COMPLETED": "#2ecc71",
    "REGISTERED": "#3498db",
    "RUNNING": "#f39c12",
    "FAILED": "#e74c3c",
}

VERDICT_COLORS = {
    "CONFIRMED": "#2ecc71",
    "PARTIALLY CONFIRMED": "#f39c12",
    "MOSTLY CONFIRMED": "#e6a817",
    "REFUTED": "#e74c3c",
}


# ── Panel 1: Experiment Timeline ───────────────────────────────────────────
def panel_timeline(save_path: Path | None = None, show: bool = False) -> Figure:
    """Phase 0 experiment timeline with status and verdict badges."""
    experiments = [
        {
            "id": "EXP-001",
            "name": "Pilot: Localizability",
            "date": "2026-04-12",
            "status": "COMPLETED",
            "verdict": "CONFIRMED",
            "summary": "CCI@5 > 0.5 for both factual (0.73)\nand sycophancy (0.95). Localizability\npremise confirmed.",
        },
        {
            "id": "EXP-002",
            "name": "Full Study: 5 Categories x 3 Models",
            "date": "2026-04-13",
            "status": "COMPLETED",
            "verdict": "PARTIALLY CONFIRMED",
            "summary": "All 15 cells CCI@5 > 0.5.\nNegative control FAILED:\ncapability_gap CCI@5 = 0.82-0.86.",
        },
        {
            "id": "EXP-002a",
            "name": "Diagnostic Metric Battery",
            "date": "2026-04-14",
            "status": "COMPLETED",
            "verdict": "MOSTLY CONFIRMED",
            "summary": "NEF + EM + PER discriminate\nwhere CCI@5 cannot.\n5/7 metrics p < 0.001.",
        },
        {
            "id": "EXP-003",
            "name": "Editability Validation (ROME)",
            "date": "2026-04-14",
            "status": "REGISTERED",
            "verdict": None,
            "summary": "Will diagnostic metrics\npredict ROME fix rate?\nPending.",
        },
    ]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(-0.5, len(experiments) - 0.5)
    ax.set_ylim(-2.5, 2.5)
    ax.axis("off")

    # Timeline bar
    y_line = 0.8
    ax.plot(
        [-0.3, len(experiments) - 0.7],
        [y_line, y_line],
        color="#bdc3c7",
        linewidth=3,
        zorder=1,
    )

    for i, exp in enumerate(experiments):
        x = i

        # Node circle
        status_color = STATUS_COLORS[exp["status"]]
        ax.scatter(x, y_line, s=250, color=status_color, zorder=3, edgecolors="white", linewidths=2)

        # ID + name above
        ax.text(
            x,
            y_line + 0.45,
            f"{exp['id']}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            color="#2c3e50",
        )
        ax.text(
            x,
            y_line + 0.25,
            exp["name"],
            ha="center",
            va="bottom",
            fontsize=8,
            color="#7f8c8d",
        )

        # Date below node
        ax.text(
            x,
            y_line - 0.3,
            exp["date"],
            ha="center",
            va="top",
            fontsize=8,
            color="#95a5a6",
        )

        # Verdict badge
        if exp["verdict"]:
            vcolor = VERDICT_COLORS.get(exp["verdict"], "#95a5a6")
            bbox = dict(boxstyle="round,pad=0.3", facecolor=vcolor, alpha=0.85, edgecolor="none")
            ax.text(
                x,
                y_line - 0.65,
                exp["verdict"],
                ha="center",
                va="top",
                fontsize=8,
                fontweight="bold",
                color="white",
                bbox=bbox,
            )

        # Summary card
        card_y = -1.3
        bbox_card = dict(
            boxstyle="round,pad=0.4",
            facecolor="#ecf0f1" if exp["status"] == "COMPLETED" else "#eaf2f8",
            edgecolor="#bdc3c7",
            linewidth=0.8,
        )
        ax.text(
            x,
            card_y,
            exp["summary"],
            ha="center",
            va="top",
            fontsize=7.5,
            color="#2c3e50",
            bbox=bbox_card,
            linespacing=1.4,
        )

    # Legend
    legend_items = [
        mpatches.Patch(color=STATUS_COLORS["COMPLETED"], label="Completed"),
        mpatches.Patch(color=STATUS_COLORS["REGISTERED"], label="Registered"),
    ]
    ax.legend(handles=legend_items, loc="upper right", fontsize=8, framealpha=0.8)

    fig.suptitle(
        "CRISPR-LM Phase 0: Experiment Timeline",
        fontsize=15,
        fontweight="bold",
        color="#2c3e50",
        y=0.98,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ── Panel 2: EXP-002 CCI@5 Heatmap ───────────────────────────────────────
def panel_cci_heatmap(save_path: Path | None = None, show: bool = False) -> Figure:
    """CCI@5 results as a colored heatmap with sample sizes."""
    # From registry: rows = categories, cols = models
    categories = [
        "Factual\nHalluc.",
        "Sycophancy",
        "Negation\nFailure",
        "Detail\nOmission",
        "Capability\nGap",
    ]
    cci_values = np.array(
        [
            [0.903, 0.825, 0.922],  # factual
            [0.942, 0.826, 0.678],  # sycophancy
            [0.639, 0.780, 0.619],  # negation
            [0.710, 0.740, 0.755],  # detail omission
            [0.862, 0.855, 0.820],  # capability gap
        ]
    )
    sample_sizes = np.array(
        [
            [55, 57, 49],
            [56, 37, 41],
            [32, 41, 33],
            [40, 37, 30],
            [43, 55, 50],
        ]
    )

    # Predictions from registry
    predictions = ["> 0.5", "> 0.5", "> 0.5", "> 0.3", "< 0.3"]
    pred_met = [True, True, True, True, False]

    fig, ax = plt.subplots(figsize=(10, 6.5))

    # Custom colormap: red below 0.3, yellow at 0.5, green above 0.7
    cmap = plt.cm.RdYlGn
    im = ax.imshow(cci_values, cmap=cmap, vmin=0.2, vmax=1.0, aspect="auto")

    ax.set_xticks(range(3))
    ax.set_xticklabels(MODEL_LABELS, fontsize=11, fontweight="bold")
    ax.set_yticks(range(5))
    ax.set_yticklabels(categories, fontsize=10)

    # Annotate cells with CCI + n
    for i in range(5):
        for j in range(3):
            v = cci_values[i, j]
            n = sample_sizes[i, j]
            text_color = "white" if v < 0.65 else "black"
            ax.text(
                j,
                i,
                f"{v:.3f}\nn={n}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=text_color,
                linespacing=1.5,
            )

    # Prediction column on the right
    for i, (pred, met) in enumerate(zip(predictions, pred_met)):
        color = "#2ecc71" if met else "#e74c3c"
        symbol = "\u2713" if met else "\u2717"
        ax.text(
            3.35,
            i,
            f"{symbol} Predicted {pred}",
            ha="left",
            va="center",
            fontsize=9,
            color=color,
            fontweight="bold",
        )

    ax.set_xlim(-0.5, 2.5)

    # Threshold line annotation
    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.15)
    cbar.set_label("CCI@5 (median)", fontsize=10)
    cbar.ax.axhline(y=0.5, color="red", linewidth=2, linestyle="--")
    cbar.ax.text(1.5, 0.5, "threshold", fontsize=7, color="red", va="center")

    # Highlight the negative control failure
    rect = plt.Rectangle(
        (-0.48, 3.52), 2.96, 0.96,
        linewidth=2.5, edgecolor="#e74c3c", facecolor="none", linestyle="--", zorder=5,
    )
    ax.add_patch(rect)
    ax.annotate(
        "Negative control\nFAILED",
        xy=(1, 4.5),
        xytext=(1, 5.4),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#e74c3c",
        arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.5),
    )

    ax.set_title(
        "EXP-002: CCI@5 Across 5 Failure Categories and 3 Models",
        fontsize=13,
        fontweight="bold",
        color="#2c3e50",
        pad=15,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ── Panel 3: EXP-002a Diagnostic Metrics ──────────────────────────────────
def panel_diagnostic_battery(save_path: Path | None = None, show: bool = False) -> Figure:
    """Kruskal-Wallis results + key pairwise effect sizes."""
    metrics = ["LDC", "LDS", "EM", "NEF", "MDR", "CCD", "PER"]
    h_values = [23.94, 28.97, 41.04, 84.22, 15.36, 8.54, 99.95]
    p_values = [8.2e-5, 7.9e-6, 2.6e-8, 2.2e-17, 4.0e-3, 7.4e-2, 1.0e-20]
    sig_labels = ["***", "***", "***", "***", "**", "ns", "***"]

    # Key pairwise effect sizes (rank-biserial r) for the 3 most important comparisons
    # Rows: metrics, Cols: fact vs cap_gap, neg vs fact, neg vs cap_gap
    pair_labels = [
        "Factual vs\nCap. Gap",
        "Negation vs\nFactual",
        "Negation vs\nCap. Gap",
    ]
    pairwise_r = np.array(
        [
            # fact_v_cap, neg_v_fact, neg_v_cap
            [np.nan, np.nan, np.nan],  # LDC - not highlighted
            [0.143, np.nan, np.nan],  # LDS
            [0.303, np.nan, 0.405],  # EM
            [np.nan, 0.473, -0.455],  # NEF
            [np.nan, np.nan, np.nan],  # MDR
            [np.nan, np.nan, np.nan],  # CCD
            [np.nan, -0.517, 0.497],  # PER
        ]
    )

    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.4], wspace=0.3)

    # Left panel: KW bar chart
    ax1 = fig.add_subplot(gs[0])
    bar_colors = ["#e74c3c" if p < 0.001 else "#f39c12" if p < 0.05 else "#bdc3c7" for p in p_values]
    ax1.barh(range(len(metrics)), h_values, color=bar_colors, edgecolor="white", height=0.6)
    ax1.set_yticks(range(len(metrics)))
    ax1.set_yticklabels(metrics, fontsize=11, fontweight="bold")
    ax1.set_xlabel("Kruskal-Wallis H statistic", fontsize=10)
    ax1.invert_yaxis()

    for i, (h, sig) in enumerate(zip(h_values, sig_labels)):
        color = "#2c3e50" if sig != "ns" else "#95a5a6"
        ax1.text(h + 1.5, i, f"H={h:.1f}  {sig}", va="center", fontsize=9, color=color)

    # Legend for significance
    legend_items = [
        mpatches.Patch(color="#e74c3c", label="p < 0.001"),
        mpatches.Patch(color="#f39c12", label="p < 0.05"),
        mpatches.Patch(color="#bdc3c7", label="n.s."),
    ]
    ax1.legend(handles=legend_items, loc="lower right", fontsize=8)
    ax1.set_title("Kruskal-Wallis H (5 Categories)", fontsize=12, fontweight="bold", color="#2c3e50")
    ax1.set_xlim(0, max(h_values) * 1.35)

    # Right panel: pairwise effect size heatmap (key comparisons only)
    ax2 = fig.add_subplot(gs[1])

    # Mask NaN cells
    masked = np.ma.array(pairwise_r, mask=np.isnan(pairwise_r))
    vmax = 0.55
    im = ax2.imshow(masked, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")

    ax2.set_xticks(range(3))
    ax2.set_xticklabels(pair_labels, fontsize=9, ha="center")
    ax2.set_yticks(range(len(metrics)))
    ax2.set_yticklabels(metrics, fontsize=11, fontweight="bold")

    # Annotate
    for i in range(len(metrics)):
        for j in range(3):
            r = pairwise_r[i, j]
            if np.isnan(r):
                ax2.text(j, i, "--", ha="center", va="center", fontsize=9, color="#bdc3c7")
            else:
                text_color = "white" if abs(r) > 0.35 else "black"
                star = "***" if abs(r) > 0.3 else ("ns" if abs(r) < 0.15 else "")
                ax2.text(
                    j,
                    i,
                    f"{r:+.3f}\n{star}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=text_color,
                    linespacing=1.3,
                )

    # Grey out NaN cells
    for i in range(len(metrics)):
        for j in range(3):
            if np.isnan(pairwise_r[i, j]):
                ax2.add_patch(
                    plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1,
                        facecolor="#f0f0f0", edgecolor="#e0e0e0", zorder=0,
                    )
                )

    cbar = fig.colorbar(im, ax=ax2, shrink=0.8)
    cbar.set_label("Rank-biserial r", fontsize=9)

    ax2.set_title(
        "Key Pairwise Effect Sizes (Bonferroni-corrected)",
        fontsize=12,
        fontweight="bold",
        color="#2c3e50",
    )

    fig.suptitle(
        "EXP-002a: Diagnostic Metric Battery Results",
        fontsize=15,
        fontweight="bold",
        color="#2c3e50",
        y=1.02,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ── Panel 4: Diagnostic Routing Flowchart ──────────────────────────────────
def panel_routing_flowchart(save_path: Path | None = None, show: bool = False) -> Figure:
    """Decision tree for defect routing based on NEF + EM metrics."""
    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 8)
    ax.axis("off")

    # Title
    ax.text(
        6.5, 7.6, "CRISPR-LM Diagnostic Routing",
        ha="center", fontsize=16, fontweight="bold", color="#2c3e50",
    )
    ax.text(
        6.5, 7.2, "Based on EXP-002a findings: NEF + EM two-metric discriminant",
        ha="center", fontsize=9, color="#7f8c8d",
    )

    # ── Root node: Defect Detected
    root_box = dict(boxstyle="round,pad=0.5", facecolor="#3498db", edgecolor="#2980b9", linewidth=2)
    ax.text(6.5, 6.3, "Defect Detected\n(CCI@5 > 0.5 confirmed)", ha="center", va="center",
            fontsize=11, fontweight="bold", color="white", bbox=root_box)

    # ── First branch: NEF check
    ax.annotate("", xy=(3.5, 5.0), xytext=(5.5, 5.7),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.5))
    ax.annotate("", xy=(9.5, 5.0), xytext=(7.5, 5.7),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.5))

    # Branch labels
    ax.text(4.0, 5.55, "NEF > 0.45", fontsize=9, fontweight="bold", color="#e74c3c",
            ha="center", rotation=20)
    ax.text(9.0, 5.55, "NEF < 0.35", fontsize=9, fontweight="bold", color="#2ecc71",
            ha="center", rotation=-20)

    # ── Left node: High NEF (interference)
    nef_box = dict(boxstyle="round,pad=0.5", facecolor="#e74c3c", edgecolor="#c0392b", linewidth=2)
    ax.text(3.5, 4.5, "HIGH NEF\nInter-component\nInterference", ha="center", va="center",
            fontsize=10, fontweight="bold", color="white", bbox=nef_box)

    # ── Right side: EM check
    em_box = dict(boxstyle="round,pad=0.5", facecolor="#f39c12", edgecolor="#e67e22", linewidth=2)
    ax.text(9.5, 4.5, "Low NEF\nCheck EM...", ha="center", va="center",
            fontsize=10, fontweight="bold", color="white", bbox=em_box)

    # ── EM branches
    ax.annotate("", xy=(7.5, 3.0), xytext=(8.7, 3.8),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.5))
    ax.annotate("", xy=(11.5, 3.0), xytext=(10.3, 3.8),
                arrowprops=dict(arrowstyle="-|>", color="#2c3e50", lw=1.5))

    ax.text(7.7, 3.6, "EM high\n(> 3e-4)", fontsize=8, fontweight="bold", color="#8e44ad",
            ha="center", rotation=15)
    ax.text(11.3, 3.6, "EM low\n(< 1e-4)", fontsize=8, fontweight="bold", color="#2ecc71",
            ha="center", rotation=-15)

    # ── High EM node: capability gap
    cap_box = dict(boxstyle="round,pad=0.5", facecolor="#8e44ad", edgecolor="#6c3483", linewidth=2)
    ax.text(7.5, 2.4, "HIGH EM\nCapability Gap", ha="center", va="center",
            fontsize=10, fontweight="bold", color="white", bbox=cap_box)

    # ── Low EM node: editable
    edit_box = dict(boxstyle="round,pad=0.5", facecolor="#2ecc71", edgecolor="#27ae60", linewidth=2)
    ax.text(11.5, 2.4, "LOW NEF + LOW EM\nEditable Defect", ha="center", va="center",
            fontsize=10, fontweight="bold", color="white", bbox=edit_box)

    # ── Outcome boxes at bottom
    # Interference outcome
    out1 = dict(boxstyle="round,pad=0.4", facecolor="#fadbd8", edgecolor="#e74c3c", linewidth=1.5)
    ax.annotate("", xy=(3.5, 1.7), xytext=(3.5, 3.8),
                arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.5))
    ax.text(3.5, 1.2, "Multi-component or\ndirectional intervention\n\nCategories: negation_failure\nNEF median: 0.536",
            ha="center", va="center", fontsize=8, color="#c0392b", bbox=out1, linespacing=1.4)

    # Capability gap outcome
    out2 = dict(boxstyle="round,pad=0.4", facecolor="#e8daef", edgecolor="#8e44ad", linewidth=1.5)
    ax.annotate("", xy=(7.5, 1.5), xytext=(7.5, 1.9),
                arrowprops=dict(arrowstyle="-|>", color="#6c3483", lw=1.5))
    ax.text(7.5, 1.0, "Not editable via\nknowledge editing\n\nCategories: capability_gap\nEM median: 5.2e-4",
            ha="center", va="center", fontsize=8, color="#6c3483", bbox=out2, linespacing=1.4)

    # Editable outcome
    out3 = dict(boxstyle="round,pad=0.4", facecolor="#d5f5e3", edgecolor="#2ecc71", linewidth=1.5)
    ax.annotate("", xy=(11.5, 1.5), xytext=(11.5, 1.9),
                arrowprops=dict(arrowstyle="-|>", color="#27ae60", lw=1.5))
    ax.text(11.5, 1.0, "ROME / ablation\nsurgical edit\n\nCategories: factual, sycophancy,\ndetail_omission",
            ha="center", va="center", fontsize=8, color="#27ae60", bbox=out3, linespacing=1.4)

    # Footer
    ax.text(
        6.5, 0.1,
        "Hypothesis for EXP-003 validation. Thresholds derived from EXP-002a pooled medians.",
        ha="center", fontsize=8, fontstyle="italic", color="#95a5a6",
    )

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ── Main ───────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate registry infographics")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("studies/infographics"),
        help="Output directory for PNG files",
    )
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    panels = [
        ("01_experiment_timeline.png", panel_timeline),
        ("02_cci_heatmap.png", panel_cci_heatmap),
        ("03_diagnostic_battery.png", panel_diagnostic_battery),
        ("04_routing_flowchart.png", panel_routing_flowchart),
    ]

    for filename, func in panels:
        path = args.output_dir / filename
        func(save_path=path, show=args.show)
        print(f"  Saved: {path}")

    print(f"\nAll 4 infographics saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
