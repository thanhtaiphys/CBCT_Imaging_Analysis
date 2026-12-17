"""Publication-grade scientific visualizations for MV-CBCT NTCP and EAR analyses.

Features:
- Pure Matplotlib implementation (zero Seaborn version-breakage risk)
- Colorblind-safe palettes (ColorBrewer RdBu / Okabe-Ito)
- Accurate physical/probability axis labels (explicitly distinguishes 0-1 vs %)
- Jittered individual patient overlays over grouped boxplots for transparent cohort reporting
- Clean figure metadata (`Author: Thanh Tai Duong`)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROTOCOL_PALETTE: dict[str, str] = {"5MU": "#2166AC", "10MU": "#B2182B"}
AGE_GROUP_PALETTE: dict[str, str] = {"<40": "#D55E00", "40-60": "#0072B2", ">60": "#009E73"}


def _style_axis(ax: plt.Axes) -> None:
    """Apply clean publication-grade typography and minimal spines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#1e293b", labelsize=10)


def _save_figure(fig: plt.Figure, output_path: str | Path, dpi: int = 300) -> Path:
    """Save figure with clean author metadata and close handle to prevent leaks."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    meta: dict[str, str] | None = None
    if suffix == ".png":
        meta = {"Author": "Thanh Tai Duong", "Software": "CBCT_Imaging_Analysis"}
    elif suffix == ".pdf":
        meta = {"Author": "Thanh Tai Duong", "Creator": "Thanh Tai Duong"}
    fig.savefig(out, dpi=dpi, bbox_inches="tight", metadata=meta)
    plt.close(fig)
    return out


def plot_protocol_boxplot(
    data: pd.DataFrame,
    y_variable: str,
    title: str,
    ylabel: str,
    output_path: str | Path,
    *,
    figsize: tuple[float, float] = (10.5, 6.2),
    rotate_xticks: int = 0,
    log_scale: bool = False,
    show_points: bool = True,
    dpi: int = 300,
) -> Path:
    """Create a publication-ready grouped boxplot comparing 5 MU and 10 MU protocols."""
    if data.empty or y_variable not in data.columns or "ROI" not in data.columns or "Plan" not in data.columns:
        plot_df = pd.DataFrame(columns=["ROI", "Plan", y_variable])
    else:
        plot_df = data.dropna(subset=[y_variable]).copy()
        if log_scale:
            plot_df = plot_df[plot_df[y_variable] > 0]

    fig, ax = plt.subplots(figsize=figsize)
    rois = list(dict.fromkeys(plot_df["ROI"].tolist()))
    plans = [p for p in ("5MU", "10MU") if p in set(plot_df["Plan"].tolist())]
    if not plans:
        plans = list(dict.fromkeys(plot_df["Plan"].tolist()))

    rng = np.random.default_rng(2025)
    offsets = np.linspace(-0.18, 0.18, len(plans)) if len(plans) > 1 else [0.0]
    box_width = 0.30 if len(plans) > 1 else 0.45

    legend_handles = []
    for p_idx, plan in enumerate(plans):
        color = PROTOCOL_PALETTE.get(plan, "#475569")
        positions = []
        series_list = []
        for r_idx, roi in enumerate(rois):
            vals = (
                plot_df[(plot_df["ROI"] == roi) & (plot_df["Plan"] == plan)][y_variable]
                .astype(float)
                .to_numpy()
            )
            if vals.size > 0:
                positions.append(r_idx + offsets[p_idx])
                series_list.append(vals)

        if not series_list:
            continue

        bp = ax.boxplot(
            series_list,
            positions=positions,
            widths=box_width,
            patch_artist=True,
            showfliers=not show_points,
            medianprops={"color": "#ffffff", "linewidth": 1.8},
            whiskerprops={"color": "#334155", "linewidth": 1.1},
            capprops={"color": "#334155", "linewidth": 1.1},
            boxprops={"facecolor": color, "edgecolor": "#1e293b", "alpha": 0.82, "linewidth": 1.0},
        )
        legend_handles.append(bp["boxes"][0])

        if show_points:
            for pos, vals in zip(positions, series_list, strict=True):
                jitter = rng.uniform(-0.07, 0.07, size=vals.size)
                ax.scatter(
                    np.full(vals.size, pos) + jitter,
                    vals,
                    color=color,
                    edgecolors="#0f172a",
                    linewidths=0.45,
                    s=20,
                    alpha=0.72,
                    zorder=4,
                )

    if rois:
        ax.set_xticks(range(len(rois)))
        ax.set_xticklabels(rois)
        ax.set_xlim(-0.6, len(rois) - 0.4)

    if log_scale:
        ax.set_yscale("log")
        ax.grid(True, which="both", axis="y", linestyle="--", linewidth=0.5, alpha=0.55)
    else:
        ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.5, alpha=0.55)

    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14, color="#0f172a")
    ax.set_xlabel("Organ at Risk (ROI)", fontsize=11, fontweight="semibold", color="#0f172a")
    ax.set_ylabel(ylabel, fontsize=11, fontweight="semibold", color="#0f172a")

    if rotate_xticks:
        ax.tick_params(axis="x", rotation=rotate_xticks)
        for lbl in ax.get_xticklabels():
            lbl.set_horizontalalignment("right")

    if legend_handles:
        ax.legend(legend_handles, plans, title="CBCT Protocol", frameon=True, loc="best")

    _style_axis(ax)
    fig.tight_layout()
    return _save_figure(fig, output_path, dpi=dpi)


def plot_age_stratified_ear(
    age_group_summary: pd.DataFrame,
    title: str,
    output_path: str | Path,
    *,
    figsize: tuple[float, float] = (11.5, 5.8),
    dpi: int = 300,
) -> Path:
    """Create a colorblind-safe grouped barplot of mean EAR stratified by patient age."""
    fig, ax = plt.subplots(figsize=figsize)
    age_order = ["<40", "40-60", ">60"]

    if not age_group_summary.empty:
        # Aggregate mean across protocols per (ROI, Age_Group) if both 5MU & 10MU exist
        agg = (
            age_group_summary.groupby(["ROI", "Age_Group"], observed=True)["mean"]
            .mean()
            .reset_index()
        )
        rois = list(dict.fromkeys(agg["ROI"].tolist()))
        present_groups = [g for g in age_order if g in set(agg["Age_Group"].astype(str).tolist())]

        x = np.arange(len(rois), dtype=float)
        n_grp = max(1, len(present_groups))
        bar_w = 0.72 / n_grp

        for idx, grp in enumerate(present_groups):
            sub = agg[agg["Age_Group"].astype(str) == grp].set_index("ROI")["mean"]
            heights = [float(sub.get(r, 0.0)) for r in rois]
            offset = (idx - (n_grp - 1) / 2.0) * bar_w
            ax.bar(
                x + offset,
                heights,
                width=bar_w * 0.92,
                label=grp,
                color=AGE_GROUP_PALETTE.get(grp, "#64748b"),
                edgecolor="#1e293b",
                linewidth=0.65,
                alpha=0.88,
            )

        ax.set_xticks(x)
        ax.set_xticklabels(rois)
        ax.legend(title="Age Group (years)", frameon=True, loc="best")

    ax.set_axisbelow(True)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.55)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14, color="#0f172a")
    ax.set_xlabel("Organ at Risk (ROI)", fontsize=11, fontweight="semibold", color="#0f172a")
    ax.set_ylabel(
        "Mean EAR (cases / 10,000 person-years)", fontsize=11, fontweight="semibold", color="#0f172a"
    )
    _style_axis(ax)
    fig.tight_layout()
    return _save_figure(fig, output_path, dpi=dpi)
