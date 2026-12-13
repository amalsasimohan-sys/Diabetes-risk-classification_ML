"""Matplotlib/seaborn figure builders with one consistent visual style."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import COLORS, TARGET_COL, TARGET_LABELS

FONT_STACK = ["Inter", "Helvetica Neue", "Arial", "sans-serif"]

plt.rcParams.update(
    {
        "figure.facecolor": COLORS["surface"],
        "axes.facecolor": COLORS["surface"],
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["muted"],
        "axes.titlecolor": COLORS["ink"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 14,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.8,
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "figure.dpi": 130,
    }
)

CLASS_COLORS = {0: COLORS["primary"], 1: COLORS["accent"]}
MODEL_COLORS = ["#0F766E", "#C2410C", "#0E7490", "#7C3AED", "#A16207"]


def _empty(ax, message: str) -> None:
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        color=COLORS["muted"],
        fontsize=10,
        transform=ax.transAxes,
    )
    ax.set_axis_off()


def target_balance(frame: pd.DataFrame) -> plt.Figure:
    """Donut of class proportions."""
    counts = frame[TARGET_COL].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.grid(False)
    wedges, _ = ax.pie(
        counts.values,
        colors=[CLASS_COLORS[i] for i in counts.index],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.34, "edgecolor": COLORS["surface"], "linewidth": 2},
    )
    total = int(counts.sum())
    ax.text(
        0,
        0.08,
        f"{total:,}",
        ha="center",
        va="center",
        fontsize=18,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(0, -0.18, "patients", ha="center", va="center", fontsize=9, color=COLORS["muted"])
    labels = [
        f"{TARGET_LABELS[i]}  {counts[i] / total:.0%}" for i in counts.index
    ]
    ax.legend(
        wedges,
        labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        handlelength=0.9,
        handleheight=0.9,
    )
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def feature_histogram(frame: pd.DataFrame, column: str, highlight: float | None = None) -> plt.Figure:
    """Overlapping density histograms split by outcome, with an optional marker."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for label in (0, 1):
        subset = frame.loc[frame[TARGET_COL] == label, column]
        ax.hist(
            subset,
            bins=28,
            alpha=0.55,
            color=CLASS_COLORS[label],
            label=TARGET_LABELS[label],
            edgecolor="none",
            density=True,
        )
    sns.kdeplot(
        data=frame,
        x=column,
        hue=TARGET_COL,
        palette=CLASS_COLORS,
        ax=ax,
        linewidth=1.6,
        legend=False,
        common_norm=False,
    )
    if highlight is not None:
        ax.axvline(highlight, color=COLORS["ink"], linestyle="--", linewidth=1.4, label="this patient")
    ax.set_xlabel(column.replace("_", " "))
    ax.set_ylabel("density")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def category_split(frame: pd.DataFrame, column: str) -> plt.Figure:
    """Stacked proportion of outcomes per category."""
    counts = pd.crosstab(frame[column], frame[TARGET_COL], normalize="index")
    counts = counts.reindex(columns=[0, 1], fill_value=0)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    bottom = np.zeros(len(counts))
    for label in (0, 1):
        ax.bar(
            counts.index.astype(str),
            counts[label].values,
            bottom=bottom,
            color=CLASS_COLORS[label],
            label=TARGET_LABELS[label],
            width=0.55,
        )
        bottom += counts[label].values
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of patients")
    ax.set_xlabel(column.replace("_", " "))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    fig.tight_layout()
    return fig


def box_by_outcome(frame: pd.DataFrame, column: str) -> plt.Figure:
    """Distribution of a numeric feature per outcome."""
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    sns.boxplot(
        data=frame,
        x=TARGET_COL,
        y=column,
        hue=TARGET_COL,
        palette=CLASS_COLORS,
        legend=False,
        width=0.45,
        linewidth=1.1,
        ax=ax,
    )
    ax.set_xticks([0, 1], [TARGET_LABELS[0], TARGET_LABELS[1]])
    ax.set_xlabel("")
    ax.set_ylabel(column.replace("_", " "))
    fig.tight_layout()
    return fig


def correlation_heatmap(frame: pd.DataFrame, columns: list[str]) -> plt.Figure:
    """Lower-triangle Pearson correlation matrix."""
    corr = frame[columns].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(7.6, 6.0))
    ax.grid(False)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cmap="RdYlBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        linecolor=COLORS["surface"],
        cbar_kws={"shrink": 0.62, "label": "correlation"},
        ax=ax,
    )
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def model_comparison(table: pd.DataFrame) -> plt.Figure:
    """Grouped bars of accuracy / CV accuracy / ROC AUC per model."""
    metrics = ["Test accuracy", "CV accuracy", "ROC AUC"]
    positions = np.arange(len(table))
    width = 0.24
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for index, metric in enumerate(metrics):
        ax.bar(
            positions + (index - 1) * width,
            table[metric].values,
            width=width * 0.92,
            color=MODEL_COLORS[index],
            label=metric,
        )
    ax.set_xticks(positions, table["Model"].values, fontsize=8)
    ax.set_ylabel("score")
    lower = max(0.0, float(table[metrics].values.min()) - 0.08)
    ax.set_ylim(lower, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.tight_layout()
    return fig


def confusion(confusion: np.ndarray, title: str) -> plt.Figure:
    """2x2 confusion matrix with counts and row percentages."""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.grid(False)
    totals = confusion.sum(axis=1, keepdims=True)
    shares = np.divide(confusion, totals, out=np.zeros_like(confusion, dtype=float), where=totals != 0)
    annotations = [
        [f"{confusion[i, j]:,}\n{shares[i, j]:.0%}" for j in range(2)] for i in range(2)
    ]
    sns.heatmap(
        confusion,
        annot=np.array(annotations),
        fmt="",
        cmap="BuGn",
        cbar=False,
        square=True,
        linewidths=1.5,
        linecolor=COLORS["surface"],
        xticklabels=[TARGET_LABELS[0], TARGET_LABELS[1]],
        yticklabels=[TARGET_LABELS[0], TARGET_LABELS[1]],
        annot_kws={"fontsize": 11, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(title, fontsize=10, pad=10)
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def roc_curves(results: dict) -> plt.Figure:
    """All ROC curves on one axis, plus the chance diagonal."""
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for index, result in enumerate(results.values()):
        ax.plot(
            result.fpr,
            result.tpr,
            linewidth=1.8,
            color=MODEL_COLORS[index % len(MODEL_COLORS)],
            label=f"{result.name} ({result.roc_auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=COLORS["muted"])
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


def importance_bars(frame: pd.DataFrame, title: str) -> plt.Figure:
    """Horizontal ranked bars for feature importance / coefficients."""
    top = frame.head(12).iloc[::-1]
    height = max(2.6, 0.32 * len(top) + 1.1)
    fig, ax = plt.subplots(figsize=(6.0, height))
    palette = sns.light_palette(COLORS["primary"], n_colors=len(top) + 2)[2:]
    ax.barh(top["feature"].str.replace("_", " "), top["value"], color=palette, height=0.62)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("relative contribution")
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    return fig


def risk_curve(frame: pd.DataFrame, column: str, bins: int = 10) -> plt.Figure:
    """Diabetes rate across quantile buckets of one feature."""
    buckets = pd.qcut(frame[column], q=bins, duplicates="drop")
    grouped = (
        frame.groupby(buckets, observed=True)[TARGET_COL]
        .agg(["mean", "count"])
        .reset_index(drop=True)
    )
    positions = np.arange(len(grouped))
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot(positions, grouped["mean"], color=COLORS["accent"], linewidth=2, marker="o", markersize=5)
    ax.fill_between(positions, grouped["mean"], color=COLORS["accent"], alpha=0.12)
    ax.axhline(
        frame[TARGET_COL].mean(),
        linestyle="--",
        linewidth=1,
        color=COLORS["muted"],
        label="cohort average",
    )
    ax.set_xticks(positions, [f"{i + 1}" for i in positions])
    ax.set_xlabel(f"{column.replace('_', ' ')} decile, low to high")
    ax.set_ylabel("diabetes rate")
    ax.set_ylim(0, max(0.6, float(grouped["mean"].max()) * 1.25))
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig
