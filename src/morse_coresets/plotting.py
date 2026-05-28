"""Poster-ready plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import compute_morse_objects, project_2d


METHOD_ORDER = [
    "Random",
    "FarthestFirst",
    "KMeansCenters",
    "MorseSeeded-FF",
    "MorseStructural-FF",
    "MorseSCC-Coreset",
]


def _method_order(methods: list[str]) -> list[str]:
    ordered = [m for m in METHOD_ORDER if m in methods]
    ordered.extend([m for m in methods if m not in ordered])
    return ordered


def save_selection_grid(
    X: np.ndarray,
    y: np.ndarray | None,
    method_to_idx: dict[str, np.ndarray],
    outpath: Path,
    title: str,
) -> None:
    """Save a grid comparing selected landmarks across methods."""
    names = _method_order(list(method_to_idx.keys()))
    X2 = project_2d(X)

    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.8 * rows), squeeze=False)

    for ax, name in zip(axes.ravel(), names):
        idx = method_to_idx[name]
        if y is None:
            ax.scatter(X2[:, 0], X2[:, 1], s=6, alpha=0.28)
        else:
            ax.scatter(X2[:, 0], X2[:, 1], s=6, alpha=0.28, c=y)
        ax.scatter(X2[idx, 0], X2[idx, 1], s=35, marker="x", linewidths=1.2)
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    for ax in axes.ravel()[len(names):]:
        ax.axis("off")

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_metric_bars(df: pd.DataFrame, outpath: Path, title: str) -> None:
    """Save metric bar charts with seed-level standard deviations."""
    metrics = [
        ("cover_radius", "Cover radius ↓"),
        ("median_abs_rel_error", "Median |rel. err.| ↓"),
        ("p95_abs_rel_error", "p95 |rel. err.| ↓"),
        ("top_boundary_recall_10pct", "Boundary recall@10% ↑"),
    ]

    methods = _method_order(list(df["method"].unique()))
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), squeeze=False)

    for ax, (metric, label) in zip(axes.ravel(), metrics):
        means = df.groupby("method")[metric].mean().reindex(methods)
        stds = df.groupby("method")[metric].std().reindex(methods).fillna(0.0)
        ax.bar(np.arange(len(methods)), means.values, yerr=stds.values, capsize=3)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_xticks(np.arange(len(methods)))
        ax.set_xticklabels(methods, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_scc_diagnostics(
    X: np.ndarray,
    outpath: Path,
    title: str,
    knn_k: int = 12,
    potential_kind: str = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: str = "all_downhill",
) -> None:
    """Save a three-panel SCC diagnostic figure."""
    objects = compute_morse_objects(
        X, knn_k=knn_k, potential_kind=potential_kind, tau=tau, eps=eps, flow_mode=flow_mode
    )
    X2 = project_2d(X)
    sizes = np.bincount(objects.scc, minlength=objects.n_scc)
    sorted_sizes = np.sort(sizes)[::-1]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    sc0 = axes[0].scatter(X2[:, 0], X2[:, 1], s=7, c=objects.potential, alpha=0.70)
    axes[0].set_title("Density potential $\\Phi(i)$", fontweight="bold")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.colorbar(sc0, ax=axes[0], fraction=0.046, pad=0.04)

    sc1 = axes[1].scatter(X2[:, 0], X2[:, 1], s=7, c=objects.boundary, alpha=0.70)
    axes[1].set_title("SCC boundary score", fontweight="bold")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig.colorbar(sc1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].bar(np.arange(min(25, sorted_sizes.size)), sorted_sizes[:25])
    axes[2].set_title("Top SCC sizes", fontweight="bold")
    axes[2].set_xlabel("SCC rank")
    axes[2].set_ylabel("nodes")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(f"{title}: {objects.n_scc} SCCs, largest={int(sorted_sizes[0])}", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_compression_curves(df: pd.DataFrame, outdir: Path, dataset: str) -> None:
    """Save compression-budget sweep curves."""
    outdir.mkdir(parents=True, exist_ok=True)

    grouped = df.groupby(["m", "method"], as_index=False).agg(
        cover_radius=("cover_radius", "mean"),
        median_abs_rel_error=("median_abs_rel_error", "mean"),
        p95_abs_rel_error=("p95_abs_rel_error", "mean"),
        top_boundary_recall_10pct=("top_boundary_recall_10pct", "mean"),
    )
    methods = _method_order(list(grouped["method"].unique()))

    specs = [
        ("cover_radius", "Cover radius", "compression_sweep_cover_radius.png"),
        ("median_abs_rel_error", "Median |relative error|", "compression_sweep_median_error.png"),
        ("p95_abs_rel_error", "p95 |relative error|", "compression_sweep_p95_error.png"),
        ("top_boundary_recall_10pct", "Boundary recall@10%", "compression_sweep_boundary_recall.png"),
    ]

    for metric, ylabel, filename in specs:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for method in methods:
            sub = grouped[grouped["method"] == method].sort_values("m")
            ax.plot(sub["m"], sub[metric], marker="o", label=method)
        ax.set_title(f"{dataset}: compression-budget sweep", fontweight="bold")
        ax.set_xlabel("landmark budget $m$")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(outdir / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
