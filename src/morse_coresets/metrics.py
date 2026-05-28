"""Evaluation metrics for landmark coreset experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors

from .core import (
    build_knn_graph,
    compute_morse_objects,
    covering_radius,
    disconnected_fraction,
)


def pair_sample(n: int, num_pairs: int, seed: int = 0) -> np.ndarray:
    """Sample ordered node pairs without self-pairs."""
    rng = np.random.default_rng(seed)
    a = rng.integers(0, n, size=num_pairs)
    b = rng.integers(0, n, size=num_pairs)
    mask = a != b
    return np.vstack([a[mask], b[mask]]).T.astype(int)


def detailed_geodesic_errors(
    X: np.ndarray,
    landmark_idx: np.ndarray,
    k_full: int = 12,
    k_land: int = 12,
    num_pairs: int = 900,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Return pair-level geodesic approximation errors.

    Full distances are shortest-path distances on the full kNN graph.
    Approximate distances attach endpoints to nearest landmarks and use
    shortest paths on the landmark kNN graph.
    """
    n = X.shape[0]
    landmarks = X[landmark_idx]
    m = landmarks.shape[0]

    full_graph = build_knn_graph(X, k=k_full, weighted=True)
    landmark_graph = build_knn_graph(landmarks, k=min(k_land, max(1, m - 1)), weighted=True)
    D_land = dijkstra(landmark_graph, directed=False, return_predecessors=False)

    nn = NearestNeighbors(n_neighbors=1).fit(landmarks)
    d_to_l, nearest = nn.kneighbors(X, return_distance=True)
    d_to_l = d_to_l[:, 0]
    nearest = nearest[:, 0]

    pairs = pair_sample(n, num_pairs=num_pairs, seed=seed)
    sources = np.unique(pairs[:, 0])
    D_full = dijkstra(full_graph, directed=False, indices=sources, return_predecessors=False)
    src_to_row = {int(src): row for row, src in enumerate(sources)}

    rows = []
    for i, j in pairs:
        i = int(i)
        j = int(j)

        d_full = float(D_full[src_to_row[i], j])
        if not np.isfinite(d_full) or d_full <= 0:
            continue

        ai = int(nearest[i])
        bj = int(nearest[j])
        d_mid = float(D_land[ai, bj])
        if not np.isfinite(d_mid):
            continue

        d_hat = float(d_to_l[i] + d_mid + d_to_l[j])
        rel = (d_hat - d_full) / d_full
        rows.append(
            {
                "i": i,
                "j": j,
                "d_full": d_full,
                "d_hat": d_hat,
                "stretch": d_hat / d_full,
                "rel_error": rel,
                "abs_rel_error": abs(rel),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        try:
            df["distance_bin"] = pd.qcut(
                df["d_full"], q=3, labels=["local", "meso", "global"], duplicates="drop"
            )
        except ValueError:
            df["distance_bin"] = "all"
    return df


def summarize_errors(df: pd.DataFrame) -> dict[str, float]:
    """Summarize pair-level geodesic errors."""
    if df.empty:
        return {
            "pairs_evaluated": 0,
            "mean_stretch": float("nan"),
            "mean_abs_rel_error": float("nan"),
            "median_abs_rel_error": float("nan"),
            "p90_abs_rel_error": float("nan"),
            "p95_abs_rel_error": float("nan"),
            "max_abs_rel_error": float("nan"),
            "local_median_abs_rel_error": float("nan"),
            "meso_median_abs_rel_error": float("nan"),
            "global_median_abs_rel_error": float("nan"),
        }

    out = {
        "pairs_evaluated": int(df.shape[0]),
        "mean_stretch": float(df["stretch"].mean()),
        "mean_abs_rel_error": float(df["abs_rel_error"].mean()),
        "median_abs_rel_error": float(df["abs_rel_error"].median()),
        "p90_abs_rel_error": float(df["abs_rel_error"].quantile(0.90)),
        "p95_abs_rel_error": float(df["abs_rel_error"].quantile(0.95)),
        "max_abs_rel_error": float(df["abs_rel_error"].max()),
    }

    for label in ["local", "meso", "global"]:
        sub = df[df.get("distance_bin", pd.Series(dtype=str)).astype(str) == label]
        out[f"{label}_median_abs_rel_error"] = (
            float(sub["abs_rel_error"].median()) if not sub.empty else float("nan")
        )

    return out


@dataclass(frozen=True)
class StructuralDiagnostics:
    """Structural diagnostics for a selected landmark set."""
    n_scc: int
    largest_scc: int
    singleton_frac: float
    mass_large_scc: float
    selected_large_scc_coverage: float
    selected_scc_mass_coverage: float
    top_boundary_recall_10pct: float
    mean_selected_boundary: float
    mean_all_boundary: float


def structural_diagnostics(
    X: np.ndarray,
    landmark_idx: np.ndarray,
    knn_k: int = 12,
    potential_kind: str = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: str = "all_downhill",
    min_large_scc: int = 30,
) -> StructuralDiagnostics:
    """Compute SCC and boundary-recall diagnostics."""
    objects = compute_morse_objects(
        X, knn_k=knn_k, potential_kind=potential_kind, tau=tau, eps=eps, flow_mode=flow_mode
    )
    sizes = np.bincount(objects.scc, minlength=objects.n_scc)
    largest = int(sizes.max()) if sizes.size else 0
    singleton_frac = float(np.mean(sizes == 1)) if sizes.size else 0.0

    large_labels = np.where(sizes >= min_large_scc)[0]
    mass_large = float(sizes[large_labels].sum() / X.shape[0]) if large_labels.size else 0.0

    selected_labels = np.unique(objects.scc[landmark_idx])
    selected_mass = float(sizes[selected_labels].sum() / X.shape[0]) if selected_labels.size else 0.0

    if large_labels.size:
        large_cov = float(np.intersect1d(large_labels, selected_labels).size / large_labels.size)
    else:
        large_cov = float("nan")

    n_top = max(1, int(round(0.10 * X.shape[0])))
    top_boundary_nodes = np.argsort(-objects.boundary)[:n_top]
    boundary_recall = float(np.intersect1d(top_boundary_nodes, landmark_idx).size / n_top)

    return StructuralDiagnostics(
        n_scc=int(objects.n_scc),
        largest_scc=largest,
        singleton_frac=singleton_frac,
        mass_large_scc=mass_large,
        selected_large_scc_coverage=large_cov,
        selected_scc_mass_coverage=selected_mass,
        top_boundary_recall_10pct=boundary_recall,
        mean_selected_boundary=float(np.mean(objects.boundary[landmark_idx])),
        mean_all_boundary=float(np.mean(objects.boundary)),
    )


def evaluate_landmarks(
    X: np.ndarray,
    landmark_idx: np.ndarray,
    k_full: int = 12,
    k_land: int = 12,
    num_pairs: int = 900,
    seed: int = 0,
    potential_kind: str = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: str = "all_downhill",
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate coverage, geodesic distortion, and structural diagnostics."""
    landmarks = X[landmark_idx]
    graph_land = build_knn_graph(landmarks, k=min(k_land, max(1, len(landmarks) - 1)), weighted=True)

    errors = detailed_geodesic_errors(
        X, landmark_idx, k_full=k_full, k_land=k_land, num_pairs=num_pairs, seed=seed
    )
    error_summary = summarize_errors(errors)
    diag = structural_diagnostics(
        X,
        landmark_idx,
        knn_k=k_full,
        potential_kind=potential_kind,
        tau=tau,
        eps=eps,
        flow_mode=flow_mode,
    )

    metrics = {
        "cover_radius": covering_radius(X, landmarks),
        "landmark_disconnected_fraction": disconnected_fraction(graph_land, directed=False),
        **error_summary,
        **diag.__dict__,
    }
    return metrics, errors
