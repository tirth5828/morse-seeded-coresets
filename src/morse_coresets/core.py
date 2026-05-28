"""
Core algorithms for Morse/SCC-seeded landmark selection on kNN graphs.

The central idea is to expose coarse graph structure through a directed
density flow, summarize recurrent/transition regions by strongly connected
components (SCCs), and use these regions to seed or bias landmark selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


PotentialKind = Literal["knn_radius", "knn_mean"]
FlowMode = Literal["all_downhill", "best_descent"]
SeedMode = Literal["boundary", "core"]


def set_seed(seed: int) -> None:
    """Set NumPy's legacy RNG seed for deterministic compatibility."""
    np.random.seed(seed)


def minmax01(values: np.ndarray) -> np.ndarray:
    """Scale values to [0, 1], safely handling constant arrays."""
    values = np.asarray(values, dtype=float)
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    if hi - lo < 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def project_2d(X: np.ndarray, seed: int = 0) -> np.ndarray:
    """Project points to 2D for plotting."""
    if X.shape[1] == 2:
        return X.copy()
    return PCA(n_components=2, random_state=seed).fit_transform(X)


def build_knn_graph(X: np.ndarray, k: int, weighted: bool = True) -> csr_matrix:
    """
    Build a symmetrized kNN graph.

    Parameters
    ----------
    X:
        Point cloud of shape (n, d).
    k:
        Number of nearest neighbors, excluding self.
    weighted:
        If True, edge weights are Euclidean distances. If False, all
        nonzero edges have weight 1.
    """
    n = X.shape[0]
    k = min(k, max(1, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dists, idx = nn.kneighbors(X, return_distance=True)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for i in range(n):
        for pos in range(1, k + 1):
            j = int(idx[i, pos])
            w = float(dists[i, pos]) if weighted else 1.0
            rows.extend([i, j])
            cols.extend([j, i])
            data.extend([w, w])

    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    graph.sum_duplicates()
    return graph


def disconnected_fraction(graph: csr_matrix, directed: bool = False) -> float:
    """Fraction of nodes outside the largest connected component."""
    n = graph.shape[0]
    n_comp, labels = connected_components(
        graph, directed=directed, connection="weak", return_labels=True
    )
    if n_comp <= 1:
        return 0.0
    counts = np.bincount(labels, minlength=n_comp)
    return float(1.0 - counts.max() / n)


def covering_radius(X: np.ndarray, landmarks: np.ndarray) -> float:
    """Maximum Euclidean distance from any point to its nearest landmark."""
    nn = NearestNeighbors(n_neighbors=1).fit(landmarks)
    distances, _ = nn.kneighbors(X, return_distance=True)
    return float(np.max(distances[:, 0]))


def compute_potential(
    X: np.ndarray,
    k: int,
    kind: PotentialKind = "knn_radius",
) -> np.ndarray:
    """
    Compute a local-density potential.

    Lower values indicate denser local neighborhoods.

    - ``knn_radius``: distance to the k-th nearest neighbor.
    - ``knn_mean``: mean distance to the first k nearest neighbors.
    """
    n = X.shape[0]
    k = min(k, max(1, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dists, _ = nn.kneighbors(X, return_distance=True)
    neigh = dists[:, 1:]

    if kind == "knn_radius":
        return neigh[:, -1].astype(float)
    if kind == "knn_mean":
        return np.mean(neigh, axis=1).astype(float)

    raise ValueError(f"Unknown potential kind: {kind}")


def build_directed_flow_graph(
    X: np.ndarray,
    k: int,
    potential: np.ndarray,
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: FlowMode = "all_downhill",
) -> csr_matrix:
    """
    Build a directed flow graph from a scalar potential.

    ``all_downhill`` adds edges to neighbors with sufficiently lower potential,
    plus plateau edges for near-equal potential values.

    ``best_descent`` connects each point only to its best lower-potential
    neighbor, plus plateau edges.
    """
    n = X.shape[0]
    k = min(k, max(1, n - 1))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    dists, idx = nn.kneighbors(X, return_distance=True)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for i in range(n):
        phi_i = float(potential[i])

        # Near-equal-potential edges create plateau recurrence.
        if eps > 0:
            for pos in range(1, k + 1):
                j = int(idx[i, pos])
                if abs(float(potential[j]) - phi_i) <= eps:
                    rows.append(i)
                    cols.append(j)
                    data.append(float(dists[i, pos]))

        if flow_mode == "all_downhill":
            for pos in range(1, k + 1):
                j = int(idx[i, pos])
                if float(potential[j]) <= phi_i - tau:
                    rows.append(i)
                    cols.append(j)
                    data.append(float(dists[i, pos]))

        elif flow_mode == "best_descent":
            neigh = idx[i, 1 : k + 1]
            jbest = int(neigh[np.argmin(potential[neigh])])
            if float(potential[jbest]) <= phi_i - tau:
                rows.append(i)
                cols.append(jbest)
                data.append(float(np.linalg.norm(X[i] - X[jbest])))
        else:
            raise ValueError(f"Unknown flow_mode: {flow_mode}")

    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    graph.sum_duplicates()
    return graph


def scc_labels(graph: csr_matrix) -> tuple[int, np.ndarray]:
    """Return SCC count and node-to-SCC labels."""
    n_comp, labels = connected_components(
        graph, directed=True, connection="strong", return_labels=True
    )
    return int(n_comp), labels.astype(int)


def boundary_scores(knn_graph: csr_matrix, scc: np.ndarray) -> np.ndarray:
    """
    Boundary score for each node.

    b(i) = fraction of kNN neighbors that belong to a different SCC.
    """
    graph = knn_graph.tocsr()
    n = graph.shape[0]
    scores = np.zeros(n, dtype=float)

    for i in range(n):
        start, end = graph.indptr[i], graph.indptr[i + 1]
        neighbors = graph.indices[start:end]
        if neighbors.size == 0:
            continue
        scores[i] = np.mean(scc[neighbors] != scc[i])

    return scores


@dataclass(frozen=True)
class MorseObjects:
    """Reusable graph objects for Morse/SCC diagnostics."""
    knn_graph: csr_matrix
    potential: np.ndarray
    flow_graph: csr_matrix
    n_scc: int
    scc: np.ndarray
    boundary: np.ndarray


def compute_morse_objects(
    X: np.ndarray,
    knn_k: int = 12,
    potential_kind: PotentialKind = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: FlowMode = "all_downhill",
) -> MorseObjects:
    """Compute the kNN graph, directed flow, SCCs, and boundary scores."""
    knn_graph = build_knn_graph(X, k=knn_k, weighted=True)
    potential = compute_potential(X, k=knn_k, kind=potential_kind)
    flow_graph = build_directed_flow_graph(
        X, k=knn_k, potential=potential, tau=tau, eps=eps, flow_mode=flow_mode
    )
    n_scc, scc = scc_labels(flow_graph)
    boundary = boundary_scores(knn_graph, scc)
    return MorseObjects(knn_graph, potential, flow_graph, n_scc, scc, boundary)


def farthest_first(
    X: np.ndarray,
    m: int,
    seed: int = 0,
    init_idx: np.ndarray | None = None,
) -> np.ndarray:
    """
    Vectorized greedy farthest-first traversal.

    If ``init_idx`` is supplied, traversal starts from that set.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    m = min(m, n)

    if m >= n:
        return np.arange(n, dtype=int)

    if init_idx is None or len(init_idx) == 0:
        chosen = [int(rng.integers(0, n))]
    else:
        chosen = list(np.unique(np.asarray(init_idx, dtype=int)))
        chosen = [idx for idx in chosen if 0 <= idx < n]

    min_d2 = np.full(n, np.inf, dtype=float)
    for idx in chosen:
        d2 = np.sum((X - X[idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    min_d2[chosen] = -np.inf

    while len(chosen) < m:
        nxt = int(np.nanargmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((X - X[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[chosen] = -np.inf

    return np.asarray(chosen[:m], dtype=int)


def random_coreset(n: int, m: int, seed: int = 0) -> np.ndarray:
    """Uniform random landmark selection without replacement."""
    rng = np.random.default_rng(seed)
    return rng.choice(n, size=min(m, n), replace=False).astype(int)


def kmeans_coreset(X: np.ndarray, m: int, seed: int = 0) -> np.ndarray:
    """Select nearest data points to k-means centers."""
    m = min(m, X.shape[0])
    km = KMeans(n_clusters=m, n_init=10, random_state=seed)
    km.fit(X)
    nn = NearestNeighbors(n_neighbors=1).fit(X)
    _, idx = nn.kneighbors(km.cluster_centers_, return_distance=True)
    return idx[:, 0].astype(int)


def pick_scc_seeds(
    scc: np.ndarray,
    boundary: np.ndarray,
    potential: np.ndarray,
    max_seeds: int = 20,
    mass_cover: float = 0.95,
    min_scc_size: int = 30,
    seed_mode: SeedMode = "boundary",
) -> np.ndarray:
    """
    Pick one representative from large SCCs until enough mass is covered.

    ``boundary`` selects the highest SCC-boundary-score node.
    ``core`` selects the lowest-potential node.
    """
    n = scc.shape[0]
    labels, counts = np.unique(scc, return_counts=True)
    order = np.argsort(-counts)

    seeds: list[int] = []
    covered = 0

    for pos in order:
        label = int(labels[pos])
        size = int(counts[pos])
        if size < min_scc_size:
            continue

        nodes = np.where(scc == label)[0]
        if seed_mode == "boundary":
            pick = int(nodes[np.argmax(boundary[nodes])])
        elif seed_mode == "core":
            pick = int(nodes[np.argmin(potential[nodes])])
        else:
            raise ValueError(f"Unknown seed_mode: {seed_mode}")

        seeds.append(pick)
        covered += size

        if len(seeds) >= max_seeds or covered / n >= mass_cover:
            break

    return np.asarray(seeds, dtype=int)


def morse_seeded_ff(
    X: np.ndarray,
    m: int,
    knn_k: int = 12,
    potential_kind: PotentialKind = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: FlowMode = "all_downhill",
    seed_mode: SeedMode = "boundary",
    max_seeds: int = 20,
    mass_cover: float = 0.95,
    min_scc_size: int = 30,
    seed: int = 0,
) -> np.ndarray:
    """
    MorseSeeded-FF: SCC-aware initialization followed by global farthest-first.
    """
    objects = compute_morse_objects(
        X, knn_k=knn_k, potential_kind=potential_kind, tau=tau, eps=eps, flow_mode=flow_mode
    )
    seeds = pick_scc_seeds(
        objects.scc,
        objects.boundary,
        objects.potential,
        max_seeds=max_seeds,
        mass_cover=mass_cover,
        min_scc_size=min_scc_size,
        seed_mode=seed_mode,
    )
    return farthest_first(X, m=m, seed=seed, init_idx=seeds)


def morse_structural_ff(
    X: np.ndarray,
    m: int,
    knn_k: int = 12,
    potential_kind: PotentialKind = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: FlowMode = "all_downhill",
    beta_boundary: float = 0.75,
    gamma_small_scc: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """
    Priority-weighted farthest-first.

    score(i) = d(i, L)^2 * [1 + beta * boundary(i) + gamma * rarity(SCC(i))]
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    m = min(m, n)

    objects = compute_morse_objects(
        X, knn_k=knn_k, potential_kind=potential_kind, tau=tau, eps=eps, flow_mode=flow_mode
    )
    scc_sizes = np.bincount(objects.scc, minlength=objects.n_scc).astype(float)
    rarity = 1.0 / np.sqrt(np.maximum(scc_sizes[objects.scc], 1.0))
    priority = 1.0 + beta_boundary * minmax01(objects.boundary) + gamma_small_scc * minmax01(rarity)

    seeds = pick_scc_seeds(
        objects.scc,
        objects.boundary,
        objects.potential,
        max_seeds=20,
        mass_cover=0.95,
        min_scc_size=30,
        seed_mode="boundary",
    )
    if seeds.size == 0:
        seeds = np.asarray([int(rng.integers(0, n))], dtype=int)

    chosen = list(np.unique(seeds).astype(int))
    min_d2 = np.full(n, np.inf, dtype=float)
    for idx in chosen:
        d2 = np.sum((X - X[idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    min_d2[chosen] = -np.inf

    while len(chosen) < m:
        scores = min_d2 * priority
        nxt = int(np.nanargmax(scores))
        chosen.append(nxt)
        d2 = np.sum((X - X[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
        min_d2[chosen] = -np.inf

    return np.asarray(chosen[:m], dtype=int)


def morse_scc_coreset(
    X: np.ndarray,
    m: int,
    knn_k: int = 12,
    potential_kind: PotentialKind = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: FlowMode = "all_downhill",
    min_scc_size: int = 5,
    boundary_bonus_frac: float = 0.10,
    seed: int = 0,
) -> np.ndarray:
    """
    Per-SCC budget ablation.

    This method intentionally allocates budget across SCC groups before
    filling any remaining slots by farthest-first. It is useful as an
    ablation, not necessarily as the strongest production selector.
    """
    objects = compute_morse_objects(
        X, knn_k=knn_k, potential_kind=potential_kind, tau=tau, eps=eps, flow_mode=flow_mode
    )
    scc = objects.scc
    boundary = objects.boundary
    n = X.shape[0]
    m = min(m, n)

    labels, counts = np.unique(scc, return_counts=True)
    weights = []
    groups = []

    for label, count in zip(labels, counts):
        nodes = np.where(scc == label)[0]
        if count < min_scc_size:
            continue
        score = float(count / n) + 0.5 * float(np.mean(boundary[nodes]))
        groups.append(nodes)
        weights.append(score)

    if not groups:
        return farthest_first(X, m=m, seed=seed)

    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    budgets = np.maximum(1, np.floor(weights * m).astype(int))

    while budgets.sum() > m:
        pos = int(np.argmax(budgets))
        if budgets[pos] > 1:
            budgets[pos] -= 1
        else:
            break

    while budgets.sum() < m:
        budgets[int(np.argmax(weights))] += 1

    selected: list[int] = []
    for nodes, budget in zip(groups, budgets):
        budget = min(int(budget), nodes.size)
        if budget <= 0:
            continue
        local_start = int(np.argmax(boundary[nodes]))
        local = farthest_first(X[nodes], m=budget, seed=seed, init_idx=np.asarray([local_start]))
        selected.extend(nodes[local].tolist())

    selected = list(dict.fromkeys(selected))

    # Optional boundary bonus.
    bonus = min(int(round(boundary_bonus_frac * m)), m - len(selected))
    if bonus > 0:
        remaining = np.setdiff1d(np.arange(n), np.asarray(selected, dtype=int), assume_unique=False)
        selected.extend(remaining[np.argsort(-boundary[remaining])[:bonus]].tolist())

    return farthest_first(X, m=m, seed=seed, init_idx=np.asarray(selected, dtype=int))


def get_method_indices(
    X: np.ndarray,
    m: int,
    seed: int,
    knn_k: int = 12,
    potential_kind: PotentialKind = "knn_radius",
    tau: float = 0.0,
    eps: float = 0.02,
    flow_mode: FlowMode = "all_downhill",
    include_scc_ablation: bool = True,
) -> Dict[str, np.ndarray]:
    """Compute all landmark sets used in the paper/poster experiments."""
    methods: Dict[str, np.ndarray] = {
        "Random": random_coreset(X.shape[0], m, seed=seed),
        "FarthestFirst": farthest_first(X, m=m, seed=seed),
        "KMeansCenters": kmeans_coreset(X, m=m, seed=seed),
        "MorseSeeded-FF": morse_seeded_ff(
            X, m=m, knn_k=knn_k, potential_kind=potential_kind,
            tau=tau, eps=eps, flow_mode=flow_mode, seed=seed,
        ),
        "MorseStructural-FF": morse_structural_ff(
            X, m=m, knn_k=knn_k, potential_kind=potential_kind,
            tau=tau, eps=eps, flow_mode=flow_mode, seed=seed,
        ),
    }
    if include_scc_ablation:
        methods["MorseSCC-Coreset"] = morse_scc_coreset(
            X, m=m, knn_k=knn_k, potential_kind=potential_kind,
            tau=tau, eps=eps, flow_mode=flow_mode, seed=seed,
        )
    return methods
