"""Dataset builders used by the experiment suites."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import load_digits, make_blobs, make_moons, make_swiss_roll
from sklearn.decomposition import PCA


def standardize(X: np.ndarray) -> np.ndarray:
    """Column-standardize a matrix with numerical safety."""
    return (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)


def make_dataset(name: str, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray | None]:
    """Create one of the benchmark datasets."""
    rng = np.random.default_rng(seed)

    if name == "swiss_roll":
        X, color = make_swiss_roll(n_samples=n, noise=0.05, random_state=seed)
        return standardize(X.astype(float)), color

    if name == "moons":
        X, labels = make_moons(n_samples=n, noise=0.08, random_state=seed)
        return standardize(X.astype(float)), labels

    if name == "blobs":
        X, labels = make_blobs(n_samples=n, centers=6, cluster_std=1.1, random_state=seed)
        return standardize(X.astype(float)), labels

    if name == "digits":
        digits = load_digits()
        X = digits.data.astype(float)
        y = digits.target.astype(int)

        if n < X.shape[0]:
            idx = rng.choice(X.shape[0], size=n, replace=False)
            X = X[idx]
            y = y[idx]

        X = standardize(X)
        X = PCA(n_components=min(30, X.shape[1]), random_state=seed).fit_transform(X)
        return X.astype(float), y

    raise ValueError(f"Unknown dataset: {name}")
