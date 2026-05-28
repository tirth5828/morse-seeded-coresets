import numpy as np

from morse_coresets.core import get_method_indices
from morse_coresets.data import make_dataset
from morse_coresets.metrics import evaluate_landmarks


def test_smoke_selection_and_metrics():
    X, _ = make_dataset("moons", n=200, seed=0)
    methods = get_method_indices(
        X,
        m=25,
        seed=0,
        knn_k=8,
        eps=0.02,
        include_scc_ablation=False,
    )
    assert "MorseSeeded-FF" in methods
    assert methods["MorseSeeded-FF"].shape[0] == 25

    metrics, pairs = evaluate_landmarks(
        X,
        methods["MorseSeeded-FF"],
        k_full=8,
        k_land=8,
        num_pairs=50,
        seed=0,
    )
    assert metrics["cover_radius"] > 0
    assert metrics["pairs_evaluated"] > 0
    assert np.isfinite(metrics["median_abs_rel_error"])
    assert not pairs.empty
