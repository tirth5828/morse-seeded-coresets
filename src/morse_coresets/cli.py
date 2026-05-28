"""Command-line entry point for reproducible experiment suites."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .core import get_method_indices
from .data import make_dataset
from .metrics import evaluate_landmarks
from .plotting import save_compression_curves, save_metric_bars, save_scc_diagnostics, save_selection_grid


@dataclass(frozen=True)
class RunRow:
    dataset: str
    seed: int
    method: str
    n: int
    d: int
    m: int
    compression: float
    k_full: int
    k_land: int
    eps: float
    flow_mode: str
    runtime_sec: float
    cover_radius: float
    landmark_disconnected_fraction: float
    pairs_evaluated: int
    mean_stretch: float
    mean_abs_rel_error: float
    median_abs_rel_error: float
    p90_abs_rel_error: float
    p95_abs_rel_error: float
    max_abs_rel_error: float
    local_median_abs_rel_error: float
    meso_median_abs_rel_error: float
    global_median_abs_rel_error: float
    n_scc: int
    largest_scc: int
    singleton_frac: float
    mass_large_scc: float
    selected_large_scc_coverage: float
    selected_scc_mass_coverage: float
    top_boundary_recall_10pct: float
    mean_selected_boundary: float
    mean_all_boundary: float


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def apply_suite_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """Fill default parameters for named experiment suites."""
    if args.suite == "quick":
        args.datasets = ["swiss_roll"]
        args.seeds = [0]
        args.n = 800
        args.m = 80
        args.num_pairs = 150
        args.include_scc_ablation = False

    elif args.suite == "poster":
        args.datasets = ["swiss_roll", "moons", "digits"]
        args.seeds = [0, 1, 2]
        args.n = 2500
        args.m = 250
        args.num_pairs = 900
        args.include_scc_ablation = True

    elif args.suite == "compression":
        args.datasets = [args.datasets[0] if args.datasets else "swiss_roll"]
        args.seeds = [0, 1, 2]
        args.n = 2500
        args.num_pairs = 700
        args.include_scc_ablation = False
        if not args.m_values:
            args.m_values = [75, 125, 175, 250, 350]

    return args


def evaluate_method(
    dataset: str,
    X,
    method: str,
    idx,
    seed: int,
    m: int,
    args: argparse.Namespace,
) -> tuple[RunRow, pd.DataFrame]:
    """Evaluate one selected landmark set."""
    t0 = time.time()
    metrics, pair_errors = evaluate_landmarks(
        X,
        idx,
        k_full=args.knn_k,
        k_land=args.k_land,
        num_pairs=args.num_pairs,
        seed=seed,
        potential_kind=args.potential,
        tau=args.tau,
        eps=args.eps,
        flow_mode=args.flow_mode,
    )
    elapsed = time.time() - t0

    row = RunRow(
        dataset=dataset,
        seed=seed,
        method=method,
        n=int(X.shape[0]),
        d=int(X.shape[1]),
        m=int(m),
        compression=float(X.shape[0] / m),
        k_full=int(args.knn_k),
        k_land=int(args.k_land),
        eps=float(args.eps),
        flow_mode=args.flow_mode,
        runtime_sec=float(elapsed),
        **metrics,
    )

    pair_errors["dataset"] = dataset
    pair_errors["seed"] = seed
    pair_errors["method"] = method
    pair_errors["m"] = int(m)
    return row, pair_errors


def run_main_suite(args: argparse.Namespace) -> None:
    out = ensure_dir(args.out)
    fig_dir = ensure_dir(out / "figures")
    table_dir = ensure_dir(out / "tables")

    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")

    rows: list[RunRow] = []
    pair_error_frames: list[pd.DataFrame] = []

    for dataset in args.datasets:
        for seed in args.seeds:
            X, y = make_dataset(dataset, args.n, seed=seed)
            m = min(args.m, X.shape[0])

            print(f"\n[dataset={dataset}] seed={seed} n={X.shape[0]} d={X.shape[1]} m={m}")
            methods = get_method_indices(
                X,
                m=m,
                seed=seed,
                knn_k=args.knn_k,
                potential_kind=args.potential,
                tau=args.tau,
                eps=args.eps,
                flow_mode=args.flow_mode,
                include_scc_ablation=args.include_scc_ablation,
            )

            if seed == args.seeds[0]:
                save_selection_grid(X, y, methods, fig_dir / f"selection_grid_{dataset}.png", f"{dataset}: selected landmarks")
                save_scc_diagnostics(
                    X,
                    fig_dir / f"scc_diagnostics_{dataset}.png",
                    title=f"{dataset}: Morse/SCC diagnostics",
                    knn_k=args.knn_k,
                    potential_kind=args.potential,
                    tau=args.tau,
                    eps=args.eps,
                    flow_mode=args.flow_mode,
                )

            for method, idx in methods.items():
                row, pair_errors = evaluate_method(dataset, X, method, idx, seed, m, args)
                rows.append(row)
                pair_error_frames.append(pair_errors)
                print(
                    f"  {method:20s} cover={row.cover_radius:.4f} "
                    f"median={row.median_abs_rel_error:.4f} "
                    f"p95={row.p95_abs_rel_error:.4f} "
                    f"R10={row.top_boundary_recall_10pct:.3f}"
                )

    results = pd.DataFrame([asdict(row) for row in rows])
    pair_errors = pd.concat(pair_error_frames, ignore_index=True) if pair_error_frames else pd.DataFrame()

    results.to_csv(table_dir / "results_by_seed.csv", index=False)
    pair_errors.to_csv(table_dir / "pair_errors_long.csv", index=False)

    summary = results.groupby(["dataset", "method"], as_index=False).agg(
        cover_radius_mean=("cover_radius", "mean"),
        cover_radius_std=("cover_radius", "std"),
        median_abs_rel_error_mean=("median_abs_rel_error", "mean"),
        median_abs_rel_error_std=("median_abs_rel_error", "std"),
        p95_abs_rel_error_mean=("p95_abs_rel_error", "mean"),
        p95_abs_rel_error_std=("p95_abs_rel_error", "std"),
        max_abs_rel_error_mean=("max_abs_rel_error", "mean"),
        top_boundary_recall_10pct_mean=("top_boundary_recall_10pct", "mean"),
        selected_large_scc_coverage_mean=("selected_large_scc_coverage", "mean"),
        runtime_sec_mean=("runtime_sec", "mean"),
    )
    summary.to_csv(table_dir / "summary_by_dataset_method.csv", index=False)

    for dataset in results["dataset"].unique():
        save_metric_bars(
            results[results["dataset"] == dataset],
            fig_dir / f"metric_bars_{dataset}.png",
            f"{dataset}: method comparison across seeds",
        )

    print(f"\n[done] Results written to {out}")


def run_compression_suite(args: argparse.Namespace) -> None:
    out = ensure_dir(args.out)
    fig_dir = ensure_dir(out / "figures")
    table_dir = ensure_dir(out / "tables")

    (out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")

    dataset = args.datasets[0]
    rows: list[RunRow] = []

    for seed in args.seeds:
        X, _ = make_dataset(dataset, args.n, seed=seed)

        for m_value in args.m_values:
            m = min(int(m_value), X.shape[0])
            print(f"\n[compression] dataset={dataset} seed={seed} m={m}")
            methods = get_method_indices(
                X,
                m=m,
                seed=seed,
                knn_k=args.knn_k,
                potential_kind=args.potential,
                tau=args.tau,
                eps=args.eps,
                flow_mode=args.flow_mode,
                include_scc_ablation=False,
            )

            for method, idx in methods.items():
                row, _ = evaluate_method(dataset, X, method, idx, seed, m, args)
                rows.append(row)
                print(
                    f"  {method:20s} cover={row.cover_radius:.4f} "
                    f"median={row.median_abs_rel_error:.4f} R10={row.top_boundary_recall_10pct:.3f}"
                )

    results = pd.DataFrame([asdict(row) for row in rows])
    results.to_csv(table_dir / "compression_sweep.csv", index=False)
    save_compression_curves(results, fig_dir, dataset=dataset)
    print(f"\n[done] Compression sweep written to {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Morse/SCC-seeded landmark coreset experiments")
    parser.add_argument("--suite", choices=["quick", "poster", "compression", "custom"], default="quick")
    parser.add_argument("--out", type=Path, default=Path("outputs/morse_runs"))
    parser.add_argument("--datasets", nargs="+", default=["swiss_roll"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--n", type=int, default=2500)
    parser.add_argument("--m", type=int, default=250)
    parser.add_argument("--m-values", dest="m_values", nargs="+", type=int, default=[])
    parser.add_argument("--knn-k", dest="knn_k", type=int, default=12)
    parser.add_argument("--k-land", dest="k_land", type=int, default=12)
    parser.add_argument("--num-pairs", dest="num_pairs", type=int, default=900)
    parser.add_argument("--potential", choices=["knn_radius", "knn_mean"], default="knn_radius")
    parser.add_argument("--tau", type=float, default=0.0)
    parser.add_argument("--eps", type=float, default=0.02)
    parser.add_argument("--flow-mode", dest="flow_mode", choices=["all_downhill", "best_descent"], default="all_downhill")
    parser.add_argument("--include-scc-ablation", dest="include_scc_ablation", action="store_true")
    return apply_suite_defaults(parser.parse_args())


def main() -> None:
    args = parse_args()
    if args.suite == "compression":
        run_compression_suite(args)
    else:
        run_main_suite(args)


if __name__ == "__main__":
    main()
