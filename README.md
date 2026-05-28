# Morse-Seeded Coresets for Structure-Preserving Landmarking on kNN Graphs

This repository contains the experiment code for **Morse-Seeded Sampling on kNN Graphs**, a structure-aware landmark selection method for kNN graphs.

The goal is not merely to minimize Euclidean coverage error. The experiments ask whether coarse graph-dynamical structure, estimated through a directed density flow and strongly connected components (SCCs), can guide landmark selection toward recurrent or boundary regions while keeping farthest-first-level coverage.

## Core idea

Given a point cloud $X=\{x_i\}_{i=1}^n$, build a weighted kNN graph $G=(V,E)$. A landmark coreset is a subset


$$
L \subset V,\qquad |L|=m\ll n.
$$

The main poster setting uses $n=2500$, $m=250$, giving a **10× compression**.

We define a density potential


$$
\Phi(i)=\text{distance from } x_i \text{ to its } k\text{-th nearest neighbor}.
$$

A directed flow graph $G^\downarrow$ is built by adding $i\to j$ when $j\in\mathrm{kNN}(i)$ and either


$$
\Phi(j)\leq \Phi(i)
\quad\text{or}\quad
|\Phi(j)-\Phi(i)|\leq \varepsilon .
$$

SCCs of $G^\downarrow$ act as a discrete Morse-style proxy for recurrent regions. The main method, **MorseSeeded-FF**, chooses seed representatives from large SCCs using boundary score and then fills the remaining landmark budget with global farthest-first traversal.

## Repository layout

```text
.
├── src/morse_coresets/
│   ├── core.py          # graph construction and landmark selection algorithms
│   ├── data.py          # dataset builders
│   ├── metrics.py       # coverage, geodesic error, structural diagnostics
│   ├── plotting.py      # poster-ready figures
│   └── cli.py           # experiment command line interface
├── configs/
│   └── poster_config.json
├── scripts/
│   ├── run_quick.sh
│   ├── run_poster.sh
│   └── run_compression.sh
├── tests/
│   └── test_smoke.py
├── legacy/              # original scripts kept for provenance
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
git clone <your-repo-url>
cd morse-seeded-coresets

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -U pip
pip install -e .
```

## Quick smoke test

Use this before pushing or after cloning on a new machine:

```bash
python -m morse_coresets.cli --suite quick --out outputs/quick
```

Expected outputs:

```text
outputs/quick/
├── config.json
├── figures/
│   ├── metric_bars_swiss_roll.png
│   ├── scc_diagnostics_swiss_roll.png
│   └── selection_grid_swiss_roll.png
└── tables/
    ├── pair_errors_long.csv
    ├── results_by_seed.csv
    └── summary_by_dataset_method.csv
```

## Reproduce the poster results

Run the full multi-dataset experiment suite:

```bash
python -m morse_coresets.cli --suite poster --out outputs/poster_suite
```

Run the compression-budget sweep:

```bash
python -m morse_coresets.cli --suite compression --out outputs/compression_sweep
```

Or use the convenience scripts:

```bash
bash scripts/run_poster.sh
bash scripts/run_compression.sh
```

## Datasets

The built-in experiments use:

- Swiss Roll
- Two Moons
- Digits PCA
- Optional Blobs dataset for custom runs

These are generated from `scikit-learn`, so no external dataset download is needed. Because apparently one mercy was allowed.

## Methods compared

- `Random`
- `FarthestFirst`
- `KMeansCenters`
- `MorseSeeded-FF`
- `MorseStructural-FF`
- `MorseSCC-Coreset`

## Metrics

### Coverage radius


$$
r(L)=\max_{i\in V}\min_{\ell\in L}\|x_i-x_\ell\|_2.
$$

Lower is better.

### Landmark geodesic approximation

Let


$$
a(i)=\arg\min_{\ell\in L}\|x_i-x_\ell\|_2.
$$

Approximate full-graph geodesics by

$$
\widehat d_L(i,j)=
\|x_i-x_{a(i)}\|_2
+ d_{G_L}(a(i),a(j))
+ \|x_j-x_{a(j)}\|_2.
$$

Geodesic error is reported relative to the full kNN shortest-path distance:


$$
E_{\rm geo}(i,j)
=
\left|
\frac{\widehat d_L(i,j)-d_G(i,j)}{d_G(i,j)}
\right|.
$$

### Boundary recall at top 10%

Let $B_{10}$ be the top 10% of nodes ranked by SCC-boundary score. The recall is

$$
R_{10}(L)=\frac{|L\cap B_{10}|}{|B_{10}|}.
$$

Here, 10% refers to nodes ranked by boundary score, not the coreset size.

