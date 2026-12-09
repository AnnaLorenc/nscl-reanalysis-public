"""Milo neighbourhood differential abundance (06 L1c): neighbourhoods, counts, annotation, spatial FDR.

Same algorithm as pertpy 1.0.3 `Milo.make_nhoods` / `count_nhoods` / `annotate_nhoods` / `_graph_spatial_fdr`
(itself a port of miloR), rewritten so that it scales: pertpy scans the whole graph once per index cell (minutes to
hours at ~200,000 cells); here each index cell reads only its own row of the CSR graph. Equality with pertpy is
checked in tests/test_milo.py (skipped when pertpy is not installed; run it in the `scpbmc_milo` environment).
No pertpy import here, so the main L1c path runs in `scpbmc`.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd
import scipy.sparse as sp


def make_nhoods(connectivities, distances, x: np.ndarray, prop: float, seed: int):
    """Neighbourhoods with refined sampling (Gut et al. / miloR; pertpy `make_nhoods`).

    1. `round(n * prop)` random cells (Python `random.sample`, seeded as pertpy);
    2. each is moved to the cell, among its graph neighbours, closest to the median position of those neighbours in
       `x` (the embedding used for the graph); duplicates are dropped;
    3. neighbourhood of an index cell = its neighbours in the kNN graph (non-zero `connectivities`; the index cell
       itself is not included, as in pertpy).

    Returns (nhoods, index_cells, kth_distance): `nhoods` cells x neighbourhoods (CSR, 0/1), `index_cells` (positions
    of the index cells, sorted), `kth_distance` (largest kNN distance of each index cell; spatial FDR weight).
    """
    g = sp.csr_matrix(connectivities, copy=True)
    g.eliminate_zeros()
    g.data[:] = 1
    g.sort_indices()
    n = g.shape[0]
    random.seed(seed)
    start = sorted(random.sample(range(n), k=int(np.round(n * prop))))
    refined = np.empty(len(start), dtype=np.int64)
    for i, v in enumerate(start):
        nn = g.indices[g.indptr[v]:g.indptr[v + 1]]
        pos = np.median(x[nn], axis=0)
        refined[i] = nn[np.argmin(((x[nn] - pos) ** 2).sum(axis=1))]
    index_cells = np.unique(refined)
    nhoods = g[:, index_cells].tocsr()
    d = sp.csr_matrix(distances)[index_cells]
    kth = d.max(axis=1).toarray().ravel()
    return nhoods, index_cells, kth


def nhood_sizes(nhoods) -> np.ndarray:
    """Number of cells in each neighbourhood."""
    return np.asarray(nhoods.sum(axis=0)).ravel().astype(int)


def count_nhoods(nhoods, sample: pd.Series, nhood_ids: list[str]) -> pd.DataFrame:
    """Cells per sample x neighbourhood (rows = samples, sorted)."""
    d = pd.get_dummies(sample.astype(str))
    m = sp.csr_matrix(nhoods).T @ sp.csr_matrix(d.to_numpy(dtype=np.float64))
    return pd.DataFrame(np.asarray(m.todense()).T.astype(np.int64), index=d.columns, columns=nhood_ids)


def annotate_nhoods(nhoods, labels: pd.Series) -> pd.DataFrame:
    """Majority label of each neighbourhood and its fraction (pertpy `annotate_nhoods`)."""
    d = pd.get_dummies(labels.astype(str))
    c = np.asarray((sp.csr_matrix(nhoods).T @ sp.csr_matrix(d.to_numpy(dtype=np.float64))).todense())
    frac = c / c.sum(axis=1, keepdims=True)
    return pd.DataFrame({"label": d.columns[frac.argmax(axis=1)], "label_frac": frac.max(axis=1)})


def spatial_fdr(pvalues, kth_distance) -> np.ndarray:
    """Weighted Benjamini-Hochberg with weight 1 / kth distance (miloR `graphSpatialFDR`, pertpy). NaN p-values
    (neighbourhoods not tested) stay NaN and are not counted."""
    p = np.asarray(pvalues, dtype=float)
    with np.errstate(divide="ignore"):
        w = 1.0 / np.asarray(kth_distance, dtype=float)
    w[~np.isfinite(w)] = 0.0
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    po, wo = p[ok], w[ok]
    o = np.argsort(po, kind="stable")
    with np.errstate(divide="ignore"):   # leading zero weights give inf, removed by the cumulative minimum
        adj = wo.sum() * po[o] / np.cumsum(wo[o])
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(len(po))
    res[o] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def choose_k(median_size_by_k: dict[int, float], n_patients: int, factor: float) -> tuple[int, bool]:
    """Smallest k whose median neighbourhood size is >= factor x n_patients (miloR vignette rule). Returns (k, met);
    if no k meets the rule, the largest k and False."""
    target = factor * n_patients
    for k in sorted(median_size_by_k):
        if median_size_by_k[k] >= target:
            return k, True
    return max(median_size_by_k), False


def k_grid(start: int, step: int, k_max: int) -> list[int]:
    """k values tried in order: start, start + step, ..., up to k_max."""
    if start > k_max or step <= 0:
        raise ValueError(f"bad k grid: start {start}, step {step}, max {k_max}")
    return list(range(start, k_max + 1, step))
