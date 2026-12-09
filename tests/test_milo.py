"""Tests for nsclc_pbmc.milo (06 L1c). The pertpy equality test runs only where pertpy is installed (scpbmc_milo)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from nsclc_pbmc import milo


def _knn(n=400, d=5, k=15, seed=0):
    """Two Gaussian blobs, scanpy neighbours (exact kNN, umap connectivities)."""
    import anndata as ad
    import scanpy as sc

    rng = np.random.default_rng(seed)
    x = np.vstack([rng.normal(0, 1, (n // 2, d)), rng.normal(4, 1, (n // 2, d))]).astype(np.float32)
    a = ad.AnnData(np.zeros((n, 1), dtype=np.float32))
    a.obs_names = [f"c{i}" for i in range(n)]
    a.obsm["X_e"] = x
    sc.pp.neighbors(a, n_neighbors=k, use_rep="X_e", random_state=0, transformer="sklearn")
    return a


def test_spatial_fdr_unweighted_is_bh():
    from scipy.stats import false_discovery_control

    p = np.array([0.01, 0.04, 0.03, 0.5, 0.2])
    assert np.allclose(milo.spatial_fdr(p, np.ones(5)), false_discovery_control(p, method="bh"))


def test_spatial_fdr_weights_and_nan():
    p = np.array([0.01, np.nan, 0.02, 0.9])
    kth = np.array([1.0, 1.0, 0.5, 2.0])            # weights 1, -, 2, 0.5 (sum 3.5)
    out = milo.spatial_fdr(p, kth)
    assert np.isnan(out[1])
    # sorted p 0.01 (w 1), 0.02 (w 2), 0.9 (w 0.5): 3.5*p/cumsum(w) = 0.035, 0.02333, 0.9 -> cummin from the end
    assert np.allclose(out[[0, 2, 3]], [0.02333333, 0.02333333, 0.9])


def test_spatial_fdr_zero_distance_gets_zero_weight():
    out = milo.spatial_fdr(np.array([0.01, 0.02]), np.array([0.0, 1.0]))
    assert np.all(np.isfinite(out)) and np.all(out <= 1)


def test_choose_k_and_grid():
    assert milo.k_grid(30, 10, 100) == [30, 40, 50, 60, 70, 80, 90, 100]
    assert milo.choose_k({30: 80, 40: 120, 50: 150, 60: 190}, n_patients=28, factor=5) == (50, True)
    assert milo.choose_k({30: 80, 40: 120}, n_patients=28, factor=5) == (40, False)
    with pytest.raises(ValueError):
        milo.k_grid(110, 10, 100)


def test_nhoods_counts_annotation():
    a = _knn()
    nh, idx, kth = milo.make_nhoods(a.obsp["connectivities"], a.obsp["distances"], a.obsm["X_e"], 0.1, seed=0)
    assert nh.shape[0] == a.n_obs and nh.shape[1] == len(idx) <= 40
    assert np.all(np.diff(idx) > 0) and np.all(kth > 0)
    assert set(np.unique(nh.data)) == {1}
    sizes = milo.nhood_sizes(nh)
    assert np.all(sizes >= 14)                       # at least the k - 1 neighbours of the index cell
    sample = pd.Series(np.repeat(["s1", "s2", "s3", "s4"], a.n_obs // 4), index=a.obs_names)
    cnt = milo.count_nhoods(nh, sample, [f"n{i}" for i in range(len(idx))])
    assert list(cnt.index) == ["s1", "s2", "s3", "s4"]
    assert np.array_equal(cnt.sum(axis=0).to_numpy(), sizes)
    blob = pd.Series(np.where(np.arange(a.n_obs) < a.n_obs // 2, "A", "B"), index=a.obs_names)
    ann = milo.annotate_nhoods(nh, blob)
    assert np.all(ann["label_frac"] > 0.9)          # blobs are well separated
    assert np.array_equal(ann["label"].to_numpy(), np.where(idx < a.n_obs // 2, "A", "B"))


def test_same_as_pertpy():
    pt = pytest.importorskip("pertpy")
    a = _knn()
    nh, idx, kth = milo.make_nhoods(a.obsp["connectivities"], a.obsp["distances"], a.obsm["X_e"], 0.1, seed=3)
    b = a.copy()
    b.uns["neighbors"]["params"]["use_rep"] = "X_e"
    pt.tl.Milo().make_nhoods(b, prop=0.1, seed=3)
    assert np.array_equal(np.flatnonzero(b.obs["nhood_ixs_refined"].to_numpy() == 1), idx)
    assert (sp.csr_matrix(b.obsm["nhoods"]) != nh).nnz == 0
    assert np.allclose(b.obs["nhood_kth_distance"].to_numpy()[idx], kth)
    rng = np.random.default_rng(0)
    p = rng.uniform(size=len(idx))
    import anndata as ad

    s = ad.AnnData(np.zeros((1, len(idx))))
    s.var["kth_distance"] = kth
    s.var["PValue"] = p
    pt.tl.Milo()._graph_spatial_fdr(s)
    assert np.allclose(s.var["SpatialFDR"].to_numpy(), milo.spatial_fdr(p, kth))
