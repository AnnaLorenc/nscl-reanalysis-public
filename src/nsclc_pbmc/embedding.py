"""HVG selection with named gene-exclusion sets (used by 03, 04), embeddings, clustering scans
and the comparisons of 03 §3.3."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import adjusted_rand_score


def resolve_gene_set(var_names, spec: dict) -> list[str]:
    """Genes of one set present in var_names: explicit `genes` plus anchored regex `patterns`."""
    names = pd.Index(var_names)
    hit = set(names.intersection(spec.get("genes", [])))
    for p in spec.get("patterns", []):
        rx = re.compile(p)
        hit |= {g for g in names if rx.search(g)}
    return sorted(hit)


def excluded_genes(var_names, sets: dict, names: list[str], keep: dict | None = None) -> pd.DataFrame:
    """Genes removed from HVG selection by the named sets, minus the keep list. Returns gene, set."""
    kept = set(resolve_gene_set(var_names, keep or {}))
    rows = [(g, n) for n in names for g in resolve_gene_set(var_names, sets[n]) if g not in kept]
    return pd.DataFrame(rows, columns=["gene", "set"]).drop_duplicates("gene")


def hvg_genes(adata, *, n_top: int, flavor: str, exclude: list[str], layer: str | None = None,
              batch_key: str | None = None) -> list[str]:
    """Highly variable genes after removing `exclude` (the genes stay in the object)."""
    keep = ~adata.var_names.isin(exclude)
    sub = adata[:, keep]
    t = sc.pp.highly_variable_genes(sub, n_top_genes=n_top, flavor=flavor, layer=layer, batch_key=batch_key,
                                    inplace=False)
    t.index = sub.var_names
    return list(t.index[t["highly_variable"]])


class _NNDescentCSR:
    """pynndescent kNN transformer that returns scipy.sparse.csr_matrix. Workaround: scanpy 1.11.5 calls .getnnz()
    on the transformer output, which scipy 1.17 csr_array no longer has (fails with transformer='pynndescent',
    the default for large data)."""

    def __init__(self, n_neighbors: int, seed: int):
        from pynndescent import PyNNDescentTransformer

        self.n_neighbors = n_neighbors
        self._t = PyNNDescentTransformer(n_neighbors=n_neighbors, metric="euclidean", random_state=seed)

    def get_params(self, deep: bool = True) -> dict:
        return {"n_neighbors": self.n_neighbors, "metric": "euclidean"}

    def fit_transform(self, x):
        import scipy.sparse as sp

        return sp.csr_matrix(self._t.fit_transform(x))


def neighbors(adata, *, n_neighbors: int, use_rep: str, seed: int, key_added: str | None = None) -> None:
    """sc.pp.neighbors with the approximate kNN of pynndescent (see _NNDescentCSR)."""
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep=use_rep, random_state=seed, key_added=key_added,
                    transformer=_NNDescentCSR(n_neighbors, seed))


def leiden(adata, resolution: float, *, key: str, seed: int, neighbors_key: str | None = None) -> pd.Series:
    sc.tl.leiden(adata, resolution=resolution, key_added=key, random_state=seed, flavor="igraph", n_iterations=2,
                 directed=False, neighbors_key=neighbors_key)
    return adata.obs[key]


def ari(a, b) -> float:
    return float(adjusted_rand_score(np.asarray(a), np.asarray(b)))


def cluster_summary(clusters: pd.Series, sample: pd.Series, label: pd.Series) -> pd.DataFrame:
    """Per cluster: cells, samples, share of the largest sample, patient entropy (normalised 0-1),
    top label and its purity."""
    d = pd.DataFrame({"cluster": np.asarray(clusters), "sample": np.asarray(sample), "label": np.asarray(label)})
    n_samples_total = d["sample"].nunique()
    rows = []
    for c, g in d.groupby("cluster", observed=True):
        p = g["sample"].value_counts(normalize=True)
        top = g["label"].value_counts(normalize=True)
        rows.append({"cluster": c, "n_cells": len(g), "n_samples": int((p > 0).sum()),
                     "largest_sample": p.index[0], "share_largest_sample": float(p.iloc[0]),
                     "patient_entropy": float(-(p * np.log(p)).sum() / np.log(n_samples_total)),
                     "top_celltypist": top.index[0], "purity": float(top.iloc[0])})
    return pd.DataFrame(rows).sort_values("n_cells", ascending=False)


def harmony(pcs: np.ndarray, batch: pd.Series, *, seed: int, epsilon: float = 0.01,
            max_iter: int = 10) -> tuple[np.ndarray, dict]:
    """Harmony on a PCA matrix (cells x PCs), harmonypy defaults (epsilon_harmony 0.01, max_iter_harmony 10, passed
    explicitly); harmonypy >= 2 returns cells x PCs. Also returns convergence information: the objective values,
    the relative decrease in the last step, (old - new) / |old| (signed: an increase is negative), and
    `converged` = that decrease is below `epsilon` (the usual Harmony stopping rule; harmonypy's compiled code
    was not checked)."""
    import harmonypy

    h = harmonypy.run_harmony(pcs, pd.DataFrame({"b": np.asarray(batch)}), "b", random_state=seed,
                              epsilon_harmony=epsilon, max_iter_harmony=max_iter)
    z = np.asarray(h.Z_corr)
    obj = [float(x) for x in h.objective_harmony]
    rel = (obj[-2] - obj[-1]) / abs(obj[-2]) if len(obj) > 1 else float("nan")
    info = {"objective": obj, "last_relative_decrease": rel, "epsilon": epsilon, "converged": bool(rel < epsilon)}
    return (z if z.shape == pcs.shape else z.T), info
