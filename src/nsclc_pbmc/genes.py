"""Gene-name audit helpers: are mitochondrial / ribosomal genes removed or only renamed?"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def alias_hits(var_names, var: pd.DataFrame, patterns: dict[str, str]) -> pd.DataFrame:
    """Matches of each regex pattern in `var_names` and in every text column of `var`."""
    sources = {"var_names": pd.Series(list(var_names), dtype="object")}
    for c in var.columns:
        if var[c].dtype == object or str(var[c].dtype) == "category":
            sources[c] = var[c].astype(str).reset_index(drop=True)
    rows = []
    for where, vals in sources.items():
        for name, pat in patterns.items():
            hit = vals[vals.str.match(pat, na=False)]
            rows.append({"where": where, "pattern": name, "n_hits": len(hit),
                         "examples": ", ".join(hit.head(15))})
    return pd.DataFrame(rows)


def gene_stats(counts, var_names) -> pd.DataFrame:
    """Per gene: total counts, % of cells with counts > 0, share of all counts (%), rank by total."""
    X = counts.tocsc() if sp.issparse(counts) else sp.csc_matrix(counts)
    total = np.asarray(X.sum(axis=0)).ravel()
    detected = np.diff(X.indptr) / X.shape[0]
    df = pd.DataFrame({"gene": list(var_names), "total_counts": total, "pct_cells": 100 * detected})
    df["share_of_all_counts_pct"] = 100 * df["total_counts"] / df["total_counts"].sum()
    df["rank"] = df["total_counts"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("rank").reset_index(drop=True)


def top_genes_by_group(counts, var_names, groups: pd.Series, n: int = 10) -> pd.DataFrame:
    """For each group (sample), its `n` most expressed genes with their share of the group's counts."""
    X = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)
    names = np.asarray(list(var_names))
    g = np.asarray(groups)
    rows = []
    for s in pd.unique(g):
        idx = np.where(g == s)[0]
        tot = np.asarray(X[idx].sum(axis=0)).ravel()
        top = np.argsort(tot)[::-1][:n]
        rows.append({"sample_id": s, "n_cells": len(idx),
                     "top_genes": ", ".join(f"{names[i]} ({100 * tot[i] / tot.sum():.1f}%)" for i in top)})
    return pd.DataFrame(rows)


def expected_ranks(stats: pd.DataFrame, genes: list[str]) -> pd.DataFrame:
    """Rank and share of genes expected near the top (reference list from the config); missing = not present."""
    exp = pd.DataFrame({"gene": list(dict.fromkeys(genes))}).merge(stats, how="left", on="gene")
    exp["present"] = exp["rank"].notna()
    return exp


def odd_names(stats: pd.DataFrame, regex: str) -> pd.DataFrame:
    """Genes whose name does not match the HGNC-like pattern `regex`, with their expression rank."""
    return stats[~stats["gene"].str.match(regex)]
