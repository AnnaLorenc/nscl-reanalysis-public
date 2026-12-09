"""Step 03 QC helpers: per-cell metrics, MAD flags, lineage-marker scores (ambient RNA + multiplets),
identity checks. Nothing here filters cells; every function only measures or flags."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def _cols(var_names, genes: list[str]) -> list[int]:
    idx = pd.Index(var_names)
    missing = [g for g in genes if g not in idx]
    if missing:
        raise KeyError(f"genes not in var_names: {missing}")
    return [idx.get_loc(g) for g in genes]


def _rowsum(m, cols: list[int]) -> np.ndarray:
    return np.asarray(m[:, cols].sum(axis=1)).ravel()


def cell_metrics(counts: sp.csr_matrix, var_names, *, hb_genes: list[str], platelet_genes: list[str],
                 malat1_gene: str, extra_genes: list[str]) -> pd.DataFrame:
    """Per-cell nUMI, nGenes, fraction of UMIs from haemoglobin / platelet genes / MALAT1 (raw counts),
    and the raw counts of `extra_genes` (for the scatter plots)."""
    counts = sp.csr_matrix(counts)
    n_umi = np.asarray(counts.sum(axis=1)).ravel()
    out = pd.DataFrame({"n_umi": n_umi, "n_genes": np.diff(counts.indptr)})
    denom = np.maximum(n_umi, 1)
    out["frac_hb"] = _rowsum(counts, _cols(var_names, hb_genes)) / denom
    out["frac_platelet"] = _rowsum(counts, _cols(var_names, platelet_genes)) / denom
    out["frac_malat1"] = _rowsum(counts, _cols(var_names, [malat1_gene])) / denom
    for g in extra_genes:
        out[f"counts_{g}"] = _rowsum(counts, _cols(var_names, [g]))
    out["log1p_n_umi"] = np.log1p(out["n_umi"])
    out["log1p_n_genes"] = np.log1p(out["n_genes"])
    return out


def mad_flags(df: pd.DataFrame, group_cols: list[str], metrics: list[str], *, n_mad: float,
              min_cells: int) -> pd.DataFrame:
    """Per cell: is the metric more than `n_mad` MADs (scaled, 1.4826) below / above the median of its group
    (e.g. sample x cell type)? Groups with fewer than `min_cells` cells get no flags (False).
    Returns columns mad_low_<metric>, mad_high_<metric>."""
    g = df.groupby(group_cols, observed=True)
    size = g[metrics[0]].transform("size")
    out = pd.DataFrame(index=df.index)
    for m in metrics:
        med = g[m].transform("median")
        mad = (df[m] - med).abs().groupby([df[c] for c in group_cols], observed=True).transform("median") * 1.4826
        ok = (size >= min_cells) & (mad > 0)
        out[f"mad_low_{m}"] = ok & (df[m] < med - n_mad * mad)
        out[f"mad_high_{m}"] = ok & (df[m] > med + n_mad * mad)
    return out


def lineage_scores(lognorm: sp.csr_matrix, var_names, markers: dict[str, list[str]]) -> pd.DataFrame:
    """Per cell and lineage: mean log-normalised expression of the lineage's marker genes."""
    lognorm = sp.csr_matrix(lognorm)
    return pd.DataFrame({lin: _rowsum(lognorm, _cols(var_names, genes)) / len(genes)
                         for lin, genes in markers.items()})


def lineage_thresholds(scores: pd.DataFrame, own: pd.Series, *, positive_quantile: float, min_positive: float,
                       min_own_cells: int, fallback_positive: float) -> pd.DataFrame:
    """Per lineage: `detected` = any UMI of its markers (score > 0; ambient reading) and `positive` = the
    `positive_quantile` of the score in the lineage's own cells, at least `min_positive` (multiplet reading).
    Lineages with fewer than `min_own_cells` own cells use `fallback_positive`."""
    own = pd.Series(np.asarray(own), index=scores.index)
    rows = []
    for lin in scores.columns:
        s = scores.loc[own == lin, lin]
        enough = len(s) >= min_own_cells
        rows.append({"lineage": lin, "n_own_cells": len(s),
                     "source": "own-lineage quantile" if enough else "fallback (too few own cells)",
                     "detected": 0.0,
                     "positive": max(float(s.quantile(positive_quantile)), min_positive) if enough else fallback_positive})
    return pd.DataFrame(rows).set_index("lineage")


def marker_conflicts(scores: pd.DataFrame, thresholds: pd.DataFrame,
                     related_pairs: list[list[str]]) -> pd.DataFrame:
    """A cell has conflicting markers if it is positive for two or more lineages that are not a related pair.
    Returns `marker_conflict` (bool), `marker_conflict_pair` ("A+B", several joined by ';'),
    `n_positive_lineages`."""
    pos = scores.ge(thresholds.loc[scores.columns, "positive"], axis=1)
    related = {frozenset(p) for p in related_pairs}
    pairs = [(a, b) for a, b in combinations(scores.columns, 2) if frozenset((a, b)) not in related]
    labels = np.full(len(scores), "", dtype=object)
    for a, b in pairs:
        hit = (pos[a] & pos[b]).to_numpy()
        labels[hit] = [f"{x};{a}+{b}" if x else f"{a}+{b}" for x in labels[hit]]
    return pd.DataFrame({"marker_conflict": labels != "", "marker_conflict_pair": labels,
                         "n_positive_lineages": pos.sum(axis=1).to_numpy()}, index=scores.index)


def off_lineage_summary(scores: pd.DataFrame, thresholds: pd.DataFrame, own: pd.Series, sample: pd.Series,
                        celltype: pd.Series) -> pd.DataFrame:
    """Per sample x cell type x marker lineage (other than the cells' own lineage): fraction of cells with the
    lineage detected but not positive (`frac_detected_only`, ambient reading; positive cells are candidate
    multiplets and left out) and positive (`frac_positive`, multiplet reading), and the mean score."""
    det = scores.gt(thresholds.loc[scores.columns, "detected"], axis=1)
    posi = scores.ge(thresholds.loc[scores.columns, "positive"], axis=1)
    key = pd.DataFrame({"sample_id": np.asarray(sample), "celltype": np.asarray(celltype),
                        "own_lineage": np.asarray(own)}, index=scores.index)
    rows = []
    for lin in scores.columns:
        d = key.assign(score=scores[lin], detected_only=det[lin] & ~posi[lin], positive=posi[lin])
        d = d[d["own_lineage"] != lin]
        t = d.groupby(["sample_id", "celltype", "own_lineage"], observed=True).agg(
            n_cells=("score", "size"), frac_detected_only=("detected_only", "mean"), frac_positive=("positive", "mean"),
            mean_score=("score", "mean")).reset_index()
        rows.append(t.assign(marker_lineage=lin))
    cols = ["sample_id", "celltype", "own_lineage", "marker_lineage", "n_cells", "frac_detected_only", "frac_positive",
            "mean_score"]
    return pd.concat(rows, ignore_index=True)[cols]


def sex_mixture(counts: sp.csr_matrix, var_names, sample: pd.Series, *, xist: str, y_genes: list[str],
                min_counts: int, cell_mask: np.ndarray | None = None) -> pd.DataFrame:
    """Per sample: fraction of cells with XIST and with any chrY gene detected (>= min_counts UMIs).
    A male sample with many XIST+ cells (or a female one with chrY+ cells) suggests a mixture."""
    counts = sp.csr_matrix(counts)
    y = [g for g in y_genes if g in pd.Index(var_names)]
    d = pd.DataFrame({"sample_id": np.asarray(sample),
                      "xist_pos": _rowsum(counts, _cols(var_names, [xist])) >= min_counts,
                      "chrY_pos": _rowsum(counts, _cols(var_names, y)) >= min_counts})
    if cell_mask is not None:
        d = d[np.asarray(cell_mask)]
    return d.groupby("sample_id", observed=True).agg(n_cells=("xist_pos", "size"), frac_xist_pos=("xist_pos", "mean"),
                                                     frac_chrY_pos=("chrY_pos", "mean"))


def label_consistency(obs: pd.DataFrame, sample_col: str, cols: list[str]) -> pd.DataFrame:
    """Per sample and column: number of distinct values (should be 1 for patient-level labels)."""
    t = obs.groupby(sample_col, observed=True)[cols].nunique(dropna=False)
    return t.rename_axis("sample_id").reset_index()
