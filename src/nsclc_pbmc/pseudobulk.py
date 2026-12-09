"""Pseudobulk profiles for step 06: reading the shared input, the edgeR-style gene filter, selection for a contrast.

Input layout (written by the pseudobulk builder, analysis/06_biology/L0_shared/01_pseudobulk.py):
    <pseudobulk_dir>/<level>/index.tsv           cell_type, slug
    <pseudobulk_dir>/<level>/<slug>_counts.tsv   rows = sample_id, columns = genes, raw summed counts
    <pseudobulk_dir>/<level>/<slug>_meta.tsv     sample_id, response, irae_cat, sex, n_cells, (artefact_score)
    <pseudobulk_dir>/<level>/cell_counts.tsv     sample_id x cell_type, all cells (composition)
    <pseudobulk_dir>/patient_meta.tsv            sample_id, response, irae_cat, sex, (artefact_score)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


def aggregate_counts(counts, groups: pd.Series) -> tuple[sp.csr_matrix, pd.Index]:
    """Sum the rows (cells) of a cells x genes count matrix per group. Returns (groups x genes, group labels)."""
    codes, labels = pd.factorize(groups, sort=True)
    if (codes < 0).any():
        raise ValueError("groups contain missing values")
    g = sp.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))), shape=(len(labels), len(codes)))
    return sp.csr_matrix(g @ counts), pd.Index(labels)


def slugify(name: str) -> str:
    """File-name-safe cell-type name: 'CD16+ NK cells' -> 'cd16pos_nk_cells'."""
    s = name.replace("+", "pos").replace("-", "neg") if re.search(r"\w[+-]($|\s|/)", name) else name
    return re.sub(r"[^0-9a-z]+", "_", s.lower()).strip("_")


def list_celltypes(pb_dir: str | Path, level: str) -> pd.DataFrame:
    """index.tsv of one level: cell_type, slug."""
    return pd.read_csv(Path(pb_dir) / level / "index.tsv", sep="\t")


def read_profile(pb_dir: str | Path, level: str, slug: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Counts (samples x genes, int) and metadata (indexed by sample_id, same order) of one cell type."""
    d = Path(pb_dir) / level
    counts = pd.read_csv(d / f"{slug}_counts.tsv", sep="\t", index_col=0)
    meta = pd.read_csv(d / f"{slug}_meta.tsv", sep="\t", index_col=0)
    if set(counts.index) != set(meta.index):
        raise ValueError(f"{slug}: samples differ between counts and meta")
    return counts.astype(np.int64), add_irae_any(meta.loc[counts.index])


def add_irae_any(meta: pd.DataFrame) -> pd.DataFrame:
    """irae_any = 'any' if the irAE category is not 'none' (sensitivity covariate, 06 B3)."""
    m = meta.copy()
    m["irae_any"] = np.where(m["irae_cat"].astype(str) == "none", "none", "any")
    return m


def contrast_groups(response: pd.Series, spec: dict) -> pd.Series:
    """Contrast group of each sample from its response label (config `contrasts.<name>.groups`, e.g.
    {resp: [CR, AR], priR: [priR]}); NaN for samples in no group (e.g. NE). D-038."""
    lookup = {r: g for g, rs in spec["groups"].items() for r in rs}
    if len(lookup) != sum(len(rs) for rs in spec["groups"].values()):
        raise ValueError(f"a response label is in more than one group: {spec['groups']}")
    return response.astype(str).map(lookup)


def select_profiles(meta: pd.DataFrame, groups: list[str], min_cells: int,
                    exclude: list[str] | None = None, column: str = "response") -> pd.Index:
    """Samples whose `column` (response, or the contrast `group`) is in `groups`, with at least `min_cells` cells,
    not in `exclude`."""
    keep = meta[column].isin(groups) & (meta["n_cells"] >= min_cells)
    keep &= ~meta.index.isin(exclude or [])
    return meta.index[keep]


def filter_by_expr(counts: pd.DataFrame, group: pd.Series, *, min_count: float = 10, min_total_count: float = 15,
                   large_n: int = 10, min_prop: float = 0.7) -> pd.Series:
    """Genes kept by the edgeR::filterByExpr rule with `group` (samples x genes input; boolean per gene).

    A gene is kept if its CPM >= min_count / median library size * 1e6 in at least n samples, where n is the
    smallest group size (above large_n, n = large_n + (n - large_n) * min_prop), and its total count is
    >= min_total_count. Checked against edgeR on synthetic data."""
    lib = counts.sum(axis=1).astype(float)
    cutoff = min_count / np.median(lib) * 1e6
    cpm = counts.div(lib, axis=0) * 1e6
    sizes = group.loc[counts.index].value_counts()
    n = float(sizes[sizes > 0].min())
    if n > large_n:
        n = large_n + (n - large_n) * min_prop
    keep_cpm = (cpm >= cutoff).sum(axis=0) >= n - 1e-14
    keep_total = counts.sum(axis=0) >= min_total_count - 1e-14
    return keep_cpm & keep_total


def gene_flags(genes: pd.Index, patterns: list[str]) -> pd.Series:
    """True for genes matching any regex (e.g. TCR/BCR variable segments: tested, but flagged in DE output)."""
    rx = re.compile("|".join(patterns)) if patterns else None
    return pd.Series([bool(rx and rx.search(g)) for g in genes], index=genes)


def permute_within(labels: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Group labels shuffled among samples (patients), never among cells or metacells."""
    return pd.Series(rng.permutation(labels.to_numpy()), index=labels.index)


def leave_one_out_lfc(counts: pd.DataFrame, group: pd.Series, num: str, den: str,
                      pseudo: float = 0.5) -> pd.DataFrame:
    """Single-patient influence on the group difference, without refitting (06 L2a, D-043).

    counts: samples x genes raw pseudobulk counts; group: num / den label per sample (others ignored).
    Counts are normalised once with DESeq2-style median-of-ratios size factors (genes without zeros); the
    log2 fold change num vs den of the mean normalised counts (+ pseudo) is computed on all samples and again
    with each sample left out (size factors not recomputed). Unadjusted and unshrunk, so it approximates the
    DESeq2 log2FC of the primary model only.

    Returns one row per gene: lfc_all, lfc_loo_min, lfc_loo_max, loo_patient (the sample whose removal moves
    the log2FC most towards zero or past it), lfc_loo_patient (log2FC without it), loo_frac_kept
    (lfc_loo_patient / lfc_all; < 0 = sign flip), loo_sign_flip.
    """
    g = group.reindex(counts.index)
    keep = g.isin([num, den]).to_numpy()
    x, g = counts.loc[keep].astype(float), g[keep]
    if min((g == num).sum(), (g == den).sum()) < 2:
        raise ValueError("leave-one-out needs at least 2 samples per group")
    pos = x.columns[(x > 0).all(axis=0)]
    if len(pos) == 0:
        raise ValueError("no gene without zeros: median-of-ratios size factors undefined")
    logx = np.log(x[pos])
    sf = np.exp((logx - logx.mean(axis=0)).median(axis=1))
    norm = x.div(sf, axis=0).to_numpy()
    is_num = (g == num).to_numpy()
    s_num, s_den = norm[is_num].sum(axis=0), norm[~is_num].sum(axis=0)
    n_num, n_den = is_num.sum(), (~is_num).sum()
    lfc_all = np.log2((s_num / n_num + pseudo) / (s_den / n_den + pseudo))
    # log2FC with sample i left out, vectorised: remove its row from its group's sum
    m_num = np.where(is_num[:, None], (s_num - norm) / (n_num - 1), s_num / n_num)
    m_den = np.where(~is_num[:, None], (s_den - norm) / (n_den - 1), s_den / n_den)
    loo = np.log2((m_num + pseudo) / (m_den + pseudo))            # samples x genes
    toward_zero = loo * np.sign(lfc_all)                            # smallest = largest loss of effect
    i = np.argmin(toward_zero, axis=0)
    lfc_pat = loo[i, np.arange(loo.shape[1])]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(lfc_all != 0, lfc_pat / lfc_all, np.nan)
    return pd.DataFrame({"lfc_all": lfc_all, "lfc_loo_min": loo.min(axis=0), "lfc_loo_max": loo.max(axis=0),
                         "loo_patient": x.index.to_numpy()[i], "lfc_loo_patient": lfc_pat,
                         "loo_frac_kept": frac, "loo_sign_flip": frac < 0}, index=x.columns)
