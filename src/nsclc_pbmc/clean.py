"""Step 04 cleaning helpers: per-cell flags and the removal rule."""

import pandas as pd


def heterotypic_clusters(cluster: pd.Series, multiplet: pd.Series, n_umi: pd.Series, *, min_frac: float,
                         min_numi_ratio: float) -> pd.DataFrame:
    """Per cluster: cells, fraction of candidate multiplets, median nUMI relative to all cells, and whether the
    cluster is clearly heterotypic (fraction > min_frac and nUMI ratio > min_numi_ratio; D-018).
    The three Series are aligned by index (not checked here): the caller must pass them in the same cell order.
    Missing cluster labels become a cluster "nan"."""
    d = pd.DataFrame({"cluster": cluster.astype(str), "multiplet": multiplet.astype(bool), "n_umi": n_umi})
    t = d.groupby("cluster").agg(n_cells=("multiplet", "size"), n_multiplets=("multiplet", "sum"),
                                 median_n_umi=("n_umi", "median"))
    t["frac_multiplets"] = t["n_multiplets"] / t["n_cells"]
    t["numi_ratio"] = t["median_n_umi"] / d["n_umi"].median()
    t["heterotypic"] = (t["frac_multiplets"] > min_frac) & (t["numi_ratio"] > min_numi_ratio)
    return t.sort_values("frac_multiplets", ascending=False)


def flag_counts(flags: pd.DataFrame, sample: pd.Series) -> pd.DataFrame:
    """Per sample and flag: cells flagged and % of the sample's cells; plus an 'all' row (% of all cells)."""
    f = flags.astype(bool)
    n = f.groupby(sample.to_numpy()).sum()
    n.loc["all"] = f.sum()
    size = sample.value_counts()
    size.loc["all"] = len(sample)
    pct = 100 * n.div(size.loc[n.index], axis=0)
    out = pd.concat({"n": n, "pct": pct}, axis=1)
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out.insert(0, "n_cells", size.loc[n.index].to_numpy())
    return out
