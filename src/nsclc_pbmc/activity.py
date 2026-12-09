"""Helpers for 06 L2b pathway / TF activity (D-050). No set or model names."""

import numpy as np
import pandas as pd
from scipy import stats


def translation_map(missing: pd.DataFrame) -> dict[str, str]:
    """data gene -> current HGNC symbol of a resource target, from the L0c table `resource_gene_check_missing.tsv`:
    only targets linked to exactly one data gene; a data gene linked to more than one symbol is dropped."""
    m = missing[missing["n_linked"] == 1][["data_genes_linked_by_hgnc", "target"]].drop_duplicates()
    m = m[~m["data_genes_linked_by_hgnc"].duplicated(keep=False)]
    return dict(zip(m["data_genes_linked_by_hgnc"], m["target"]))


def translate(index: pd.Index, tmap: dict[str, str]) -> tuple[pd.Index, pd.DataFrame]:
    """Rename genes by tmap unless the new name is already present. Returns the new index and the renames done."""
    present = set(index)
    new = [tmap[g] if g in tmap and tmap[g] not in present else g for g in index]
    done = pd.DataFrame({"data_gene": index, "symbol": new})
    return pd.Index(new), done[done["data_gene"] != done["symbol"]]


def prepare_net(net: pd.DataFrame, genes: pd.Index, size: tuple[int, int], exclude: set[str] = frozenset()) -> pd.DataFrame:
    """Network restricted to the tested genes, sets with size[0]..size[1] tested targets, `exclude` sets dropped.
    A missing `weight` column is set to 1."""
    n = net[net["target"].isin(genes) & ~net["source"].isin(exclude)].copy()
    if "weight" not in n:
        n["weight"] = 1.0
    k = n.groupby("source")["target"].size()
    return n[n["source"].isin(k.index[(k >= size[0]) & (k <= size[1])])][["source", "target", "weight"]]


def nuisance_matches(net: pd.DataFrame, nuisance: dict[str, set[str]], min_jaccard: float) -> dict[str, str]:
    """Resource sets whose full gene list matches a nuisance gene list (Jaccard >= min_jaccard): {set: nuisance name}."""
    out = {}
    for src, tg in net.groupby("source")["target"]:
        t = set(tg)
        for name, g in nuisance.items():
            if g and len(t & g) / len(t | g) >= min_jaccard:
                out[src] = name
    return out


def ulm_raw(X: pd.DataFrame, net: pd.DataFrame, dc) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ULM scores (t values, decoupler) and RAW two-sided p-values (decoupler 2.2.0 returns BH-adjusted p).
    ULM regresses the gene statistics on the set weights (0 outside the set): df = number of genes - 2."""
    es, _ = dc.mt.ulm(X, net, tmin=1)
    df = X.shape[1] - 2
    return es, pd.DataFrame(2 * stats.t.sf(np.abs(es.to_numpy()), df), index=es.index, columns=es.columns)


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p (NaN kept)."""
    out = pd.Series(np.nan, index=p.index)
    q = p.dropna()
    if len(q):
        o = np.argsort(q.to_numpy())
        r = q.to_numpy()[o] * len(q) / np.arange(1, len(q) + 1)
        out[q.index[o]] = np.minimum(1, np.minimum.accumulate(r[::-1])[::-1])
    return out


def null_stats(obs: pd.Series, null: pd.DataFrame) -> pd.DataFrame:
    """Per set: null mean and SD (B permutations x sets), z = (obs - mean) / SD, empirical two-sided p on |score|
    = (1 + #{|null| >= |obs|}) / (B + 1)."""
    mu, sd = null.mean(), null.std(ddof=1)
    p = (1 + (null.abs() >= obs.abs()).sum()) / (len(null) + 1)
    return pd.DataFrame({"null_mean": mu, "null_sd": sd, "z": (obs - mu) / sd, "p_empirical": p})


def top_by_abs(values: pd.Series, n: int) -> pd.Series:
    """True for the n largest positive and the n most negative values (per direction)."""
    v = values.dropna()
    keep = set(v[v > 0].nlargest(n).index) | set(v[v < 0].nsmallest(n).index)
    return pd.Series(values.index.isin(keep), index=values.index)


def drivers(stat: pd.Series, net: pd.DataFrame, source: str, direction: float, n: int) -> list[str]:
    """Targets contributing most to a set's score in its direction (weight x gene statistic)."""
    t = net[net["source"] == source].set_index("target")["weight"]
    c = (t * stat.reindex(t.index)).dropna() * np.sign(direction)
    return list(c[c > 0].nlargest(n).index)


def leading_genes(stat: pd.Series, net: pd.DataFrame, source: str, direction: float, min_abs_stat: float) -> list[str]:
    """All targets pushing a set's score in its direction (weight x statistic > 0) with |statistic| >= min_abs_stat."""
    t = net[net["source"] == source].set_index("target")["weight"]
    st = stat.reindex(t.index)
    c = (t * st * np.sign(direction)).dropna()
    return sorted(c.index[(c > 0) & (st.reindex(c.index).abs() >= min_abs_stat)])


def group_by_overlap(sets: list, members: dict, min_jaccard: float, min_shared: int = 1,
                     coefficient: str = "jaccard") -> dict:
    """Greedy grouping in the given order (strongest first): a set joins the first group whose leader it overlaps
    with >= min_jaccard (Jaccard = shared / union, or coefficient="overlap": shared / smaller set) and >= min_shared
    shared members, else leads a new group. Returns {set: group leader}."""
    leaders, out = [], {}
    for s in sets:
        for lead in leaders:
            a, b = members[s], members[lead]
            k = len(a & b)
            if a and b and k >= min_shared and k / (min(len(a), len(b)) if coefficient == "overlap" else len(a | b)) >= min_jaccard:
                out[s] = lead
                break
        else:
            leaders.append(s)
            out[s] = s
    return out


def spearman_within(x: pd.Series, y: pd.Series, group: pd.Series) -> float:
    """Spearman correlation of x and y within groups: ranks over all samples, group means of the ranks removed,
    Pearson correlation of the residuals (partial Spearman given group). NaN if a residual is constant."""
    rx, ry = x.rank(), y.rank()
    rx, ry = rx - rx.groupby(group).transform("mean"), ry - ry.groupby(group).transform("mean")
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def calibration(scores: pd.DataFrame, alpha: float) -> dict:
    """Report diagnostic on the permutation scores only (B x sets), each permutation in turn treated as observed
    with the other B - 1 as null: (a) share of permutations with >= 1 set at BH FDR < alpha (empirical p);
    (b) the B leave-one-out maximum |z| values, for comparison with the observed maximum |z|."""
    S = scores.to_numpy()
    B = len(S)
    any_hit, max_z = 0, []
    for i in range(B):
        rest = np.delete(S, i, axis=0)
        p = (1 + (np.abs(rest) >= np.abs(S[i])).sum(axis=0)) / B
        if (bh(pd.Series(p)) < alpha).any():
            any_hit += 1
        sd = rest.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            max_z.append(np.nanmax(np.abs((S[i] - rest.mean(axis=0)) / sd)))
    return {"share_perm_with_hit": any_hit / B, "perm_max_abs_z": np.array(max_z)}
