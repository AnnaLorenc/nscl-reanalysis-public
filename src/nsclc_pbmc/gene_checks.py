"""Helpers for the 06 L2a gene checks. No cell-type, model or contrast names."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

CLONE_RE = re.compile(r"^[A-Z]{1,2}\d{5,6}\.\d+$")   # clone-based names without an HGNC symbol, e.g. AL627309.1


def config_value(cfg: dict, keypath: str):
    """Value at a dotted key path of the merged config, e.g. 'hvg_exclude_sets.platelet'; KeyError naming the path."""
    v = cfg
    for k in keypath.split("."):
        if not isinstance(v, dict) or k not in v:
            raise KeyError(f"config key path {keypath!r} not found (stopped at {k!r})")
        v = v[k]
    return v


def resolve_gene_set(cfg: dict, keypath: str, root: Path) -> tuple[set[str], list[str]]:
    """(genes, regex patterns) of one nuisance set. The config value is a gene list, a file path (one symbol per
    line, relative to root) or a dict with `genes` and/or `patterns` (as `hvg_exclude_sets`)."""
    v = config_value(cfg, keypath)
    if isinstance(v, str):
        return set((root / v).read_text().split()), []
    if isinstance(v, list):
        return set(v), []
    if isinstance(v, dict) and ({"genes", "patterns"} & set(v)):
        return set(v.get("genes", [])), list(v.get("patterns", []))
    raise ValueError(f"{keypath}: expected a gene list, a file path or a dict with genes/patterns, got {type(v).__name__}")


def set_membership(genes: pd.Index, sets: dict[str, tuple[set[str], list[str]]]) -> pd.DataFrame:
    """Boolean genes x sets table (column `nuis_<set>`), by exact symbol or by any of the set's patterns."""
    out = {}
    for name, (members, patterns) in sets.items():
        rx = re.compile("|".join(patterns)) if patterns else None
        out[f"nuis_{name}"] = [g in members or bool(rx and rx.search(g)) for g in genes]
    return pd.DataFrame(out, index=genes)


def cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """Counts per million per sample (samples x genes)."""
    return counts.div(counts.sum(axis=1), axis=0) * 1e6


def origin_table(mean_cpm: pd.DataFrame, hits: pd.DataFrame, ratio: float) -> pd.DataFrame:
    """Cell-type origin check (L2a item 7). mean_cpm: genes x cell types (mean CPM over the contrast's patients and
    retained profiles); hits: columns gene, cell_type. Returns per hit the other type with the highest mean CPM
    (`origin_other_type`), `origin_ratio` = its mean CPM / the hit type's, and `origin_flag` (ratio >= `ratio`)."""
    rows = []
    for g, ct in zip(hits["gene"], hits["cell_type"]):
        if g not in mean_cpm.index or ct not in mean_cpm.columns:
            rows.append((np.nan, "", np.nan, False))
            continue
        row = mean_cpm.loc[g]
        own, others = row[ct], row.drop(ct)
        top = others.idxmax() if len(others) and others.notna().any() else ""
        r = others[top] / own if top and own > 0 else (np.inf if top and others[top] > 0 else np.nan)
        rows.append((own, top, r, bool(r >= ratio) if pd.notna(r) else False))
    return pd.DataFrame(rows, columns=["cpm_own_type", "origin_other_type", "origin_ratio", "origin_flag"],
                        index=hits.index)


def hgnc_annotation(genes: pd.Index, hgnc: pd.DataFrame) -> pd.DataFrame:
    """Per gene: HGNC approved symbol, name, locus_type and how it was matched (approved / prev_symbol / none);
    a previous symbol is used only if it points to exactly one approved symbol. `clone_based` = name like
    AL627309.1 (no HGNC symbol)."""
    by_sym = hgnc.set_index("symbol")
    prev = (hgnc[["symbol", "prev_symbol"]].dropna().assign(prev=lambda d: d["prev_symbol"].str.split("|"))
            .explode("prev").groupby("prev")["symbol"].agg(list))
    rows = []
    for g in genes:
        if g in by_sym.index:
            r = by_sym.loc[g]
            rows.append((g, r["name"], r["locus_type"], "approved"))
        elif g in prev.index and len(prev[g]) == 1:
            s = prev[g][0]
            rows.append((s, by_sym.loc[s, "name"], by_sym.loc[s, "locus_type"], "prev_symbol"))
        else:
            rows.append(("", "", "", "none"))
    out = pd.DataFrame(rows, columns=["hgnc_symbol", "hgnc_name", "hgnc_locus_type", "hgnc_match"], index=genes)
    out["clone_based"] = [bool(CLONE_RE.match(g)) for g in genes]
    return out
