"""Discovery of the L1 outputs that L2 reads.

No contrast, model, level or cell-type name is written here: everything is read from the L1 output folders
(variant folders `<level>_min<n>`, the L1d summary, file names) and the pseudobulk index. The layer folder names
differ between the old 061 layout (`R3_de`) and the layer layout (`L1d_de`) and come from config (`l2.layer_dirs`).
"""

import re
from pathlib import Path

import pandas as pd

from nsclc_pbmc.io import md5sum
from nsclc_pbmc.pseudobulk import contrast_groups, read_profile, select_profiles

VARIANT_RE = re.compile(r"^(?P<level>.+)_min(?P<min_cells>\d+)$")
DE_PREFIX, DE_SUMMARY = "de_pydeseq2_", "de_summary_pydeseq2.tsv"


def find_variants(l1_dir: str | Path) -> list[tuple[str, int, Path]]:
    """Variant folders `<level>_min<n>` directly under l1_dir, as (level, min_cells, folder), sorted."""
    out = [(m["level"], int(m["min_cells"]), d) for d in Path(l1_dir).iterdir()
           if d.is_dir() and (m := VARIANT_RE.match(d.name))]
    if not out:
        raise FileNotFoundError(f"no <level>_min<n> folders in {l1_dir}")
    return sorted(out, key=lambda x: (x[0], x[1]))


def infer_contrast(rows: pd.DataFrame, files: list[str]) -> str:
    """The contrast name = the middle part of `de_pydeseq2_<slug>_<contrast>_<model>.tsv` shared by all rows.

    Every (slug, model) row must have a file with that middle part; no candidate or more than one is an error."""
    common = None
    for slug, model in zip(rows["slug"], rows["model"]):
        pre, suf = f"{DE_PREFIX}{slug}_", f"_{model}.tsv"
        cands = {f[len(pre):-len(suf)] for f in files if f.startswith(pre) and f.endswith(suf) and len(f) > len(pre) + len(suf)}
        common = cands if common is None else common & cands
    if not common or len(common) > 1:
        raise ValueError(f"contrast not identifiable from the file names (candidates shared by all rows: {sorted(common or [])})")
    return common.pop()


def discover(l1_dir: str | Path, pseudobulk_dir: str | Path, layer_dirs: dict[str, str],
             with_md5: bool = True) -> pd.DataFrame:
    """One row per L1 file that L2 may read: contrast, level, min_cells, cell_type, slug, model, kind, path, present, md5.

    kind: `de` (per-gene L1d table, must exist), `perm_stats` (per-gene permutation statistics, optional),
    `layer` (the L1b / L1a folder of the variant, optional). Group sizes `n_<group>` are copied from the L1d summary;
    the group names are read from these column names."""
    rows = []
    for level, min_cells, vdir in find_variants(l1_dir):
        de_dir = vdir / layer_dirs["L1d"]
        summ = pd.read_csv(de_dir / DE_SUMMARY, sep="\t")
        idx = pd.read_csv(Path(pseudobulk_dir) / level / "index.tsv", sep="\t")
        slug_of = dict(zip(idx["cell_type"], idx["slug"]))
        unknown = set(summ["cell_type"]) - set(slug_of)
        if unknown:
            raise ValueError(f"{de_dir / DE_SUMMARY}: cell types not in {level}/index.tsv: {sorted(unknown)}")
        ok = summ[summ["status"] == "ok"].copy()
        ok["slug"] = ok["cell_type"].map(slug_of)
        files = sorted(p.name for p in (de_dir / level).glob(f"{DE_PREFIX}*.tsv"))
        contrast = infer_contrast(ok, files)
        if "contrast" in summ and set(summ["contrast"]) != {contrast}:
            raise ValueError(f"{de_dir / DE_SUMMARY}: contrast column {set(summ['contrast'])} != file names ({contrast})")
        ncols = [c for c in summ.columns if c.startswith("n_") and c not in ("n_genes", "n_padj_lt_alpha", "n_up", "n_down")]
        base = {"contrast": contrast, "level": level, "min_cells": min_cells}
        for _, r in ok.iterrows():
            key = {**base, "cell_type": r["cell_type"], "slug": r["slug"], "model": r["model"],
                   **{c: int(r[c]) for c in ncols}}
            rows.append({**key, "kind": "de",
                         "path": de_dir / level / f"{DE_PREFIX}{r['slug']}_{contrast}_{r['model']}.tsv"})
            rows.append({**key, "kind": "perm_stats",
                         "path": de_dir / level / f"de_permutation_stats_{r['slug']}_{r['model']}.parquet"})
        for layer in ("L1b", "L1a"):
            if layer in layer_dirs:
                rows.append({**base, "kind": layer, "path": vdir / layer_dirs[layer]})
    out = pd.DataFrame(rows)
    out["present"] = out["path"].map(lambda p: Path(p).exists())
    missing = out[(out["kind"] == "de") & ~out["present"]]
    if len(missing):
        raise FileNotFoundError(f"L1d tables listed as ok but missing: {missing['path'].astype(str).tolist()[:5]}")
    out["md5"] = [md5sum(p) if with_md5 and pr and Path(p).is_file() else "" for p, pr in zip(out["path"], out["present"])]
    out["path"] = out["path"].astype(str)
    return out


def contrast_profiles(pb_dir: str | Path, level: str, min_cells: int, spec: dict,
                      exclude: list[str] | None = None) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Retained pseudobulk profiles of one level for a contrast: {cell_type: (counts, meta)} with meta['group'] =
    the contrast group (config `contrasts.<name>`), only samples of the two groups with >= min_cells cells and not in
    `exclude`; cell types without such samples are left out. Same selection as L1d."""
    pb_dir = Path(pb_dir)
    idx = pd.read_csv(pb_dir / level / "index.tsv", sep="\t")
    out = {}
    for ct, slug in zip(idx["cell_type"], idx["slug"]):
        if not (pb_dir / level / f"{slug}_counts.tsv").exists():
            continue
        counts, meta = read_profile(pb_dir, level, slug)
        meta["group"] = contrast_groups(meta["response"], spec)
        keep = select_profiles(meta, [spec["den"], spec["num"]], min_cells, exclude, column="group")
        if len(keep):
            out[ct] = (counts.loc[keep], meta.loc[keep])
    return out
