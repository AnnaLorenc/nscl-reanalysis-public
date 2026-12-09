# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 shared: pseudobulk builder
# Shared input of step 06; output layout in `src/nsclc_pbmc/pseudobulk.py`.
# - Reads only the frozen `clean_vN.h5ad`; stops if its md5 differs from `data/processed/MANIFEST.tsv` (06 B0 rule).
# - Leaves out the cells with any flag in `exclude_cell_flags` (common.yaml, D-046; the same cells as the 04 embedding);
#   counts per sample and flag in `excluded_cells.tsv`.
# - Sums the raw counts (`layers["counts"]`, never `X`) per sample x CellTypist cell type, for each level in
#   `build_levels` (obs column `celltypist_<level>`). Every cell type gets all samples (zero rows where a sample has
#   no cells); the cell-count threshold and the group selection are applied by the analysis scripts.
# - Patient table: response, irAE category and sex from the object (checked to be constant within a sample), plus
#   the per-sample ex vivo artefact scores of step 03 (D-027).
# - All-cells profile: raw counts summed over all cells of a sample (any level), for the L1a PCA of all cells.
# - Genes left out of every PCA (config varpart.pca_exclude_sets, resolved against the object's genes; 04 §4.3.2).
# Outputs in `results/06_biology/L0_shared/pseudobulk/`: patient_meta.tsv, all_cells_counts.tsv, all_cells_meta.tsv,
# pca_excluded_genes.tsv; per level: index.tsv, <slug>_counts.tsv, <slug>_meta.tsv, cell_counts.tsv. Memory: the full object is loaded (~10-15 GB for clean_v2 ⚠ estimate).

# %%
import numpy as np
import pandas as pd

from nsclc_pbmc.embedding import excluded_genes
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.pseudobulk import aggregate_counts, slugify
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
b = cfg["biology06"]
set_seed(cfg["seed"])
log = get_logger("06_01_pseudobulk")
obj, manifest = path(b["freeze_object"]), path(b["freeze_manifest"])
out = path(b["pseudobulk_dir"])
out.mkdir(parents=True, exist_ok=True)
written = []

# %% Freeze check: the object must be the one recorded in the manifest
md5 = md5sum(obj)
man = pd.read_csv(manifest, sep="\t")
rec = man.loc[man["file"] == obj.name, "md5"]
if rec.empty or rec.iloc[0] != md5:
    raise ValueError(f"{obj.name}: md5 {md5} not in {manifest} (recorded: {list(rec)}). Not the frozen object.")
log.info("%s: md5 matches the manifest (%s)", obj.name, md5)

# %% Load; raw counts must be integers
a = read_h5ad(obj)
counts = a.layers["counts"].tocsr()
if not np.allclose(counts.data, np.round(counts.data)):
    raise ValueError("layers['counts'] contains non-integer values")
# %% Leave out the cells with an excluded flag (D-046; same cells as the 04 embedding)
fl = a.obs[cfg["exclude_cell_flags"]].astype(bool)
drop = fl.any(axis=1)
exc_cells = fl.groupby(a.obs["sample_id"].astype(str), observed=True).sum()
exc_cells["any_excluded"] = drop.groupby(a.obs["sample_id"].astype(str), observed=True).sum()
exc_cells.rename_axis("sample_id").to_csv(out / "excluded_cells.tsv", sep="\t")
written.append(str(out / "excluded_cells.tsv"))
log.info("left out: %d cells (%s per flag)", int(drop.sum()), fl.sum().to_dict())
counts = counts[np.flatnonzero(~drop.to_numpy())]
obs = a.obs.loc[~drop.to_numpy()]
sample = obs["sample_id"].astype(str)

# %% Patient table: one row per sample; labels must be constant within a sample
pm = obs.assign(sample_id=sample).groupby("sample_id", observed=True)[["response", "irae_cat", "sex"]].agg(
    lambda x: x.astype(str).unique().tolist())
bad = pm.map(len).gt(1).any(axis=1)
if bad.any():
    raise ValueError(f"labels not constant within samples: {list(pm.index[bad])}")
pm = pm.map(lambda x: x[0])
pm["n_cells_total"] = sample.value_counts().reindex(pm.index)
art = pd.read_csv(path(b["artefact_scores"]), sep="\t", index_col=0)
missing = set(b["artefact_columns"]) - set(art.columns)
if missing:
    raise ValueError(f"artefact columns not in {b['artefact_scores']}: {sorted(missing)}")
pm = pm.join(art[list(b["artefact_columns"])].rename(columns=b["artefact_columns"]))
if pm[list(b["artefact_columns"].values())].isna().any().any():
    log.warning("samples without artefact scores: %s",
                list(pm.index[pm[list(b["artefact_columns"].values())].isna().any(axis=1)]))
pm.index.name = "sample_id"
pm.to_csv(out / "patient_meta.tsv", sep="\t")
written.append(str(out / "patient_meta.tsv"))
log.info("patient_meta: %d samples; response %s", len(pm), pm["response"].value_counts().to_dict())

# %% All-cells profile and the genes left out of every PCA
genes = pd.Index(a.var_names.astype(str))
sums, keys = aggregate_counts(counts, sample)
m = pd.DataFrame(sums.toarray().round().astype(np.int64), columns=genes, index=pd.Index(keys, name="sample_id"))
m = m.reindex(pm.index, fill_value=0)
m.to_csv(out / "all_cells_counts.tsv", sep="\t")
pm.assign(n_cells=pm["n_cells_total"]).to_csv(out / "all_cells_meta.tsv", sep="\t")
exc = excluded_genes(genes, cfg["hvg_exclude_sets"], b["varpart"]["pca_exclude_sets"], cfg.get("hvg_keep"))
exc.to_csv(out / "pca_excluded_genes.tsv", sep="\t", index=False)
written += [str(out / f) for f in ("all_cells_counts.tsv", "all_cells_meta.tsv", "pca_excluded_genes.tsv")]
log.info("PCA exclusion: %d genes (%s)", len(exc), exc["set"].value_counts().to_dict())

# %% Aggregate per level
for level in b["build_levels"]:
    col = f"celltypist_{level}"
    lab = obs[col].astype(str)
    d = out / level
    d.mkdir(parents=True, exist_ok=True)
    sums, keys = aggregate_counts(counts, sample + "\t" + lab)
    keys = keys.str.split("\t", expand=True).set_names(["sample_id", "cell_type"])
    cell_counts = pd.crosstab(sample, lab).reindex(pm.index, fill_value=0)
    cell_counts.index.name = "sample_id"
    cell_counts.to_csv(d / "cell_counts.tsv", sep="\t")
    cts = sorted(lab.unique())
    index = pd.DataFrame({"cell_type": cts, "slug": [slugify(c) for c in cts]})
    if index["slug"].duplicated().any():
        raise ValueError(f"{level}: duplicated slugs {list(index.loc[index['slug'].duplicated(), 'cell_type'])}")
    index["n_cells"] = [int(cell_counts[c].sum()) for c in cts]
    for t in b["variants"]["min_cells"]:   # samples with enough cells for a profile, at each threshold (D-008)
        index[f"n_samples_ge_{t}"] = [int((cell_counts[c] >= t).sum()) for c in cts]
    index.to_csv(d / "index.tsv", sep="\t", index=False)
    written += [str(d / "cell_counts.tsv"), str(d / "index.tsv")]
    for ct, slug in zip(index["cell_type"], index["slug"]):
        rows = np.flatnonzero(keys.get_level_values("cell_type") == ct)
        m = pd.DataFrame(sums[rows].toarray().round().astype(np.int64), columns=genes,
                         index=pd.Index(keys.get_level_values("sample_id")[rows], name="sample_id"))
        m = m.reindex(pm.index, fill_value=0)       # all samples, zeros where a sample has no cells of this type
        meta = pm.assign(n_cells=cell_counts[ct])
        m.to_csv(d / f"{slug}_counts.tsv", sep="\t")
        meta.to_csv(d / f"{slug}_meta.tsv", sep="\t")
        written += [str(d / f"{slug}_counts.tsv"), str(d / f"{slug}_meta.tsv")]
    log.info("%s: %d cell types; with >= %s cells in every sample: %s", level, len(index), b["variants"]["min_cells"],
             [int((index[f"n_samples_ge_{t}"] == len(pm)).sum()) for t in b["variants"]["min_cells"]])

write_session_info(out, __file__, {str(obj): md5, str(path(b["artefact_scores"])): md5sum(path(b["artefact_scores"]))},
                   written)
log.info("wrote %d files to %s", len(written), out)
