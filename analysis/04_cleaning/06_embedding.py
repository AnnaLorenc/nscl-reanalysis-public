# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 04.6 Final embedding of the clean object (DRAFT, 2026-12-01; tested on synthetic data and a subset only)
# All cells. Input of 06 L0d / L1c (Milo).
# - HVGs: `seurat_v3` on the raw counts, `batch_key="sample_id"`, without the gene exclusion sets (default
#   `hvg_exclude_default` of common.yaml, minus `hvg_keep`); the genes stay in clean_vN.
# - PCA input: log1p CP10k of the HVGs, recomputed from the counts (identical to clean_vN `X`, which 05_build_objects
#   computed the same way; checked on `x_check_cells` cells), so X itself is not loaded (memory).
# - z-scale + clip (`scale_clip`; null = no scaling), PCA (`n_pcs_compute`, randomised solver with the seed), kNN on
#   `n_pcs` PCs, UMAP, Leiden at `resolutions`. Harmony on sample_id only if `integration: harmony` (§4.3.3); then
#   `X_pca_harmony` is added and used for kNN / UMAP / Leiden, `X_pca` is kept.
# - Cells with any flag in `exclude_cell_flags` (common.yaml, D-046) are left out before HVG selection; the 06
#   pseudobulk builder leaves out the same cells. The flags in `embedding.inspect_flags` are kept and their share per
#   Leiden cluster is written (to decide whether to remove them in a second version), plus the combinations in
#   `embedding.inspect_flag_combinations` (cells carrying all flags of a combination).
# - Output: a separate file next to clean_vN (`clean.embedding.file`; clean_vN stays frozen): the kept cells of
#   clean_vN in the same order, obs = sample_id + Leiden columns, obsm X_pca (n_pcs) [+ X_pca_harmony], X_umap;
#   uns embedding settings.
#   md5 in data/processed/MANIFEST.tsv (a different md5 for an existing name stops the run: new version instead).
# - results/04_cleaning/embedding/: embedding_settings.json, hvg_genes.tsv, hvg_excluded_genes.tsv,
#   pca_variance.tsv, cluster_summary_r<res>.tsv, excluded_cells.tsv (per sample x flag),
#   cluster_flags_r<res>.tsv (share of inspected flags per cluster), figures (elbow, UMAP by CellTypist label,
#   sample, Leiden; UMAP of the inspected flags).
# Outcome-blind: response and irAE are not read.

# %%
import json

import anndata as ad
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from anndata.io import read_elem

from nsclc_pbmc import embedding as em
from nsclc_pbmc.io import md5sum, update_manifest
from nsclc_pbmc.plotting import distinct_colours, save, umap_categorical
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
seed = cfg["seed"]
set_seed(seed)
log = get_logger("06_embedding")
c = cfg["clean"]
ec = c["embedding"]
v = c["object_version"]
out = path(c["results"]) / "embedding"
(out / "figures").mkdir(parents=True, exist_ok=True)
p_clean = path(c["processed_dir"]) / f"clean_v{v}.h5ad"
p_emb = path(c["processed_dir"]) / ec["file"].format(v=v, e=ec["version"])
if p_emb.exists():
    raise FileExistsError(f"{p_emb} exists; objects are never overwritten (new clean.embedding.version)")
ct_high, ct_low = cfg["celltypist_cols"]["high"], cfg["celltypist_cols"]["low"]
written = []

# %% Load obs, var names and the raw counts only (not X)
with h5py.File(p_clean, "r") as f:
    obs_all = read_elem(f["obs"])
    var_names = pd.Index(read_elem(f["var"]).index)
    counts = read_elem(f["layers/counts"])
counts = sp.csr_matrix(counts, dtype=np.float32)
log.info("clean_v%s: %d cells x %d genes, %d samples", v, counts.shape[0], len(var_names),
         obs_all["sample_id"].nunique())

# %% Leave out the cells with an excluded flag (D-046); the same cells are left out of the 06 pseudobulk
excl_flags, insp_flags = cfg["exclude_cell_flags"], ec["inspect_flags"]
fl = obs_all[excl_flags].astype(bool)
keep = ~fl.any(axis=1).to_numpy()
rows = np.flatnonzero(keep)                        # row numbers in clean_vN (sorted), for the X check below
exc_tab = fl.groupby(obs_all["sample_id"].astype(str), observed=True).sum()
exc_tab["any_excluded"] = pd.Series(~keep, index=obs_all.index).groupby(obs_all["sample_id"].astype(str),
                                                                         observed=True).sum()
exc_tab["n_cells"] = obs_all["sample_id"].astype(str).value_counts()
exc_tab.rename_axis("sample_id").to_csv(out / "excluded_cells.tsv", sep="\t")
written.append(str(out / "excluded_cells.tsv"))
log.info("left out: %d cells (%s per flag; a cell can carry several flags)", int((~keep).sum()),
         fl.sum().to_dict())
obs = obs_all.loc[keep, ["sample_id", ct_high, ct_low, *insp_flags]]
a = ad.AnnData(X=counts[rows], obs=obs, var=pd.DataFrame(index=var_names))
del counts

# %% Gene exclusion sets and HVGs (on counts)
sets = ec["hvg_exclude_sets"] or cfg["hvg_exclude_default"]
excl = em.excluded_genes(a.var_names, cfg["hvg_exclude_sets"], sets, cfg["hvg_keep"])
excl.to_csv(out / "hvg_excluded_genes.tsv", sep="\t", index=False)
log.info("excluded from HVG selection (sets %s): %s", sets, excl["set"].value_counts().to_dict())
hvg = em.hvg_genes(a, n_top=ec["n_hvg"], flavor="seurat_v3", batch_key="sample_id", exclude=list(excl["gene"]))
pd.Series(hvg, name="gene").to_csv(out / "hvg_genes.tsv", sep="\t", index=False)
written += [str(out / "hvg_excluded_genes.tsv"), str(out / "hvg_genes.tsv")]

# %% log1p CP10k of the HVGs from the counts (size factors from all genes, as for clean_vN X)
tot = np.asarray(a.X.sum(axis=1)).ravel()
x = a[:, hvg].X.multiply(1e4 / tot[:, None]).tocsr().astype(np.float32)
x.data = np.log1p(x.data)
del a.X
n_chk = min(ec["x_check_cells"], a.n_obs)
chk = np.sort(np.random.default_rng(seed).choice(a.n_obs, n_chk, replace=False))
hvg_idx = var_names.get_indexer(hvg)
with h5py.File(p_clean, "r") as f:
    xb = ad.io.sparse_dataset(f["X"])[rows[chk]][:, hvg_idx]
x_check_max_diff = float(abs(xb - x[chk]).max())
log.info("X[:, hvg] recomputed vs clean_v%s X on %d cells: max |difference| %.3g", v, n_chk, x_check_max_diff)
if x_check_max_diff > 1e-4:
    raise ValueError("recomputed log-normalised values differ from clean_vN X")

# %% Scale, PCA
h = ad.AnnData(X=x, obs=a.obs[[]])
if ec["scale_clip"] is not None:
    sc.pp.scale(h, max_value=ec["scale_clip"])
sc.pp.pca(h, n_comps=ec["n_pcs_compute"], random_state=seed)
var_ratio = h.uns["pca"]["variance_ratio"]
pcs = h.obsm["X_pca"]
del h, x
pd.DataFrame({"pc": np.arange(1, len(var_ratio) + 1), "variance_ratio": var_ratio,
              "cumulative": np.cumsum(var_ratio)}).to_csv(out / "pca_variance.tsv", sep="\t", index=False)
written.append(str(out / "pca_variance.tsv"))
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for ax, yscale in zip(axes, ["linear", "log"]):
    ax.plot(range(1, len(var_ratio) + 1), var_ratio, "o-", ms=3)
    ax.axvline(ec["n_pcs"], ls="--", c="grey")
    ax.set_yscale(yscale)
    ax.set_xlabel("PC"), ax.set_ylabel(f"variance ratio ({yscale} axis)")
fig.suptitle(f"Elbow plot, PCA of clean_v{v} (dashed: n_pcs = {ec['n_pcs']})", fontsize=8, x=0.01, ha="left")
fig.tight_layout()
written += save(fig, out / "figures" / "elbow")

# %% Optional Harmony, kNN, UMAP, Leiden
e = ad.AnnData(obs=a.obs[["sample_id"]].copy())
e.obsm["X_pca"] = pcs[:, :ec["n_pcs"]].astype(np.float32)
rep, harmony_info = "X_pca", None
if ec["integration"] == "harmony":
    e.obsm["X_pca_harmony"], harmony_info = em.harmony(e.obsm["X_pca"], e.obs["sample_id"], seed=seed)
    rep = "X_pca_harmony"
    log.info("Harmony converged: %s", harmony_info["converged"])
elif ec["integration"] != "none":
    raise ValueError(f"integration must be none or harmony, not {ec['integration']!r}")
em.neighbors(e, n_neighbors=ec["n_neighbors"], use_rep=rep, seed=seed)
sc.tl.umap(e, random_state=seed)
res_rows = []
for r in ec["resolutions"]:
    k = f"leiden_r{r}"
    em.leiden(e, r, key=k, seed=seed)
    cs = em.cluster_summary(e.obs[k], a.obs["sample_id"], a.obs[ct_high])
    cs.round(3).to_csv(out / f"cluster_summary_r{r}.tsv", sep="\t", index=False)
    written.append(str(out / f"cluster_summary_r{r}.tsv"))
    res_rows.append({"resolution": r, "n_clusters": e.obs[k].nunique(),
                     "ari_vs_celltypist_high": em.ari(e.obs[k], a.obs[ct_high]),
                     "ari_vs_celltypist_low": em.ari(e.obs[k], a.obs[ct_low]),
                     # purity = % of all kept cells that carry their cluster's most common label (cell-weighted)
                     "purity_vs_celltypist_high": float(pd.crosstab(np.asarray(e.obs[k]), np.asarray(a.obs[ct_high]))
                                                        .max(axis=1).sum() / e.n_obs),
                     "purity_vs_celltypist_low": float(pd.crosstab(np.asarray(e.obs[k]), np.asarray(a.obs[ct_low]))
                                                       .max(axis=1).sum() / e.n_obs),
                     "min_cluster_purity_high": float(cs["purity"].min())})
log.info("Leiden:\n%s", pd.DataFrame(res_rows).round(3).to_string())

# share of the inspected flags per cluster (and overall), for the decision on a second version (D-046)
insp = a.obs[insp_flags].astype(bool)
for combo in ec["inspect_flag_combinations"]:   # cells carrying every flag of the combination
    insp[" & ".join(f.replace("qc_flag_", "") for f in combo)] = insp[combo].all(axis=1)
insp_cols = list(insp.columns)
for r in ec["resolutions"]:
    k = f"leiden_r{r}"
    t = insp.groupby(e.obs[k], observed=True).mean()
    t.insert(0, "n_cells", e.obs[k].value_counts().reindex(t.index))
    t.insert(1, "top_celltypist", a.obs[ct_high].groupby(e.obs[k], observed=True).agg(lambda x: x.value_counts().index[0]))
    t.loc["all"] = [len(insp), "all", *insp.mean().to_list()]
    t.rename_axis("cluster").round(4).to_csv(out / f"cluster_flags_r{r}.tsv", sep="\t")
    written.append(str(out / f"cluster_flags_r{r}.tsv"))
# summary figure per resolution: cluster size, top CellTypist label, share of each inspected flag (bar) against the
# overall share (dashed line); clusters ordered by size
for r in ec["resolutions"]:
    t = pd.read_csv(out / f"cluster_flags_r{r}.tsv", sep="\t", dtype={"cluster": str}).set_index("cluster")
    allrow, t = t.loc["all"], t.drop(index="all").sort_values("n_cells", ascending=False)
    ylab = [f"{c}  {lab}  (n={int(n):,})" for c, lab, n in zip(t.index, t["top_celltypist"], t["n_cells"])]
    fig, axes = plt.subplots(1, len(insp_cols), figsize=(3.2 * len(insp_cols) + 2.5, 0.28 * len(t) + 1.2),
                             sharey=True, squeeze=False)
    for ax, fcol in zip(axes[0], insp_cols):
        share = 100 * t[fcol].astype(float)
        ax.barh(range(len(t)), share, color="#d62728")
        ax.axvline(100 * float(allrow[fcol]), ls="--", c="k", lw=0.8)
        ax.set_xlabel(f"% of the cluster's cells\n(dashed: % of all {int(allrow['n_cells']):,} cells)", fontsize=7)
        ax.set_title(fcol.replace("qc_flag_", ""), fontsize=8)
        ax.tick_params(labelsize=6)
    axes[0][0].set_yticks(range(len(t)), ylab, fontsize=6)
    axes[0][0].invert_yaxis()
    fig.suptitle(f"Flagged cells (kept in the embedding) per Leiden cluster, resolution {r}: clean_v{v} without "
                 f"{int((~keep).sum()):,} excluded cells", fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    written += save(fig, out / "figures" / f"cluster_flags_r{str(r).replace('.', 'p')}")   # save() drops ".<x>"
fig, axes = plt.subplots(1, len(insp_cols), figsize=(5 * len(insp_cols), 5), squeeze=False)
for ax, fcol in zip(axes[0], insp_cols):
    lab = insp[fcol].map({True: "flagged", False: "other"})
    umap_categorical(ax, e.obsm["X_umap"], lab, {"flagged": "#d62728", "other": "#d0d0d0"},
                     title=f"{fcol} ({int(insp[fcol].sum())} cells)", seed=seed)
fig.tight_layout()
written += save(fig, out / "figures" / "umap_inspected_flags")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, col, src in [(axes[0], ct_high, a.obs), (axes[1], "sample_id", a.obs),
                     (axes[2], f"leiden_r{ec['resolutions'][0]}", e.obs)]:
    lab = src[col].astype(str)
    umap_categorical(ax, e.obsm["X_umap"], lab, dict(zip(sorted(lab.unique()), distinct_colours(lab.nunique()))),
                     title=col, seed=seed, legend_counts=False)
fig.tight_layout()
written += save(fig, out / "figures" / "umap")
e.obsp.clear()   # the kNN graph is not stored: 06 L1c builds its own graph (Milo k) from X_pca
e.uns.pop("neighbors", None)

# %% Settings and the embedding file (never overwritten: a changed md5 stops update_manifest)
settings = {"object": p_clean.name, "object_md5": md5sum(p_clean), "embedding_version": ec["version"],
            "hvg_exclude_sets": sets, "n_excluded_genes": len(excl), "n_hvg": len(hvg), "hvg_flavor": "seurat_v3",
            "hvg_batch_key": "sample_id", "scale_clip": ec["scale_clip"], "n_pcs_compute": ec["n_pcs_compute"],
            "n_pcs": ec["n_pcs"], "variance_ratio_n_pcs": float(var_ratio[:ec["n_pcs"]].sum()),
            "integration": ec["integration"], "harmony_convergence": harmony_info, "n_neighbors": ec["n_neighbors"],
            "resolutions": ec["resolutions"], "leiden": res_rows, "x_check_max_diff": x_check_max_diff,
            "seed": seed, "scanpy": sc.__version__, "anndata": ad.__version__, "n_cells": int(e.n_obs),
            "exclude_cell_flags": excl_flags, "n_cells_excluded": int((~keep).sum()), "inspect_flags": insp_flags,
            "inspect_flag_combinations": ec["inspect_flag_combinations"]}
e.uns["embedding_settings_json"] = json.dumps(settings, default=str)   # as text: nested lists/None do not write
e.write_h5ad(p_emb, compression="gzip")
(out / "embedding_settings.json").write_text(json.dumps(settings, indent=2, default=str))
written += [str(p_emb), str(out / "embedding_settings.json")]
update_manifest(p_emb.parent / "MANIFEST.tsv", [p_emb], source="analysis/04_cleaning/06_embedding.py")

write_session_info(out.parent, "06_embedding.py", inputs={str(p_clean): settings["object_md5"]}, outputs=written)
log.info("wrote %d files", len(written))
