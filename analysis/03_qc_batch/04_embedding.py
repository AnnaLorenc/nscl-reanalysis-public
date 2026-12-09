# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.3 De novo embeddings and clustering (diagnostics only)
# Nothing here is used for inference.
# - Default arm, unintegrated: HVGs (seurat_v3 on counts, batch_key sample_id) without the default exclusion sets,
#   z-scale + clip, PCA; PC-number scan (ARI against n_pcs); kNN, UMAP; Leiden resolution scan; subsample stability.
# - Paper-like arm: HVGs (flavor seurat), regress out nUMI and nGenes (no % mito), scale, 21 PCs, Harmony on sample,
#   kNN, UMAP. Their Louvain is replaced by Leiden (no louvain package); the resolution is chosen to match the
#   paper's 11 major types (Seurat and scanpy resolutions are not equivalent).
# - Comparisons: arm vs arm (ARI), each arm vs CellTypist High / Low (ARI, purity). The kNN preservation against
#   the author UMAP was dropped (2026-11-17: not interpretable without a reference value).
# - n_pcs = 21 (D-013); PC scan 15-29 in steps of 2; Harmony convergence written to embedding_settings.json.
# Inputs: `annotated.h5ad`, `data/interim/03_cell_qc.parquet`, `patients.tsv`, `sex_calls.tsv`.
# Outputs: `data/interim/03_embeddings.h5ad` (obs + obsm only) and `results/03_qc_batch/embedding/`.

# %%
import json

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from nsclc_pbmc import embedding as em
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import distinct_colours, save, umap_categorical, umap_feature
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
seed = cfg["seed"]
set_seed(seed)
log = get_logger("04_embedding")
ec = cfg["embedding"]
out = path(cfg["outputs"]["results_03"]) / "embedding"
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {"annotated": path(cfg["inputs"]["annotated"]), "cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]),
       "patients": path(cfg["outputs"]["patients"]), "sex": path(cfg["outputs"]["sex_calls"])}
p_emb = path(cfg["outputs"]["interim_03_embeddings"])
written = []

# %% Load
adata = read_h5ad(src["annotated"])
cells = pd.read_parquet(src["cell_qc"], columns=["sample_id", "celltype_high", "celltype_low", "n_umi", "n_genes",
                                                 "log1p_n_umi", "frac_malat1"])
if not (adata.obs_names == cells.index).all():
    raise ValueError("cell order differs between annotated.h5ad and 03_cell_qc.parquet")
pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
sex = pd.read_csv(src["sex"], sep="\t", index_col=0)["sex_inferred"]
obs = cells.copy()
obs["response"] = obs["sample_id"].map(pat["response"])
obs["irae_cat"] = obs["sample_id"].map(pat["irae_cat"])
obs["sex"] = obs["sample_id"].map(sex)
adata.obs = obs

# %% Gene exclusion sets (default) and HVGs
excl = em.excluded_genes(adata.var_names, cfg["hvg_exclude_sets"], cfg["hvg_exclude_default"], cfg["hvg_keep"])
excl.to_csv(out / "hvg_excluded_genes.tsv", sep="\t", index=False)
written.append(str(out / "hvg_excluded_genes.tsv"))
log.info("excluded from HVG selection: %s", excl["set"].value_counts().to_dict())
hvg = em.hvg_genes(adata, n_top=ec["n_hvg"], flavor="seurat_v3", layer="counts", batch_key="sample_id",
                   exclude=list(excl["gene"]))
pd.Series(hvg, name="gene").to_csv(out / "hvg_genes_unintegrated.tsv", sep="\t", index=False)
written.append(str(out / "hvg_genes_unintegrated.tsv"))

# %% Default arm: unintegrated PCA
x = adata[:, hvg].copy()
x.layers.clear()
sc.pp.scale(x, max_value=ec["scale_clip"])
n_comp = max(ec["elbow_n_pcs"], *ec["pcs_scan"])
sc.pp.pca(x, n_comps=n_comp, random_state=seed)
pcs = x.obsm["X_pca"]
var_ratio = x.uns["pca"]["variance_ratio"]
del x
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for ax, yscale in zip(axes, ["linear", "log"]):
    ax.plot(range(1, n_comp + 1), var_ratio, "o-", ms=3)
    ax.axvline(ec["n_pcs"], ls="--", c="grey")
    ax.set_yscale(yscale)
    ax.set_xlabel("PC"), ax.set_ylabel(f"variance ratio ({yscale} axis)")
fig.suptitle(f"Elbow plot, unintegrated PCA (dashed: n_pcs = {ec['n_pcs']})", fontsize=8, x=0.01, ha="left")
fig.tight_layout()
written += save(fig, out / "figures" / "elbow_unintegrated")

e = ad.AnnData(obs=adata.obs.copy())
e.obsm["X_pca_unint"] = pcs[:, :ec["n_pcs"]]

# PC-number scan: Leiden at a fixed resolution for each n_pcs, ARI against the default n_pcs
scan = {}
for n in ec["pcs_scan"]:
    tmp = ad.AnnData(obs=pd.DataFrame(index=adata.obs_names))
    tmp.obsm["X"] = pcs[:, :n]
    em.neighbors(tmp, n_neighbors=ec["n_neighbors"], use_rep="X", seed=seed)
    scan[n] = em.leiden(tmp, ec["pcs_scan_resolution"], key="c", seed=seed).to_numpy()
    log.info("PC scan: %d PCs -> %d clusters", n, len(set(scan[n])))
pcs_scan = pd.DataFrame([{"n_pcs": n, "n_clusters": len(set(c)), "ari_vs_default": em.ari(c, scan[ec["n_pcs"]])}
                         for n, c in scan.items()])
pcs_scan.to_csv(out / "pcs_scan.tsv", sep="\t", index=False)
written.append(str(out / "pcs_scan.tsv"))

# kNN, UMAP, resolution scan on the default number of PCs
em.neighbors(e, n_neighbors=ec["n_neighbors"], use_rep="X_pca_unint", seed=seed)
sc.tl.umap(e, random_state=seed)
e.obsm["X_umap_unint"] = e.obsm.pop("X_umap")
res_rows = []
for r in ec["resolutions"]:
    k = f"leiden_unint_r{r}"
    em.leiden(e, r, key=k, seed=seed)
    res_rows.append({"arm": "unintegrated", "resolution": r, "n_clusters": e.obs[k].nunique(),
                     "ari_vs_celltypist_high": em.ari(e.obs[k], e.obs["celltype_high"]),
                     "ari_vs_celltypist_low": em.ari(e.obs[k], e.obs["celltype_low"])})
log.info("resolution scan:\n%s", pd.DataFrame(res_rows).round(3).to_string())

# Subsample stability at the low and high resolution: cluster 80 % subsamples, ARI against the full clustering
rng = np.random.default_rng(seed)
stab = []
for r in (ec["low_resolution"], ec["high_resolution"]):
    full = e.obs[f"leiden_unint_r{r}"].to_numpy()
    for i in range(ec["subsample_n"]):
        idx = np.sort(rng.choice(e.n_obs, int(ec["subsample_frac"] * e.n_obs), replace=False))
        tmp = ad.AnnData(obs=pd.DataFrame(index=e.obs_names[idx]))
        tmp.obsm["X"] = e.obsm["X_pca_unint"][idx]
        em.neighbors(tmp, n_neighbors=ec["n_neighbors"], use_rep="X", seed=seed + i + 1)
        c = em.leiden(tmp, r, key="c", seed=seed + i + 1)
        stab.append({"resolution": r, "subsample": i + 1, "ari_vs_full": em.ari(c, full[idx])})
stab = pd.DataFrame(stab)
stab.to_csv(out / "subsample_stability.tsv", sep="\t", index=False)
written.append(str(out / "subsample_stability.tsv"))

# %% Paper-like arm
pc = ec["paper"]
excl_paper = list(excl["gene"])  # default exclusion sets (a variant without them is not run)
hvg_p = em.hvg_genes(adata, n_top=pc["n_hvg"], flavor=pc["flavor"], exclude=excl_paper)
x = adata[:, hvg_p].copy()
x.layers.clear()
del adata
sc.pp.regress_out(x, pc["regress_out"])
sc.pp.scale(x, max_value=ec["scale_clip"])
sc.pp.pca(x, n_comps=pc["n_pcs"], random_state=seed)
e.obsm["X_pca_paper"] = x.obsm["X_pca"]
del x
e.obsm["X_pca_harmony_paper"], harmony_info = em.harmony(e.obsm["X_pca_paper"], e.obs[pc["harmony_key"]], seed=seed)
log.info("Harmony: %d objective values, last relative decrease %.4g, converged: %s", len(harmony_info["objective"]),
         harmony_info["last_relative_decrease"], harmony_info["converged"])
em.neighbors(e, n_neighbors=ec["n_neighbors"], use_rep="X_pca_harmony_paper", seed=seed, key_added="paper")
best = None
for r in pc["resolutions"]:
    k = f"leiden_paper_r{r}"
    em.leiden(e, r, key=k, seed=seed, neighbors_key="paper")
    n = e.obs[k].nunique()
    res_rows.append({"arm": "paper", "resolution": r, "n_clusters": n,
                     "ari_vs_celltypist_high": em.ari(e.obs[k], e.obs["celltype_high"]),
                     "ari_vs_celltypist_low": em.ari(e.obs[k], e.obs["celltype_low"])})
    if best is None or abs(n - pc["target_n_clusters"]) < abs(e.obs[f"leiden_paper_r{best}"].nunique() - pc["target_n_clusters"]):
        best = r
e.obs["leiden_paper_matched"] = e.obs[f"leiden_paper_r{best}"]
log.info("paper arm: resolution %s gives %d clusters (target %d)", best, e.obs["leiden_paper_matched"].nunique(),
         pc["target_n_clusters"])
sc.tl.umap(e, random_state=seed, neighbors_key="paper")
e.obsm["X_umap_paper"] = e.obsm.pop("X_umap")

res = pd.DataFrame(res_rows)
res.to_csv(out / "resolution_scan.tsv", sep="\t", index=False)
written.append(str(out / "resolution_scan.tsv"))

# %% Comparisons
lo, hi = f"leiden_unint_r{ec['low_resolution']}", f"leiden_unint_r{ec['high_resolution']}"
cmp = pd.DataFrame([
    {"comparison": f"unintegrated r{ec['low_resolution']} vs paper matched", "ari": em.ari(e.obs[lo], e.obs["leiden_paper_matched"])},
    {"comparison": f"unintegrated r{ec['high_resolution']} vs paper matched", "ari": em.ari(e.obs[hi], e.obs["leiden_paper_matched"])},
    *[{"comparison": f"{c} vs CellTypist {m}", "ari": em.ari(e.obs[c], e.obs[f"celltype_{m}"])}
      for c in (lo, hi, "leiden_paper_matched") for m in ("high", "low")],
]).rename(columns={"ari": "value"})
cmp.round(4).to_csv(out / "arm_comparison.tsv", sep="\t", index=False)
written.append(str(out / "arm_comparison.tsv"))
for arm, key in [("unintegrated_low", lo), ("unintegrated_high", hi), ("paper", "leiden_paper_matched")]:
    cs = em.cluster_summary(e.obs[key], e.obs["sample_id"], e.obs["celltype_high"])
    cs.round(3).to_csv(out / f"cluster_summary_{arm}.tsv", sep="\t", index=False)
    written.append(str(out / f"cluster_summary_{arm}.tsv"))

# %% Figures: PC scan, UMAP grids
fig, ax = plt.subplots(figsize=(4, 3))
ax.plot(pcs_scan["n_pcs"], pcs_scan["ari_vs_default"], "o-")
ax.set_xlabel("number of PCs"), ax.set_ylabel(f"ARI vs {ec['n_pcs']} PCs")
ax.set_title(f"Cluster stability across PCs (Leiden r = {ec['pcs_scan_resolution']})", fontsize=8, loc="left")
written += save(fig, out / "figures" / "pcs_scan")

def cat_colours(s, fixed=None):
    lv = list(pd.unique(s.astype(str)))
    return fixed or dict(zip(sorted(lv), distinct_colours(len(lv))))

panels = [("sample_id", None), ("response", cfg["colours"]["response"]), ("irae_cat", cfg["colours"]["irae"]),
          ("sex", {"male": "#4C72B0", "female": "#DD8452"}), ("celltype_high", None), ("celltype_low", None)]
for arm, um, clusters in [("unintegrated", "X_umap_unint", [lo]), ("paper", "X_umap_paper", ["leiden_paper_matched"])]:
    xy = e.obsm[um]
    cols = panels + [(c, None) for c in clusters]
    fig, axes = plt.subplots(2, 4, figsize=(24, 11))
    for ax, (c, pal) in zip(axes.ravel(), cols):
        nlev = e.obs[c].nunique()
        umap_categorical(ax, xy, e.obs[c], cat_colours(e.obs[c], pal), title=c, size=0.2, legend_counts=False,
                         legend_cols=3 if nlev > 40 else 2 if nlev > 15 else 1, legend_fontsize=4 if nlev > 40 else 5)
    umap_feature(axes.ravel()[len(cols)], xy, np.log10(e.obs["n_umi"].to_numpy(dtype=float)), title="nUMI (log10)",
                 size=0.2, robust=True, cbar_label="log10 nUMI (1st-99th percentile)")
    for ax in axes.ravel()[len(cols) + 1:]:
        ax.set_visible(False)
    fig.suptitle(f"UMAP, {arm} arm", x=0.01, ha="left")
    fig.tight_layout()
    written += save(fig, out / "figures" / f"umap_grid_{arm}")

# %% Save embeddings (obs + obsm only) and settings
e.obsp = {}
e.uns = {}
e.write_h5ad(p_emb)
written.append(str(p_emb))
settings = {"hvg_exclude_sets": cfg["hvg_exclude_default"], "n_excluded_genes": len(excl), "n_hvg": ec["n_hvg"],
            "n_pcs": ec["n_pcs"], "n_neighbors": ec["n_neighbors"], "resolutions": ec["resolutions"],
            "paper_resolution_matched": best, "paper": pc, "harmony_convergence": harmony_info, "seed": seed,
            "scanpy": sc.__version__,
            "embeddings_md5": md5sum(p_emb)}
(out / "embedding_settings.json").write_text(json.dumps(settings, indent=2, default=str))
written.append(str(out / "embedding_settings.json"))
write_session_info(out.parent, "04_embedding.py", inputs={str(p): md5sum(p) for p in src.values()}, outputs=written)
log.info("done")
