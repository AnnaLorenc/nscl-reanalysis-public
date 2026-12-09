# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.4 Sample-handling / ex vivo artefact signatures
# Per-cell scores (scanpy `score_genes`: mean expression of
# the set minus a matched random control set) on the log-normalised X:
# - storage time at room temperature (Massoni-Badosa et al., Genome Biol 2020;21:112, PBMC signature, Additional
#   file 4): `storage_score` = up-regulated score minus down-regulated score;
# - MSigDB Hallmark hypoxia and TNFA_SIGNALING_VIA_NFKB;
# - ex vivo activation (Marsh et al. 2022, as used for PBMC by Andriamboavonjy et al. 2023; D-040), heat-shock and
#   the paper's monocyte inflammatory genes (config `artefact.gene_sets`).
# Gene-set files and md5: `data/external/MANIFEST.tsv`.
# Then: per sample and per sample x major cell type means; by outcome; and whether a sample's score is high in all
# cell types (global, possibly technical) or in one (Spearman correlation of the per-sample means between cell types).
# Heatmaps show z-scores per cell type (column): the per-sample mean standardised across samples, so a sample's
# position within each cell type is visible regardless of the cell type's baseline (2026-11-17).
# "Additional: paper findings" (end of the report): monocyte inflammatory against ex vivo activation score in monocytes.
# Outputs in `results/03_qc_batch/artefact/` (incl. gene_set_genes.tsv: every listed gene and whether it is present).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import save, strips_by_group, value_heatmap
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
seed = cfg["seed"]
set_seed(seed)
log = get_logger("06_artefact_scores")
ac = cfg["artefact"]
out = path(cfg["outputs"]["results_03"]) / "artefact"
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {"annotated": path(cfg["inputs"]["annotated"]), "cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]),
       "patients": path(cfg["outputs"]["patients"]),
       **{k: path(v) for k, v in ac["gene_set_files"].items()}}
written = []

# %% Gene sets
sets = dict(ac["gene_sets"])
for k, f in ac["gene_set_files"].items():
    sets[k] = [g.strip() for g in path(f).read_text().splitlines() if g.strip()]

# %% Load and score
adata = read_h5ad(src["annotated"])
del adata.layers["counts"]
cells = pd.read_parquet(src["cell_qc"], columns=["sample_id", "celltype_high"])
if not (adata.obs_names == cells.index).all():
    raise ValueError("cell order differs between annotated.h5ad and 03_cell_qc.parquet")
present = {}
genes_present = set(adata.var_names)
for k, genes in sets.items():
    g = [x for x in genes if x in adata.var_names]
    present[k] = (len(g), len(genes))
    if len(g) < ac["min_genes_present"]:
        log.warning("%s: only %d of %d genes present, not scored", k, len(g), len(genes))
        continue
    sc.tl.score_genes(adata, g, score_name=k, random_state=seed)
scores = adata.obs[[k for k in sets if k in adata.obs.columns]].copy()
del adata
if {"massoni_badosa_storage_up", "massoni_badosa_storage_down"} <= set(scores.columns):
    scores["storage_score"] = scores["massoni_badosa_storage_up"] - scores["massoni_badosa_storage_down"]
pd.DataFrame([{"gene_set": k, "n_present": a, "n_listed": b} for k, (a, b) in present.items()]).to_csv(
    out / "gene_sets_used.tsv", sep="\t", index=False)
pd.DataFrame([{"gene_set": k, "gene": g_, "present_in_data": g_ in genes_present}
              for k, gs in sets.items() for g_ in gs]).to_csv(out / "gene_set_genes.tsv", sep="\t", index=False)
written += [str(out / "gene_sets_used.tsv"), str(out / "gene_set_genes.tsv")]
cols = list(scores.columns)
d = cells.join(scores)

# %% Per sample and per sample x cell type
pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
resp, irae = cfg["vocab"]["response_levels"], cfg["vocab"]["irae_levels"]
order = list(pat.assign(r=pd.Categorical(pat["response"], resp), i=pd.Categorical(pat["irae_cat"], irae))
             .sort_values(["r", "i"]).index)
per_sample = d.groupby("sample_id")[cols].mean().loc[order].join(pat[["response", "irae_cat"]])
per_sample.round(4).to_csv(out / "artefact_scores_by_sample.tsv", sep="\t")
g = d.groupby(["sample_id", "celltype_high"])
per_ct = g[cols].mean().join(g.size().rename("n_cells")).reset_index()
per_ct = per_ct[per_ct["n_cells"] >= ac["min_cells"]]
per_ct.round(4).to_csv(out / "artefact_scores_by_sample_celltype.tsv", sep="\t", index=False)
written += [str(out / "artefact_scores_by_sample.tsv"), str(out / "artefact_scores_by_sample_celltype.tsv")]

# global vs cell-type-specific: correlation of per-sample means between the main cell types
main = cfg["qc"]["lineages_violin"]
rows = []
for k in cols:
    w = per_ct.pivot(index="sample_id", columns="celltype_high", values=k)[[c for c in main if c in per_ct["celltype_high"].unique()]]
    cor = w.corr(method="spearman").to_numpy()
    rows.append({"score": k, "median_spearman_between_celltypes": float(np.nanmedian(cor[np.triu_indices_from(cor, 1)]))})
glob_ = pd.DataFrame(rows)
glob_.round(3).to_csv(out / "artefact_global_vs_celltype.tsv", sep="\t", index=False)
written.append(str(out / "artefact_global_vs_celltype.tsv"))
log.info("between-cell-type agreement of per-sample scores:\n%s", glob_.round(2).to_string())

# %% Figures
col_resp = pat["response"].map(cfg["colours"]["response"])
for k in cols:
    w = per_ct.pivot(index="sample_id", columns="celltype_high", values=k).reindex(order)
    w = w[[c for c in w.columns if w[c].notna().sum() >= 10]]
    zw = (w - w.mean()) / w.std()
    fig = value_heatmap(zw, title=f"{k}: per-sample mean score, z-scored within each Immune_All_High label "
                        f"(column) across samples (grey: < {ac['min_cells']} cells)", cbar_label="z (by column)",
                        row_colours=col_resp, fmt="{:.1f}", cmap="RdBu_r")
    written += save(fig, out / "figures" / f"heatmap_{k}")
for col, lv, colours in [("response", resp, cfg["colours"]["response"]), ("irae_cat", irae, cfg["colours"]["irae"])]:
    fig = strips_by_group(per_sample[cols], per_sample[col], lv, colours,
                          title=f"Artefact scores per sample (mean over all cells) by {col}; one point = one patient")
    written += save(fig, out / "figures" / f"strips_by_{col}")
    mono = per_ct[per_ct["celltype_high"] == "Monocytes"].set_index("sample_id")[cols]
    fig = strips_by_group(mono, pat[col], lv, colours,
                          title=f"Artefact scores in monocytes (mean per sample) by {col}; one point = one patient")
    written += save(fig, out / "figures" / f"strips_monocytes_by_{col}")

# Additional (paper findings): monocyte inflammatory against ex vivo activation score, in monocytes, per patient
mono = per_ct[per_ct["celltype_high"] == "Monocytes"].set_index("sample_id").join(pat[["response", "irae_cat"]])
if {"monocyte_inflammatory", "ex_vivo_activation_marsh"} <= set(mono.columns):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for lv in irae:
        m_ = mono[mono["irae_cat"] == lv]
        ne = m_["response"] == "NE"
        ax.scatter(m_.loc[~ne, "ex_vivo_activation_marsh"], m_.loc[~ne, "monocyte_inflammatory"], s=30,
                   c=cfg["colours"]["irae"][lv], edgecolors="k", linewidths=0.3, label=lv)
        ax.scatter(m_.loc[ne, "ex_vivo_activation_marsh"], m_.loc[ne, "monocyte_inflammatory"], s=45, marker="D",
                   c=cfg["colours"]["irae"][lv], edgecolors="k", linewidths=0.6, label=f"{lv}, NE" if ne.any() else None)
    rho = mono[["ex_vivo_activation_marsh", "monocyte_inflammatory"]].corr(method="spearman").iloc[0, 1]
    ax.set_xlabel("ex vivo activation score, Marsh (monocytes, mean per patient)", fontsize=8)
    ax.set_ylabel("monocyte inflammatory score\n(IL1B, CXCL8, CXCL2, CCL3, EREG, TNF)", fontsize=8)
    ax.legend(fontsize=7, frameon=False, title="irAE (diamond = response NE)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Monocytes: paper's inflammatory genes vs ex vivo activation (Marsh); Spearman {rho:.2f}, "
                 f"n = {len(mono)} patients", fontsize=8, loc="left")
    written += save(fig, out / "figures" / "monocyte_inflammatory_vs_ex_vivo_activation_marsh")

write_session_info(out.parent, "06_artefact_scores.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=written)
