# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.1 Cell-level QC metrics (flag only, nothing filtered)
# % mito is not available (genes removed, D-001).
# Metrics from raw counts (`ingested.h5ad`): nUMI, nGenes, fraction of UMIs from haemoglobin genes, platelet genes
# (PPBP, PF4) and MALAT1. MAD flags per sample x CellTypist Immune_All_High label, both tails (config `qc`).
# Report layout (2026-11-17): cell quality (nUMI, nGenes, MALAT1) in report §3.1; haemoglobin and platelet figures
# are made here but shown in report §3.2. The summary heatmap and outcome strips are made by 08.
# Outputs: `data/interim/03_cell_qc.parquet` (per cell; read by 02_lineage_markers and 08) and in
# `results/03_qc_batch/cell_qc/`: sample_metrics.tsv (incl. MALAT1 medians per major cell type),
# sample_x_celltype_medians.tsv, mad_flags_by_sample_celltype.tsv, malat1_t_subsets.tsv, figures (UMAPs, per-sample
# violins and bars, sample x cell type heatmaps, lineage violins, platelet / haemoglobin / MALAT1 hexbins).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal

from nsclc_pbmc import qc
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import (
    hexbin_panels,
    per_sample_boxes,
    sample_panels_vertical,
    save,
    strips_by_group,
    umap_feature,
    value_heatmap,
)
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("01_cell_qc")
q = cfg["qc"]
out = path(cfg["outputs"]["results_03"]) / "cell_qc"
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {k: path(cfg["inputs"][k]) for k in ("ingested", "annotated")}
src.update(patients=path(cfg["outputs"]["patients"]), sex=path(cfg["outputs"]["sex_calls"]))
p_cells = path(cfg["outputs"]["interim_03_cell_qc"])
p_cells.parent.mkdir(parents=True, exist_ok=True)
written = []

# %% Load: raw counts + labels (same cells, same order)
ing = read_h5ad(src["ingested"])
ann = read_h5ad(src["annotated"], backed=True)
if not (ing.obs_names == ann.obs_names).all():
    raise ValueError("ingested and annotated objects have different cells or order")
pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
sex = pd.read_csv(src["sex"], sep="\t", index_col=0)["sex_inferred"]
resp, irae = cfg["vocab"]["response_levels"], cfg["vocab"]["irae_levels"]
order = list(pat.assign(r=pd.Categorical(pat["response"], resp), i=pd.Categorical(pat["irae_cat"], irae))
             .sort_values(["r", "i"]).index)
col_resp = pat["response"].map(cfg["colours"]["response"])

# %% Per-cell metrics
m = qc.cell_metrics(ing.X, ing.var_names, hb_genes=q["hb_genes"], platelet_genes=q["platelet_genes"],
                    malat1_gene=q["malat1_gene"], extra_genes=[*q["platelet_genes"], q["platelet_check_gene"]])
m.index = ing.obs_names
cells = pd.DataFrame({"sample_id": ing.obs["sample_id"].astype(str).to_numpy(),
                      "celltype_high": ann.obs[cfg["celltypist_cols"]["high"]].astype(str).to_numpy(),
                      "celltype_low": ann.obs[cfg["celltypist_cols"]["low"]].astype(str).to_numpy()},
                     index=ing.obs_names).join(m)
cells["lineage"] = cells["celltype_high"].map(cfg["lineage_of_celltype"]).fillna("other")
cells["hb_high"] = cells["frac_hb"] > q["hb_high_frac"]
cells["platelet_high"] = cells["frac_platelet"] > q["platelet_high_frac"]
umap = np.asarray(ann.obsm["X_umap"])
del ing

# %% MAD flags per sample x cell type, both tails
flags = qc.mad_flags(cells, ["sample_id", "celltype_high"], q["mad_metrics"], n_mad=q["mad_n"],
                     min_cells=q["mad_min_cells"])
cells = cells.join(flags)
cells["mad_any"] = flags.any(axis=1)
cells.to_parquet(p_cells)
written.append(str(p_cells))
log.info("cells with any MAD flag: %d of %d (%.2f%% of all cells)", cells["mad_any"].sum(), len(cells),
         100 * cells["mad_any"].mean())

# %% Per-sample summary
g = cells.groupby("sample_id")
sm = pd.DataFrame({
    "n_cells": g.size(),
    "median_n_umi": g["n_umi"].median(), "median_n_genes": g["n_genes"].median(),
    "frac_cells_hb_high": g["hb_high"].mean(),
    "frac_cells_hb_high_non_rbc": cells[cells["lineage"] != "RBC"].groupby("sample_id")["hb_high"].mean(),
    "frac_cells_platelet_high": g["platelet_high"].mean(),
    "median_frac_malat1": g["frac_malat1"].median(),
    "frac_cells_mad_flag": g["mad_any"].mean(),
}).loc[order]
# MALAT1 per major cell type (T cells are the most sensitive; agreed 2026-11-17)
for ct in q["lineages_violin"]:
    sm[f"median_frac_malat1_{ct.replace(' ', '_')}"] = (
        cells[cells["celltype_high"] == ct].groupby("sample_id")["frac_malat1"].median())
sm = sm.join(pat[["response", "irae_cat"]]).join(sex.rename("sex"))
sm.to_csv(out / "sample_metrics.tsv", sep="\t")
written.append(str(out / "sample_metrics.tsv"))

gc = cells.groupby(["sample_id", "celltype_high"])
med = gc[["n_umi", "n_genes", "frac_malat1"]].median().join(gc.size().rename("n_cells")).reset_index()
med.to_csv(out / "sample_x_celltype_medians.tsv", sep="\t", index=False)
madt = gc[list(flags.columns)].mean().join(gc.size().rename("n_cells")).reset_index()
madt.to_csv(out / "mad_flags_by_sample_celltype.tsv", sep="\t", index=False)
written += [str(out / "sample_x_celltype_medians.tsv"), str(out / "mad_flags_by_sample_celltype.tsv")]

# %% Figures: UMAPs coloured by each metric (author UMAP)
# quality metrics (report §3.1): own scale per panel, 1st-99th percentile; contamination metrics (report §3.2)
for name, metrics_umap, robust in [
        ("umap_qc_metrics", {"n_umi": "nUMI (log10)", "n_genes": "nGenes (log10)", "frac_malat1": "MALAT1 fraction"},
         True),
        ("umap_hb_platelet", {"frac_hb": "haemoglobin fraction", "frac_platelet": "platelet (PPBP+PF4) fraction"},
         False)]:
    fig, axes = plt.subplots(1, len(metrics_umap), figsize=(6 * len(metrics_umap), 5), squeeze=False)
    for ax, (c, t) in zip(axes[0], metrics_umap.items()):
        v = cells[c].to_numpy(dtype=float)
        umap_feature(ax, umap, np.log10(v) if c in ("n_umi", "n_genes") else v, title=t, size=0.3, robust=robust,
                     cbar_label=t)
        ax.title.set_fontstyle("normal")
    scale = ("1st to 99th percentile of all cells" if robust
             else "0 to the 99th percentile of cells with any UMI of the genes")
    fig.suptitle(f"Author UMAP coloured by QC metric; colour scale per panel: {scale}", x=0.01, ha="left")
    fig.tight_layout()
    written += save(fig, out / "figures" / name)

# %% Per-sample distributions
fig = sample_panels_vertical([
    dict(kind="violin", values=cells["n_umi"], sample=cells["sample_id"], xlabel="nUMI per cell", log=True),
    dict(kind="violin", values=cells["n_genes"], sample=cells["sample_id"], xlabel="nGenes per cell", log=True),
    dict(kind="violin", values=cells["frac_malat1"], sample=cells["sample_id"],
         xlabel="MALAT1 fraction\n(of the cell's UMIs)"),
    dict(kind="bar", values=sm["frac_cells_mad_flag"] * 100, xlabel="MAD-flagged cells: nUMI, nGenes\nor MALAT1 (% of sample's cells)"),
], order, col_resp, title="Cell quality by sample (ordered by response, then irAE; names coloured by response; "
                          "black tick = median)")
written += save(fig, out / "figures" / "per_sample_quality")
fig = sample_panels_vertical([
    dict(kind="bar", values=sm["frac_cells_hb_high"] * 100,
         xlabel="haemoglobin-high cells\n(% of all the sample's cells)"),
    dict(kind="bar", values=sm["frac_cells_hb_high_non_rbc"] * 100,
         xlabel="haemoglobin-high cells\n(% of the sample's non-RBC cells)"),
    dict(kind="bar", values=sm["frac_cells_platelet_high"] * 100,
         xlabel="platelet-high cells\n(% of all the sample's cells)"),
], order, col_resp, title=f"Cells above the haemoglobin (> {q['hb_high_frac']}) and platelet "
                          f"(> {q['platelet_high_frac']}) cut-offs, fraction of the cell's UMIs")
written += save(fig, out / "figures" / "per_sample_hb_platelet_high")
for c, lab in [("frac_hb", "haemoglobin fraction"), ("frac_platelet", "platelet fraction"),
               ("frac_malat1", "MALAT1 fraction")]:
    pos = cells[cells[c] > 0]
    fig = per_sample_boxes(pos[c], pos["sample_id"], order, col_resp, ylabel=lab, log=c != "frac_malat1",
                           title=f"{lab} among cells with any UMI of it, by sample")
    written += save(fig, out / "figures" / f"per_sample_{c}_positive")

# %% Per sample x major cell type: median heatmaps and lineage boxes
for c, lab, fmt in [("n_umi", "median nUMI", "{:.0f}"), ("n_genes", "median nGenes", "{:.0f}"),
                    ("frac_malat1", "median MALAT1 fraction", "{:.3f}")]:
    w = med.pivot(index="sample_id", columns="celltype_high", values=c).reindex(order)
    n = med.pivot(index="sample_id", columns="celltype_high", values="n_cells").reindex(order)
    keep = n.max().sort_values(ascending=False).index[n.max().sort_values(ascending=False) >= q["heatmap_min_cells"]]
    fig = value_heatmap(w[keep], title=f"{lab} per sample x Immune_All_High label (grey: < {q['heatmap_min_cells']} cells)",
                        cbar_label=lab, mask=n[keep].isna() | (n[keep] < q["heatmap_min_cells"]),
                        row_colours=col_resp, fmt=fmt)
    written += save(fig, out / "figures" / f"heatmap_sample_x_celltype_{c}")
for c, lab in [("n_umi", "nUMI"), ("n_genes", "nGenes")]:
    panels = []
    for ct in q["lineages_violin"]:
        sub = cells[cells["celltype_high"] == ct]
        panels.append(dict(kind="violin", values=sub[c], sample=sub["sample_id"], xlabel=f"{lab}, {ct}", log=True))
    fig = sample_panels_vertical(panels, order, col_resp,
                                 title=f"{lab} per cell within the major cell types (Immune_All_High), by sample")
    written += save(fig, out / "figures" / f"lineage_violins_{c}")

# %% MALAT1 within Immune_All_Low T-cell subsets, by response (is the T-cell difference a subset-composition effect?)
t_cells = cells[cells["celltype_high"] == "T cells"]
gt = t_cells.groupby(["celltype_low", "sample_id"])["frac_malat1"]
tm = gt.median().where(gt.size() >= q["malat1_subset_min_cells"]).unstack("celltype_low")
tm = tm.loc[:, tm.notna().sum() >= q["malat1_subset_min_samples"]].reindex(order)
resp_s = pat["response"].reindex(tm.index)
rows = []
for sub_ in tm.columns:
    v = tm[sub_].dropna()
    grp = [v[resp_s.loc[v.index] == r].to_numpy() for r in resp if (resp_s.loc[v.index] == r).sum() > 1]
    p = kruskal(*grp).pvalue if len(grp) >= 2 and v.nunique() > 1 else np.nan   # as in 08: untestable -> NaN
    rows.append({"t_subset": sub_, "n_samples": len(v), "kruskal_p_response": p,
                 **{f"median_{r}": v[resp_s.loc[v.index] == r].median() for r in resp}})
tsub = pd.DataFrame(rows).sort_values("kruskal_p_response")
tsub.round(4).to_csv(out / "malat1_t_subsets.tsv", sep="\t", index=False)
written.append(str(out / "malat1_t_subsets.tsv"))
log.info("MALAT1 in T-cell subsets by response:\n%s", tsub.round(4).to_string())
fig = strips_by_group(tm[list(tsub["t_subset"])], pat["response"], resp, cfg["colours"]["response"],
                      title=f"Median MALAT1 fraction per sample within Immune_All_Low T-cell subsets, by response "
                            f"(samples with >= {q['malat1_subset_min_cells']} cells of the subset; one point = one patient)")
written += save(fig, out / "figures" / "malat1_t_subsets_by_response")

# %% Contamination-specific hexbins (pooled cells)
cp10k = lambda col: cells[col] / cells["n_umi"] * 1e4
non_rbc = cells["lineage"] != "RBC"
mono = cells["lineage"] == "monocyte"
ppbp, pf4 = np.log1p(cp10k("counts_PPBP")), np.log1p(cp10k("counts_PF4"))
itga = np.log1p(cp10k(f"counts_{q['platelet_check_gene']}"))
plat = cells["lineage"] == "platelet"
groups = [("platelet droplets (label Megakaryocytes/platelets)", plat), ("monocytes", mono),
          ("all other cells", ~plat & ~mono)]
panels = [dict(x=ppbp[m], y=pf4[m], title=f"PPBP vs PF4: {t}", xlabel="log1p PPBP (CP10k)",
               ylabel="log1p PF4 (CP10k)") for t, m in groups]
panels += [dict(x=ppbp[m], y=itga[m], title=f"PPBP vs {q['platelet_check_gene']}: {t}", xlabel="log1p PPBP (CP10k)",
                ylabel=f"log1p {q['platelet_check_gene']} (CP10k)") for t, m in groups]
written += save(hexbin_panels(panels), out / "figures" / "hexbin_platelet")
rbc = cells["lineage"] == "RBC"
panels = [dict(x=cells.loc[m, "n_umi"], y=cells.loc[m, "frac_hb"], xlog=True, title=f"haemoglobin fraction vs nUMI, {t}",
               xlabel="nUMI", ylabel="haemoglobin fraction (of the cell's UMIs)")
          for t, m in [("erythroid cells (own lineage)", rbc), ("non-RBC cells", non_rbc)]]
written += save(hexbin_panels(panels, ncols=2), out / "figures" / "hexbin_haemoglobin")
written += save(hexbin_panels([dict(x=cells["n_genes"], y=cells["frac_malat1"], xlog=True,
                                    title="MALAT1 fraction vs nGenes, all cells", xlabel="nGenes",
                                    ylabel="MALAT1 fraction (of the cell's UMIs)")], ncols=1),
                out / "figures" / "hexbin_malat1")
pl = cells.assign(ppbp=np.log1p(cp10k("counts_PPBP")) > 0, pf4=np.log1p(cp10k("counts_PF4")) > 0)
plt_by_type = pl.groupby("celltype_high").agg(n_cells=("ppbp", "size"), frac_ppbp_pos=("ppbp", "mean"),
                                              frac_pf4_pos=("pf4", "mean"),
                                              frac_both_pos=("platelet_high", "mean"))
plt_by_type.sort_values("n_cells", ascending=False).to_csv(out / "platelet_signal_by_celltype.tsv", sep="\t")
written.append(str(out / "platelet_signal_by_celltype.tsv"))

write_session_info(out.parent, "01_cell_qc.py", inputs={str(f): md5sum(f) for f in src.values()}, outputs=written)
log.info("wrote %d files", len(written))
