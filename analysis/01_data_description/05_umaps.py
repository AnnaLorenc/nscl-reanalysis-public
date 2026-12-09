# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.5 UMAPs and the Suppl. Fig. 1 comparison
# All plots use the author UMAP (`obsm["X_umap"]`). Author cell-type labels are not available, so
# CellTypist `Immune_All_High` / `Immune_All_Low` stand in for them.
# Outputs in `results/01_data_description/figures/`: `umap_<variable>.{png,pdf}`,
# `bar_celltypist_high_per_patient`, and the composite `01_suppfig1_comparison` (+ `_markers`).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import (distinct_colours, save, umap_categorical, umap_feature,
                                 umap_highlight_grid)
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
seed = cfg["seed"]
set_seed(seed)
log = get_logger("05_umaps")
figdir = path(cfg["outputs"]["results_01"]) / "figures"
figdir.mkdir(parents=True, exist_ok=True)
src = path(cfg["inputs"]["annotated"])
a = read_h5ad(src)
o = a.obs
xy = a.obsm["X_umap"]
ps = cfg["umap"]["point_size"]
written: list[str] = []

response = o["SubType"].astype(str).map(cfg["vocab"]["response_from_subtype"])
irae = o["irAE"].astype(str).map(cfg["vocab"]["irae_from_data"])
col_resp = cfg["colours"]["response"]
col_irae = cfg["colours"]["irae"]
high = o[cfg["celltypist_cols"]["high"]].astype(str)
low = o[cfg["celltypist_cols"]["low"]].astype(str)
col_high = dict(zip(high.value_counts().index, distinct_colours(high.nunique())))
col_low = dict(zip(low.value_counts().index, distinct_colours(low.nunique())))

# Patients ordered by response group, then ID
pat_order = (pd.DataFrame({"s": o["sample_id"].astype(str), "r": response}).drop_duplicates()
               .assign(k=lambda d: d["r"].map({k: i for i, k in enumerate(["CR", "AR", "priR", "NE"])}))
               .sort_values(["k", "s"])["s"].tolist())
pat_resp = dict(zip(o["sample_id"].astype(str), response))


def single(labels, colours, name, title, figsize=(7, 5.5), **kw):
    fig, ax = plt.subplots(figsize=figsize)
    umap_categorical(ax, xy, labels, colours, title=title, size=ps, seed=seed, **kw)
    written.extend(save(fig, figdir / f"umap_{name}"))


# %% Single UMAPs (§1.5)
single(o["sample_id"].astype(str), dict(zip(pat_order, distinct_colours(len(pat_order)))), "patient",
       "Patient (33; colours not all distinguishable, see umap_patient_facets)", figsize=(9, 6),
       legend_cols=2, legend_fontsize=6)
single(response, col_resp, "response", "Response group (cells)")
single(irae, col_irae, "irae", "irAE group (cells; irAE column)")
single(high, col_high, "celltypist_high", "CellTypist Immune_All_High", figsize=(9, 6))
single(low, col_low, "celltypist_low", "CellTypist Immune_All_Low", figsize=(13, 7),
       legend_cols=3, legend_fontsize=5)

fig = umap_highlight_grid(xy, o["sample_id"], order=pat_order,
                          colours={p: col_resp[pat_resp[p]] for p in pat_order}, ncols=7, size=ps,
                          n_background=cfg["umap"]["background_cells"], seed=seed)
fig.suptitle("Cells of each patient (coloured by response group) on the author UMAP", y=1.01)
written.extend(save(fig, figdir / "umap_patient_facets"))

# %% Marker feature plots (Suppl. Fig. 1D genes)
genes = cfg["markers_suppfig1"]
expr = a[:, genes].X.toarray()   # log-normalised X
fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
for ax, g, v in zip(axes.ravel(), genes, expr.T):
    umap_feature(ax, xy, v, title=g, size=ps)
axes.ravel()[-1].set_visible(False)
fig.suptitle("Suppl. Fig. 1D marker genes (log-normalised X; colour scale to 99th percentile of expressing cells)")
fig.tight_layout()
written.extend(save(fig, figdir / "umap_markers"))

# %% Stacked bars: CellTypist Immune_All_High proportions per patient (stand-in for Suppl. Fig. 1A)
frac = pd.crosstab(o["sample_id"].astype(str), high, normalize="index").loc[pat_order]
keep = high.value_counts(normalize=True)
keep = keep[keep >= cfg["umap"]["min_frac_label"]].index.tolist()
frac = pd.concat([frac[keep], frac.drop(columns=keep).sum(axis=1).rename("other")], axis=1)
bar_cols = {**col_high, "other": "#BDBDBD"}


def bars(ax):
    bottom = np.zeros(len(frac))
    for c in frac.columns:
        ax.bar(range(len(frac)), frac[c], bottom=bottom, color=bar_cols[c], width=0.85, label=c)
        bottom += frac[c].to_numpy()
    ax.set_xticks(range(len(frac)))
    ax.set_xticklabels(frac.index, rotation=90, fontsize=6)
    for t, p in zip(ax.get_xticklabels(), frac.index):
        t.set_color(col_resp[pat_resp[p]])
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction of cells")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=7)


fig, ax = plt.subplots(figsize=(12, 4))
bars(ax)
ax.set_title("CellTypist Immune_All_High per patient (labels < 0.5% overall pooled as 'other'); "
             "tick colour = response group")
written.extend(save(fig, figdir / "bar_celltypist_high_per_patient"))

# %% Composite: our version of Suppl. Fig. 1 (A-D)
p = cfg["paper"]["suppfig1_cells"]
fig = plt.figure(figsize=(16, 14))
gs = GridSpec(3, 2, figure=fig, height_ratios=[0.8, 1, 1], hspace=0.35, wspace=0.45, top=0.95)
axA = fig.add_subplot(gs[0, :])
bars(axA)
axA.set_title("A  CellTypist Immune_All_High proportions per patient (paper: author types; patient order unknown)",
              loc="left")
axB = fig.add_subplot(gs[1, 0])
umap_categorical(axB, xy, response, col_resp, size=ps, seed=seed,
                 title=f"B  Response. Paper: CR {p['response']['CR']:,}, AR {p['response']['AR']:,}, "
                       f"priR {p['response']['priR']:,} (NE not shown)")
axC = fig.add_subplot(gs[1, 1])
umap_categorical(axC, xy, irae, col_irae, size=ps, seed=seed,
                 title=f"C  irAE. Paper: none {p['irae']['none']:,}, mild/mod {p['irae']['mild_mod']:,}, "
                       f"severe {p['irae']['severe']:,}\n(difference = DR_KYG, 6,885 cells: paper counts it as none)")
axD = fig.add_subplot(gs[2, 0])
umap_categorical(axD, xy, high, col_high, size=ps, seed=seed, legend_fontsize=6,
                 title="D  CellTypist Immune_All_High (paper: 11 author types)")
axD2 = fig.add_subplot(gs[2, 1])
umap_categorical(axD2, xy, low, col_low, size=ps, seed=seed, legend_counts=False, legend_cols=2,
                 legend_fontsize=4, title="D  CellTypist Immune_All_Low")
for t in (axB.title, axC.title, axD.title, axD2.title):
    t.set_fontsize(9), t.set_horizontalalignment("left"), t.set_position((0, 1.0))
fig.suptitle("Re-creation of paper Suppl. Fig. 1 from the deposited data (marker panels: "
             "01_suppfig1_comparison_markers)", y=0.995)
written.extend(save(fig, figdir / "01_suppfig1_comparison"))

# Marker panel for the comparison = umap_markers, saved under the comparison name as well
fig, axes = plt.subplots(3, 4, figsize=(13, 9.5))
for ax, g, v in zip(axes.ravel(), genes, expr.T):
    umap_feature(ax, xy, v, title=g, size=ps)
axes.ravel()[-1].set_visible(False)
fig.suptitle("Suppl. Fig. 1D marker genes on the author UMAP")
fig.tight_layout()
written.extend(save(fig, figdir / "01_suppfig1_comparison_markers"))

write_session_info(figdir.parent, "05_umaps.py", inputs={str(src): md5sum(src)}, outputs=written)
log.info("wrote %d files", len(written))
