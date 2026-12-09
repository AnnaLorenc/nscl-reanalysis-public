# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.2 Lineage-marker table: ambient RNA (spill-over) and marker-based multiplets in one run
# Flag only, nothing removed.
# Per cell and lineage: score = mean log1p(CP10k) of the lineage's markers (`lineage_markers`, common.yaml).
# Own lineage from the Immune_All_High label (`lineage_of_celltype`). Thresholds per lineage from the score in its
# own cells (config `lineage`): *detected* = any UMI, *positive* = typical of the lineage's own cells. Ambient
# reading = detected but not positive; multiplet reading = positive for two unrelated lineages.
# Inputs: `ingested.h5ad` (raw counts), `data/interim/03_cell_qc.parquet` (labels, nUMI; from 01_cell_qc).
# Outputs in `results/03_qc_batch/lineage_markers/`: thresholds.tsv, off_lineage_summary.tsv (sample x cell type x
# marker lineage), marker_conflict_summary.tsv (sample x cell type x pair), marker_conflict_by_sample.tsv,
# inspect_labels.tsv, ambient_vs_source_by_sample.tsv, figures (incl. off-lineage signal against the sample's RBC /
# platelet share); per-cell flags added to `data/interim/03_lineage_flags.parquet`.
# Report wording (2026-11-17): a cell positive for two unrelated lineages is a *candidate multiplet* (column names
# keep `marker_conflict`).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from nsclc_pbmc import qc
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import GREY, distinct_colours, sample_panels_vertical, save, value_heatmap
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("02_lineage_markers")
lc = cfg["lineage"]
out = path(cfg["outputs"]["results_03"]) / "lineage_markers"
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {"ingested": path(cfg["inputs"]["ingested"]), "annotated": path(cfg["inputs"]["annotated"]),
       "cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]),
       "patients": path(cfg["outputs"]["patients"])}
p_flags = path(cfg["outputs"]["interim_03_cell_qc"]).with_name("03_lineage_flags.parquet")
written = []

# %% Load marker columns only, log-normalise as in annotated.h5ad X (log1p of CP10k; checked in 01 §1.1)
cells = pd.read_parquet(src["cell_qc"])
ing = read_h5ad(src["ingested"])
if not (ing.obs_names == cells.index).all():
    raise ValueError("cell order differs between ingested.h5ad and 03_cell_qc.parquet")
genes = sorted({g for gs in cfg["lineage_markers"].values() for g in gs})
sub = sp.csr_matrix(ing[:, genes].X, dtype=np.float32)
del ing
sub = sp.csr_matrix(sp.diags(1e4 / np.maximum(cells["n_umi"].to_numpy(), 1)) @ sub)
sub.data = np.log1p(sub.data)
pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
resp, irae = cfg["vocab"]["response_levels"], cfg["vocab"]["irae_levels"]
order = list(pat.assign(r=pd.Categorical(pat["response"], resp), i=pd.Categorical(pat["irae_cat"], irae))
             .sort_values(["r", "i"]).index)
col_resp = pat["response"].map(cfg["colours"]["response"])

# %% Scores, thresholds, conflicts
scores = qc.lineage_scores(sub, genes, cfg["lineage_markers"])
scores.index = cells.index
thr = qc.lineage_thresholds(scores, cells["lineage"], **{k: lc[k] for k in (
    "positive_quantile", "min_positive", "min_own_cells", "fallback_positive")})
thr.to_csv(out / "thresholds.tsv", sep="\t")
written.append(str(out / "thresholds.tsv"))
log.info("thresholds:\n%s", thr.round(3).to_string())
conf = qc.marker_conflicts(scores, thr, lc["related_pairs"])
flags = scores.add_prefix("score_").join(conf)
flags.to_parquet(p_flags)
written.append(str(p_flags))
log.info("cells with conflicting markers: %d (%.2f%% of all cells)", conf["marker_conflict"].sum(),
         100 * conf["marker_conflict"].mean())

# %% Ambient reading: off-lineage levels per sample x cell type x marker lineage
off = qc.off_lineage_summary(scores, thr, cells["lineage"], cells["sample_id"], cells["celltype_high"])
off.to_csv(out / "off_lineage_summary.tsv", sep="\t", index=False)
written.append(str(out / "off_lineage_summary.tsv"))
# heatmap per marker lineage: fraction of cells with it detected but not positive, per sample, in the main lineages' cells
main = ["T", "NK", "B", "monocyte"]
for lin in scores.columns:
    t = off[(off["marker_lineage"] == lin) & off["own_lineage"].isin(main)]
    w = t.groupby(["sample_id", "own_lineage"]).apply(
        lambda d: np.average(d["frac_detected_only"], weights=d["n_cells"]), include_groups=False).unstack()
    w = w.reindex(index=order, columns=[m for m in main if m in w.columns])
    fig = value_heatmap(w * 100, title=f"{lin} markers detected but not positive: "
                        "% of the sample's cells of each lineage", cbar_label="% of cells", row_colours=col_resp,
                        fmt="{:.1f}")
    written += save(fig, out / "figures" / f"ambient_{lin}_markers_detected")

# Between samples: does the off-lineage signal follow the sample's own RBC / platelet content?
# (ambient RNA from the sample's RBCs / platelets should rise with their share; a sample-level problem need not)
g = cells.groupby("sample_id")
hb_off = off[(off["marker_lineage"] == "RBC") & (off["own_lineage"] != "RBC")].groupby("sample_id").apply(
    lambda d: np.average(d["frac_detected_only"], weights=d["n_cells"]), include_groups=False)
src_tab = pd.DataFrame({
    "pct_erythroid": 100 * g["lineage"].apply(lambda s: (s == "RBC").mean()),
    "pct_non_rbc_hb_detected_only": 100 * hb_off,
    "pct_platelet": 100 * g["lineage"].apply(lambda s: (s == "platelet").mean()),
    "pct_non_platelet_platelet_high": 100 * cells[cells["lineage"] != "platelet"].groupby("sample_id")[
        "platelet_high"].mean(),
}).loc[order].join(pat[["response", "irae_cat"]])
src_tab.round(4).to_csv(out / "ambient_vs_source_by_sample.tsv", sep="\t")
written.append(str(out / "ambient_vs_source_by_sample.tsv"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, (x, y, xl, yl) in zip(axes, [
        ("pct_erythroid", "pct_non_rbc_hb_detected_only", "erythroid cells (% of the sample's cells)",
         "non-RBC cells with haemoglobin\ndetected but not positive (% of non-RBC cells)"),
        ("pct_platelet", "pct_non_platelet_platelet_high", "platelet cells (% of the sample's cells)",
         f"non-platelet cells with platelet fraction\n> {cfg['qc']['platelet_high_frac']} (% of non-platelet cells)")]):
    ax.scatter(src_tab[x], src_tab[y], c=[col_resp.get(s, GREY) for s in src_tab.index], s=28, edgecolors="k",
               linewidths=0.3)
    for s_, r in src_tab.iterrows():
        ax.annotate(s_, (r[x], r[y]), fontsize=5, xytext=(2, 2), textcoords="offset points")
    ax.set_xlabel(xl, fontsize=8), ax.set_ylabel(yl, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in cfg["colours"]["response"].items()]
axes[1].legend(handles=handles, title="response", fontsize=7, frameon=False, loc="upper right")
fig.suptitle("Off-lineage signal against the sample's own RBC / platelet share; one point = one sample", fontsize=9,
             x=0.01, ha="left")
fig.tight_layout()
written += save(fig, out / "figures" / "ambient_vs_source")

# %% Multiplet reading: conflicts per sample x cell type x pair, per sample, by outcome
d = cells[["sample_id", "celltype_high", "n_umi", "n_genes"]].join(conf)
pairs = (d[d["marker_conflict"]].assign(pair=d["marker_conflict_pair"].str.split(";")).explode("pair")
         .groupby(["sample_id", "celltype_high", "pair"]).size().rename("n_cells_flagged").reset_index())
pairs = pairs.merge(d.groupby(["sample_id", "celltype_high"]).size().rename("n_cells").reset_index())
pairs["frac_of_celltype"] = pairs["n_cells_flagged"] / pairs["n_cells"]
pairs.to_csv(out / "marker_conflict_summary.tsv", sep="\t", index=False)
bys = d.groupby("sample_id").agg(n_cells=("marker_conflict", "size"), frac_marker_conflict=("marker_conflict", "mean"))
bys = bys.loc[order].join(pat[["response", "irae_cat"]])
bys.to_csv(out / "marker_conflict_by_sample.tsv", sep="\t")
written += [str(out / "marker_conflict_summary.tsv"), str(out / "marker_conflict_by_sample.tsv")]
fig = sample_panels_vertical([dict(kind="bar", values=bys["frac_marker_conflict"] * 100,
                                   xlabel="candidate multiplets\n(% of the sample's cells)")], order, col_resp,
                             title="Candidate multiplets (positive for two unrelated lineages)")
written += save(fig, out / "figures" / "marker_conflict_by_sample")
top = pairs.groupby("pair")["n_cells_flagged"].sum().sort_values(ascending=False)
log.info("flagged cells per pair (all samples):\n%s", top.head(15).to_string())

# nUMI / nGenes of flagged vs other cells, per Immune_All_High label (multiplets tend to have more UMIs)
cmpq = d.groupby(["celltype_high", "marker_conflict"])[["n_umi", "n_genes"]].median().unstack()
cmpq.columns = [f"median_{a}_{'flagged' if b else 'not_flagged'}" for a, b in cmpq.columns]
cmpq = cmpq.join(d.groupby("celltype_high")["marker_conflict"].agg(n_cells="size", n_flagged="sum"))
cmpq.sort_values("n_cells", ascending=False).to_csv(out / "flagged_vs_other_library_size.tsv", sep="\t")
written.append(str(out / "flagged_vs_other_library_size.tsv"))

# small / unusual populations to inspect ("Macrophages", CD8_Pro, small clusters)
insp = d[d["celltype_high"].isin(lc["inspect_labels"])]
insp = insp.groupby("celltype_high").agg(n_cells=("marker_conflict", "size"), frac_flagged=("marker_conflict", "mean"),
                                        median_n_umi=("n_umi", "median"))
insp = insp.join(scores.groupby(cells["celltype_high"]).mean().add_prefix("mean_score_"), how="left")
insp.to_csv(out / "inspect_labels.tsv", sep="\t")
written.append(str(out / "inspect_labels.tsv"))

# flagged cells on the author UMAP: (left) nUMI, (right) the other lineage(s) they are positive for
um = read_h5ad(src["annotated"], backed=True).obsm["X_umap"][:]
f = conf["marker_conflict"].to_numpy()


def other_lineages(pair: str, own: str) -> str:
    """Lineages of the conflict pair(s) other than the cell's own lineage; the whole pair if neither is own."""
    lins = sorted({x for p in pair.split(";") for x in p.split("+")})
    rest = [x for x in lins if x != own]
    return "+".join(rest) if len(rest) < len(lins) else pair


contam = pd.Series([other_lineages(p, o) for p, o in zip(conf["marker_conflict_pair"][f], cells["lineage"][f])])
top_c = contam.value_counts().index[:9]
contam = contam.where(contam.isin(top_c), "other")
pal_c = dict(zip(top_c, distinct_colours(len(top_c)))) | {"other": "#555555"}
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax in axes:
    ax.scatter(um[:, 0], um[:, 1], c=GREY, s=0.2, linewidths=0, rasterized=True)
    ax.set_xticks([]), ax.set_yticks([])
sc_ = axes[0].scatter(um[f, 0], um[f, 1], c=np.log10(cells["n_umi"].to_numpy()[f]), s=1.5, cmap="magma_r",
                      linewidths=0, rasterized=True)
fig.colorbar(sc_, ax=axes[0], label="log10 nUMI of flagged cells")
axes[0].set_title(f"Candidate multiplets (n = {f.sum():,}): nUMI", fontsize=9, loc="left")
for k in [*top_c, "other"]:
    m_ = (contam == k).to_numpy()
    axes[1].scatter(um[f][m_, 0], um[f][m_, 1], c=pal_c[k], s=1.5, linewidths=0, rasterized=True,
                    label=f"{k} ({m_.sum():,})")
axes[1].legend(markerscale=6, fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1, 1),
               title="second lineage\n(other than own label)")
axes[1].set_title("Candidate multiplets: the other lineage they are positive for", fontsize=9, loc="left")
fig.suptitle("Candidate multiplets on the author UMAP", x=0.01, ha="left")
fig.tight_layout()
written += save(fig, out / "figures" / "umap_marker_conflict")

write_session_info(out.parent, "02_lineage_markers.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=written)
log.info("wrote %d files", len(written))
