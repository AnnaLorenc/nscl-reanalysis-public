# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.3.4 Batch (patient) effects
# No batch variable exists, so "batch" = sample. Outcome
# is constant within a patient: separation by sample cannot be called technical or biological from these data.
# - Within each major cell type (unintegrated and paper-like PCA), on a subsample: LISI by sample (effective number
#   of samples among a cell's neighbours, median over cells; scib-metrics) at two neighbourhood sizes (perplexity),
#   and batch silhouette (1 = samples fully mixed). Reference for each = the same metric with sample_id shuffled
#   within the cell type (perfect mixing for these sample sizes); `mixing_vs_reference` = (LISI - 1) / (reference - 1).
#   The scaled iLISI ((LISI - 1) / (33 - 1)) is kept for comparison with the first pass.
# - Variance of each unintegrated PC explained by sample, response, irAE and sex (R² = between-group / total SS);
#   table only (the figure was dropped from the report, 2026-11-17).
# - Pseudobulk PCA per patient x major cell type: R² of PC1-5 for response, irAE, sex, cells and median nUMI.
# Inputs: `data/interim/03_embeddings.h5ad`, `data/interim/03_cell_qc.parquet`, `ingested.h5ad` (counts).
# Outputs in `results/03_qc_batch/embedding/`: batch_metrics.tsv, pc_variance_explained.tsv,
# pseudobulk_pca_variance.tsv, pseudobulk_pca_scores.tsv, figures (incl. pseudobulk_pca.{png,pdf}).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scib_metrics
from scib_metrics.nearest_neighbors import NeighborsResults, pynndescent

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import save
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
seed = cfg["seed"]
set_seed(seed)
log = get_logger("05_batch_effects")
bc = cfg["batch"]
out = path(cfg["outputs"]["results_03"]) / "embedding"
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {"embeddings": path(cfg["outputs"]["interim_03_embeddings"]),
       "cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]), "ingested": path(cfg["inputs"]["ingested"])}
written = []
e = read_h5ad(src["embeddings"])
obs = e.obs
rng = np.random.default_rng(seed)


def r2_by_group(x: np.ndarray, groups: pd.Series) -> np.ndarray:
    """Per column of x: share of the variance between group means (one-way ANOVA R²)."""
    g = pd.Series(np.asarray(groups)).astype(str)
    total = ((x - x.mean(0)) ** 2).sum(0)
    means = pd.DataFrame(x).groupby(g.to_numpy()).transform("mean").to_numpy()
    return ((means - x.mean(0)) ** 2).sum(0) / total


# %% LISI and batch silhouette by sample within major cell types, each with a shuffled-label reference
rows = []
perps = bc["lisi_perplexities"]
for rep in ["X_pca_unint", "X_pca_harmony_paper"]:
    for ct in bc["metric_celltypes"]:
        idx = np.where(obs["celltype_high"].to_numpy() == ct)[0]
        if len(idx) > bc["metric_max_cells_per_type"]:
            idx = np.sort(rng.choice(idx, bc["metric_max_cells_per_type"], replace=False))
        x = np.asarray(e.obsm[rep][idx], dtype=np.float32)
        lab = obs["sample_id"].to_numpy()[idx]
        shuf = rng.permutation(lab)
        nn = pynndescent(x, n_neighbors=3 * max(perps), random_state=seed)
        base = {"embedding": rep, "celltype": ct, "n_cells": len(idx), "n_samples": len(set(lab))}
        for p in perps:
            nn_p = NeighborsResults(indices=nn.indices[:, :3 * p], distances=nn.distances[:, :3 * p])
            lisi = float(scib_metrics.ilisi_knn(nn_p, lab, perplexity=p, scale=False))
            ref = float(scib_metrics.ilisi_knn(nn_p, shuf, perplexity=p, scale=False))
            rows += [{**base, "metric": f"lisi_p{p}", "value": lisi},
                     {**base, "metric": f"lisi_p{p}_reference", "value": ref},
                     {**base, "metric": f"mixing_vs_reference_p{p}", "value": (lisi - 1) / (ref - 1)},
                     {**base, "metric": f"ilisi_scaled_p{p}", "value": (lisi - 1) / (len(set(lab)) - 1)}]
            log.info("%s %s perplexity %d: LISI %.2f, reference %.2f", rep, ct, p, lisi, ref)
        zeros = np.zeros(len(idx), dtype=int)
        rows += [{**base, "metric": "batch_silhouette", "value": float(scib_metrics.silhouette_batch(x, zeros, lab))},
                 {**base, "metric": "batch_silhouette_reference",
                  "value": float(scib_metrics.silhouette_batch(x, zeros, shuf))}]

# %% Variance of each unintegrated PC explained by sample / response / irAE / sex
x = np.asarray(e.obsm["X_pca_unint"][:, :bc["n_pcs_r2"]])
pcv = pd.DataFrame({v: r2_by_group(x, obs[v]) for v in ["sample_id", "response", "irae_cat", "sex"]},
                   index=pd.Index(range(1, x.shape[1] + 1), name="PC"))
pcv["pc_variance"] = x.var(0) / x.var(0).sum()
pcv.round(4).to_csv(out / "pc_variance_explained.tsv", sep="\t")
written.append(str(out / "pc_variance_explained.tsv"))
for v in ["sample_id", "response", "irae_cat", "sex"]:
    rows.append({"embedding": "X_pca_unint", "celltype": "all", "n_cells": len(obs),
                 "metric": f"r2_{v}_weighted_over_pcs", "value": float((pcv[v] * pcv["pc_variance"]).sum())})
bm = pd.DataFrame(rows)
bm.round(4).to_csv(out / "batch_metrics.tsv", sep="\t", index=False)
written.append(str(out / "batch_metrics.tsv"))

# figure: one panel per metric, cell types on x, one line per arm, shuffled reference dashed (grey)
arms = {"X_pca_unint": ("unintegrated", "#4C72B0"), "X_pca_harmony_paper": ("Harmony (paper-like)", "#DD8452")}
cts = bc["metric_celltypes"]
mets = [(f"lisi_p{p}", f"LISI, perplexity {p}\n(effective number of samples)") for p in perps]
mets.append(("batch_silhouette", "batch silhouette\n(1 = samples fully mixed)"))
fig, axes = plt.subplots(1, len(mets), figsize=(4.2 * len(mets), 3.4))
for ax, (m, lab_) in zip(axes, mets):
    for rep, (name, col) in arms.items():
        v = bm[(bm["embedding"] == rep) & (bm["metric"] == m)].set_index("celltype")["value"].reindex(cts)
        r = bm[(bm["embedding"] == rep) & (bm["metric"] == f"{m}_reference")].set_index("celltype")["value"].reindex(cts)
        ax.plot(range(len(cts)), v.to_numpy(), "o-", c=col, label=name)
        ax.plot(range(len(cts)), r.to_numpy(), "x--", c=col, alpha=0.5, lw=0.8, label=f"{name}, shuffled reference")
    ax.set_xticks(range(len(cts)), cts, rotation=30, fontsize=7)
    ax.set_ylabel(lab_, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
fig.suptitle("Sample mixing within major cell types; reference = sample labels shuffled within the cell type "
             "(perfect mixing for these sample sizes)", fontsize=8, x=0.01, ha="left")
fig.tight_layout()
written += save(fig, out / "figures" / "sample_mixing")

# %% Pseudobulk PCA per patient x major cell type
del e
ing = read_h5ad(src["ingested"])
cells = pd.read_parquet(src["cell_qc"], columns=["sample_id", "celltype_high", "n_umi"])
if not (ing.obs_names == cells.index).all():
    raise ValueError("cell order differs between ingested.h5ad and 03_cell_qc.parquet")
pat = obs.groupby("sample_id", observed=True)[["response", "irae_cat", "sex"]].first()
pb_rows, score_rows, pc_var = [], [], {}
for ct in bc["metric_celltypes"]:
    sel = cells["celltype_high"].to_numpy() == ct
    smp = cells["sample_id"].to_numpy()[sel]
    n = pd.Series(smp).value_counts()
    keep = n.index[n >= bc["pseudobulk_min_cells"]]
    codes = pd.Categorical(smp, categories=keep).codes
    m = codes >= 0
    ind = sp.csr_matrix((np.ones(m.sum()), (codes[m], np.arange(m.sum()))), shape=(len(keep), m.sum()))
    counts = ing.X[sel][m]
    pb = np.asarray((ind @ counts).todense(), dtype=float)
    cpm = np.log1p(pb / pb.sum(1, keepdims=True) * 1e6)
    top = np.argsort(cpm.var(0))[::-1][:2000]
    y = cpm[:, top] - cpm[:, top].mean(0)
    u, s, _ = np.linalg.svd(y, full_matrices=False)
    k = min(bc["pseudobulk_n_pcs"], len(keep) - 1)
    scores = u[:, :k] * s[:k]
    meta = pat.reindex(keep)
    pc_var[ct] = s ** 2 / (s ** 2).sum()
    sc = pd.DataFrame(scores[:, :3], columns=[f"PC{j + 1}" for j in range(min(3, k))], index=keep)
    sc.insert(0, "celltype", ct)
    sc["n_cells"] = n.reindex(keep).to_numpy()
    score_rows.append(sc.join(meta))
    med_umi = cells[sel].groupby("sample_id")["n_umi"].median().reindex(keep)
    for j in range(k):
        r = {"celltype": ct, "n_patients": len(keep), "PC": j + 1, "pc_variance": float(s[j] ** 2 / (s ** 2).sum())}
        for v in ["response", "irae_cat", "sex"]:
            r[f"r2_{v}"] = float(r2_by_group(scores[:, [j]], meta[v])[0])
        for v, val in [("n_cells", n.reindex(keep).to_numpy()), ("median_n_umi", med_umi.to_numpy())]:
            r[f"r2_{v}"] = float(np.corrcoef(scores[:, j], val)[0, 1] ** 2)
        pb_rows.append(r)
pbv = pd.DataFrame(pb_rows)
pbv.round(4).to_csv(out / "pseudobulk_pca_variance.tsv", sep="\t", index=False)
written.append(str(out / "pseudobulk_pca_variance.tsv"))
sc_all = pd.concat(score_rows).rename_axis("sample_id")
sc_all.round(4).to_csv(out / "pseudobulk_pca_scores.tsv", sep="\t")
written.append(str(out / "pseudobulk_pca_scores.tsv"))

# %% Pseudobulk PCA figure: PC1 vs PC2 per major cell type, one row per variable (one point = one patient)
vars_ = ["response", "irae_cat", "sex"]
cts = list(bc["metric_celltypes"])
fig, axes = plt.subplots(len(vars_), len(cts), figsize=(3 * len(cts), 2.8 * len(vars_)), squeeze=False)
for i, v in enumerate(vars_):
    levels = sorted(sc_all[v].dropna().astype(str).unique())
    colour = {l: plt.cm.tab10(j) for j, l in enumerate(levels)}
    for j, ct in enumerate(cts):
        ax = axes[i, j]
        d = sc_all[sc_all["celltype"] == ct]
        for l in levels:
            dl = d[d[v].astype(str) == l]
            ax.scatter(dl["PC1"], dl["PC2"], s=22, color=colour[l], label=l, linewidths=0)
        ax.set_xlabel(f"PC1 ({pc_var[ct][0]:.0%})", fontsize=7), ax.set_ylabel(f"PC2 ({pc_var[ct][1]:.0%})", fontsize=7)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.set_title(f"{ct} (n = {len(d)})", fontsize=8)
        if j == 0:
            ax.legend(title=v, frameon=False, fontsize=6, title_fontsize=7, loc="best")
fig.suptitle("Pseudobulk PCA (top 2,000 variable genes, log CPM) per major cell type; one point = one patient",
             fontsize=9, x=0.01, ha="left")
fig.tight_layout()
written += save(fig, out / "figures" / "pseudobulk_pca")
log.info("pseudobulk PC1-3, R²:\n%s", pbv[pbv["PC"] <= 3].round(2).to_string())

write_session_info(out.parent, "05_batch_effects.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=written)
