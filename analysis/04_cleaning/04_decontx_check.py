# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 04.4 DecontX before / after: ambient-RNA and multiplet readings
# Ambient RNA; decisions D-022, D-025 (outcome: DecontX not
# used). Result: detection-based readings barely change on corrected counts, because DecontX scales counts down but
# almost never to zero; a count-based version was proposed and not run (D-025).
# The 03 lineage-marker readings (03 §3.2), computed on the raw counts (before) and on the DecontX-corrected counts
# (after), with the **same 03 thresholds** (`results/03_qc_batch/lineage_markers/thresholds.tsv`):
# - score = mean log1p(CP10k) of a lineage's markers; each cell normalised by its own total (raw, or corrected);
# - *ambient reading*: marker lineage detected (score > 0) but not positive, in cells of another lineage;
# - *multiplet reading*: candidate multiplet = positive for two unrelated lineages.
# All 222,144 cells (DecontX ran on all cells); own-lineage markers never count.
# These readings use the genes that define DecontX's source profiles, so they fall almost by construction. Two
# checks that do not use the 03 markers (config `clean.decontx_check`):
# - held-out source genes (RBC: ALAS2, HBD, HBM, SLC4A1, CA1; monocyte: FCN1, VCAN, CST3): % of cells of other
#   lineages in which the set is detected (any UMI), before and after: should fall if DecontX removes the source
#   cells' RNA in general, not just our markers;
# - preservation: own-lineage markers (e.g. CD3D/CD3E in T cells) and housekeeping genes (ACTB, B2M): % of their
#   counts kept by DecontX per lineage: should stay close to 100 % (large losses = over-correction).
# Outputs in `results/04_cleaning/decontx/`: ambient_before_after_by_sample.tsv (% of the sample's cells),
# ambient_before_after_by_lineage.tsv (% of the cells of each own lineage), held_out_by_lineage.tsv,
# preservation_by_lineage.tsv, contamination_by_sample.tsv, figures/ambient_before_after (one point per sample).

# %%
import gzip

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from nsclc_pbmc import qc
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import save
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("04_decontx_check")
c, lc = cfg["clean"], cfg["lineage"]
chk = c["decontx_check"]
out = path(c["results"]) / "decontx"
(out / "figures").mkdir(parents=True, exist_ok=True)
d_in, d_out = path(c["decontx_dir"]) / "in", path(c["decontx_dir"]) / "out"
src = {"ingested": path(cfg["inputs"]["ingested"]), "cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]),
       "thresholds": path(cfg["outputs"]["results_03"]) / "lineage_markers" / "thresholds.tsv",
       "patients": path(cfg["outputs"]["patients"]), "decontx_samples": d_out / "samples.tsv"}
written = []

def read_gz(f, dtype):
    """One vector of the gzip-compressed binary files written by 03_decontx.R."""
    with gzip.open(f, "rb") as fh:
        return np.frombuffer(fh.read(), dtype=dtype)


# %% Raw marker counts (as in 03) and DecontX-corrected marker counts and totals, per cell
cells = pd.read_parquet(src["cell_qc"])
markers = sorted({g for gs in cfg["lineage_markers"].values() for g in gs})
extra = {g for v in chk["held_out"].values() for g in v["genes"]} | {g for gs in chk["own_markers"].values()
                                                                     for g in gs} | set(chk["housekeeping"])
overlap = sorted(extra & {g for v in chk["held_out"].values() for g in v["genes"]} & set(markers))
if overlap:
    raise ValueError(f"held-out genes are also 03 lineage markers: {overlap}")
genes = sorted(set(markers) | extra)
ing = read_h5ad(src["ingested"])
if not (ing.obs_names == cells.index).all():
    raise ValueError("cell order differs between ingested.h5ad and 03_cell_qc.parquet")
raw = sp.csr_matrix(ing[:, genes].X, dtype=np.float32)
gidx = pd.Index(ing.var_names).get_indexer(genes)
n_genes = ing.n_vars
del ing

samples = pd.read_csv(d_in / "samples.tsv", sep="\t")
parts, tot, cont = [], [], []
for s in samples["sample_id"]:
    o = d_out / s
    ids = pd.read_csv(d_in / s / "cells.tsv", sep="\t")["cell"]
    m = sp.csr_matrix((read_gz(o / "data.bin.gz", "<f4"), read_gz(o / "indices.bin.gz", "<i4"),
                       read_gz(o / "indptr.bin.gz", "<i4")), shape=(len(ids), n_genes))
    parts.append(pd.DataFrame(m[:, gidx].toarray(), index=ids, columns=genes))
    tot.append(pd.Series(np.asarray(m.sum(axis=1)).ravel(), index=ids))
    cont.append(pd.read_csv(o / "contamination.tsv", sep="\t", index_col=0)["contamination"])
corr = pd.concat(parts).loc[cells.index]
corr_tot = pd.concat(tot).loc[cells.index]
contamination = pd.concat(cont).loc[cells.index]


def scores_of(gene_counts, totals, sets):
    m = sp.csr_matrix(sp.diags(1e4 / np.maximum(np.asarray(totals, dtype=float), 1)) @ sp.csr_matrix(gene_counts))
    m.data = np.log1p(m.data)
    s = qc.lineage_scores(m, genes, sets)
    s.index = cells.index
    return s


thr = pd.read_csv(src["thresholds"], sep="\t", index_col=0)
corr_m = corr[genes].to_numpy(np.float32)
sc_before = scores_of(raw, cells["n_umi"], cfg["lineage_markers"])
sc_after = scores_of(corr_m, corr_tot, cfg["lineage_markers"])
held = {k: v["genes"] for k, v in chk["held_out"].items()}
ho_before, ho_after = scores_of(raw, cells["n_umi"], held), scores_of(corr_m, corr_tot, held)

# %% Per cell: ambient reading (any other lineage detected but not positive) and multiplet reading
own = cells["lineage"].astype(str)


def readings(scores):
    det = scores.gt(thr.loc[scores.columns, "detected"], axis=1)
    pos = scores.ge(thr.loc[scores.columns, "positive"], axis=1)
    other = pd.DataFrame({lin: own != lin for lin in scores.columns}, index=scores.index)
    d_only = det & ~pos & other
    r = d_only.add_prefix("ambient_")
    r["ambient_any"] = d_only.any(axis=1)
    r["multiplet"] = qc.marker_conflicts(scores, thr, lc["related_pairs"])["marker_conflict"]
    return r


before, after = readings(sc_before), readings(sc_after)
cols = ["ambient_any", "ambient_RBC", "ambient_monocyte", "ambient_T", "ambient_B", "multiplet"]
key = cells["sample_id"].astype(str)
pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
by_s = pd.concat({"before": 100 * before[cols].groupby(key).mean(), "after": 100 * after[cols].groupby(key).mean()},
                 axis=1)
by_s.columns = [f"pct_{m}_{w}" for w, m in by_s.columns]
by_s = by_s[[f"pct_{m}_{w}" for m in cols for w in ("before", "after")]]
by_s.insert(0, "n_cells", key.value_counts().loc[by_s.index])
by_s.insert(1, "response", pat.loc[by_s.index, "response"])
by_s["median_contamination"] = contamination.groupby(key).median().loc[by_s.index]
by_s["n_cells_ambient_any_before"] = before["ambient_any"].groupby(key).sum()
by_s["n_cells_ambient_any_after"] = after["ambient_any"].groupby(key).sum()
by_s.loc["all"] = [len(cells), "", *[100 * (before if w == "before" else after)[m].mean() for m in cols
                                      for w in ("before", "after")], contamination.median(),
                   before["ambient_any"].sum(), after["ambient_any"].sum()]
by_l = []
for lin in sc_before.columns:
    sel = own != lin
    for o_lin, g in cells[sel].groupby(own[sel]):
        by_l.append({"own_lineage": o_lin, "marker_lineage": lin, "n_cells": len(g),
                     "pct_detected_only_before": 100 * before.loc[g.index, f"ambient_{lin}"].mean(),
                     "pct_detected_only_after": 100 * after.loc[g.index, f"ambient_{lin}"].mean()})
pd.DataFrame(by_l).round(3).to_csv(out / "ambient_before_after_by_lineage.tsv", sep="\t", index=False)
# held-out source genes: % of eligible cells (not the source lineages) with the set detected
own_s = own.to_numpy()
ho_rows = []
for k, v in chk["held_out"].items():
    elig = ~np.isin(own_s, v["exclude_own"])
    for o_lin in sorted(set(own_s[elig])):
        sel = own_s == o_lin
        ho_rows.append({"held_out_set": k, "genes": ",".join(v["genes"]), "own_lineage": o_lin, "n_cells": int(sel.sum()),
                        "pct_detected_before": 100 * (ho_before.loc[sel, k] > 0).mean(),
                        "pct_detected_after": 100 * (ho_after.loc[sel, k] > 0).mean()})
    by_s[f"pct_heldout_{k}_before"] = 100 * (ho_before[k] > 0)[elig].groupby(key[elig]).mean()
    by_s[f"pct_heldout_{k}_after"] = 100 * (ho_after[k] > 0)[elig].groupby(key[elig]).mean()
    by_s.loc["all", [f"pct_heldout_{k}_before", f"pct_heldout_{k}_after"]] = [
        100 * (ho_before[k] > 0)[elig].mean(), 100 * (ho_after[k] > 0)[elig].mean()]
ho = pd.DataFrame(ho_rows)
ho.round(3).to_csv(out / "held_out_by_lineage.tsv", sep="\t", index=False)
by_s.round(3).to_csv(out / "ambient_before_after_by_sample.tsv", sep="\t", index_label="sample_id")

# preservation: % of raw counts kept by DecontX, own-lineage markers and housekeeping genes, per lineage
raw_df = pd.DataFrame(raw.toarray(), index=cells.index, columns=genes)
pr_rows = []
for o_lin, gs in chk["own_markers"].items():
    sel = own_s == o_lin
    for kind, gl in (("own_markers", gs), ("housekeeping", chk["housekeeping"])):
        b, a_ = raw_df.loc[sel, gl].to_numpy().sum(), corr.loc[sel, gl].to_numpy().sum()
        pr_rows.append({"own_lineage": o_lin, "genes": ",".join(gl), "kind": kind, "n_cells": int(sel.sum()),
                        "counts_before": b, "counts_after": round(float(a_), 1), "pct_kept": 100 * a_ / b})
pr_rows.append({"own_lineage": "all", "genes": "all genes", "kind": "library size", "n_cells": len(cells),
                "counts_before": cells["n_umi"].sum(), "counts_after": round(float(corr_tot.sum()), 1),
                "pct_kept": 100 * corr_tot.sum() / cells["n_umi"].sum()})
pr = pd.DataFrame(pr_rows)
pr.round(3).to_csv(out / "preservation_by_lineage.tsv", sep="\t", index=False)
written += [str(out / "held_out_by_lineage.tsv"), str(out / "preservation_by_lineage.tsv")]

cb = contamination.groupby([key, cells["celltype_high"].astype(str)]).describe()[["count", "50%", "75%", "max"]]
cb.rename(columns={"50%": "median", "75%": "q75"}).round(4).to_csv(out / "contamination_by_sample.tsv", sep="\t")
written += [str(out / n) for n in ("ambient_before_after_by_sample.tsv", "ambient_before_after_by_lineage.tsv",
                                   "contamination_by_sample.tsv")]

# %% Figure: per sample, before vs after (one point per sample, coloured by response)
panels = [("ambient_any", "any other lineage detected, not positive"), ("ambient_RBC", "haemoglobin (RBC markers)"),
          ("ambient_monocyte", "monocyte markers"), ("multiplet", "candidate multiplets"),
          ("heldout_RBC", "held-out RBC genes, detected"), ("heldout_monocyte", "held-out monocyte genes, detected")]
s = by_s.drop(index="all")
fig, axes = plt.subplots(2, 3, figsize=(12, 8.4))
for ax, (m, title) in zip(axes.ravel(), panels):
    x, y = s[f"pct_{m}_before"], s[f"pct_{m}_after"]
    ax.scatter(x, y, c=s["response"].map(cfg["colours"]["response"]), s=22)
    lim = [0, max(x.max(), y.max()) * 1.05]
    ax.plot(lim, lim, ls="--", c="grey", lw=0.8)
    ax.set(xlim=lim, ylim=lim, title=title, xlabel="before DecontX (% of the sample's cells)",
           ylabel="after DecontX (% of the sample's cells)")
    for h in (x - y).nlargest(3).index:
        ax.annotate(h, (x[h], y[h]), fontsize=7)
fig.suptitle("Ambient and multiplet readings per sample, raw vs DecontX-corrected counts (same 03 thresholds)")
fig.tight_layout()
written += save(fig, out / "figures" / "ambient_before_after")

log.info("held-out genes:\n%s\npreservation:\n%s", ho.round(2).to_string(), pr.round(2).to_string())
log.info("cells with ambient signal (any other lineage detected, not positive): before %d, after %d; "
         "candidate multiplets: before %d, after %d; median contamination %.4f",
         before["ambient_any"].sum(), after["ambient_any"].sum(), before["multiplet"].sum(),
         after["multiplet"].sum(), contamination.median())
write_session_info(path(c["results"]), "04_decontx_check.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=written)
