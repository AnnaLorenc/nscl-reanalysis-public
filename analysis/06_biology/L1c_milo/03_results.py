# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L1c Milo, part 3: spatial FDR, annotation, summaries and figures
# D-048. Inputs: parts 1 (`01_nhoods.py`) and 2 (`02_edger.R`).
# - Spatial FDR: weighted Benjamini-Hochberg, weight = 1 / distance to the k-th neighbour of the index cell
#   (miloR / pertpy; `nsclc_pbmc.milo.spatial_fdr`), over the tested neighbourhoods of one model. Hit = spatial FDR
#   < `milo.alpha`. logFC > 0 = more cells in num (e.g. resp) than in den (priR).
# - Summary per majority CellTypist label (both levels): neighbourhoods, median logFC, hits up and down.
# - If part 2 ran with --n-perm: the same spatial FDR on every permutation's p-values; hits per permutation and the
#   share of permutations with at least as many hits as observed.
# Usage: `python 03_results.py [--contrast resp_vs_priR] [--models primary]` (models default: those with a
#   `milo_edger_<model>.tsv`).
# Outputs (`<results_dir>/<contrast>/L1c_milo/`): `milo_da_edger_<model>.tsv`, `milo_summary_by_label.tsv`,
#   `milo_permutation_<model>.tsv` (if permutations exist), `milo_hits_summary.tsv`, figures, session log.

# %%
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nsclc_pbmc import milo
from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import save
from nsclc_pbmc.utils import get_logger, load_config, path, write_session_info

cfg = load_config()
b = cfg["biology06"]
mc = b["milo"]
log = get_logger("06_L1c_results")
ap = argparse.ArgumentParser()
ap.add_argument("--contrast", default=b["contrasts_run"][0])
ap.add_argument("--models", nargs="+", default=None)
args, _ = ap.parse_known_args()
contrast = args.contrast
num, den = b["contrasts"][contrast]["num"], b["contrasts"][contrast]["den"]
alpha = mc["alpha"]
out = path(b["results_dir"]) / contrast / "L1c_milo"
models = args.models or sorted(f.stem.removeprefix("milo_edger_") for f in out.glob("milo_edger_*.tsv")
                               if not f.stem.startswith("milo_edger_perm_"))
if not models:
    raise FileNotFoundError(f"no milo_edger_<model>.tsv in {out}: run 02_edger.R first")
nh = pd.read_csv(out / "milo_nhoods.tsv", sep="\t", index_col="nhood")
levels = [c.removeprefix("label_") for c in nh.columns if c.startswith("label_") and not c.startswith("label_frac_")]
inputs = {str(out / "milo_nhoods.tsv"): md5sum(out / "milo_nhoods.tsv")}
written, label_rows, hit_rows = [], [], []

# %%
for model in models:
    f = out / f"milo_edger_{model}.tsv"
    inputs[str(f)] = md5sum(f)
    r = pd.read_csv(f, sep="\t", index_col="nhood")
    da = nh.join(r[["logFC", "logCPM", "F", "PValue", "design", "n_patients"]], how="left")
    da["SpatialFDR"] = milo.spatial_fdr(da["PValue"], da["kth_distance"])
    da["hit"] = da["SpatialFDR"] < alpha
    da.insert(0, "model", model)
    da.insert(0, "contrast", contrast)
    p = out / f"milo_da_edger_{model}.tsv"
    da.to_csv(p, sep="\t")
    written.append(str(p))
    tested = da["PValue"].notna()
    n_hit, n_up = int(da["hit"].sum()), int((da["hit"] & (da["logFC"] > 0)).sum())
    row = {"contrast": contrast, "model": model, "design": da["design"].dropna().iloc[0],
           "n_nhoods_tested": int(tested.sum()), "n_hits": n_hit, f"n_up_in_{num}": n_up,
           f"n_up_in_{den}": n_hit - n_up}
    for lev in levels:
        t = da[tested].assign(up=lambda d: d.hit & (d.logFC > 0), down=lambda d: d.hit & (d.logFC < 0))
        g = t.groupby(f"label_{lev}")
        s = pd.DataFrame({"n_nhoods": g.size(), "median_logFC": g["logFC"].median(),
                          "median_label_frac": g[f"label_frac_{lev}"].median(),
                          f"hits_up_in_{num}": g["up"].sum().astype(int),
                          f"hits_up_in_{den}": g["down"].sum().astype(int)})
        label_rows.append(s.reset_index(names="label").assign(contrast=contrast, model=model, level=lev))

    # figures: p-value histogram; logFC by label (beeswarm-like); index cells on the UMAP
    lev = levels[0]
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.hist(da.loc[tested, "PValue"], bins=40, color="0.4")
    ax.set(xlabel="p-value (edgeR QL F-test)", ylabel="neighbourhoods", title=f"{model}: {int(tested.sum())} tested")
    written += save(fig, out / "figures" / f"pvalues_{model}")
    plt.close(fig)
    d = da[tested]
    order = d.groupby(f"label_{lev}")["logFC"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(order) + 1.2))
    rng = np.random.default_rng(0)
    for i, lab in enumerate(order):
        s = d[d[f"label_{lev}"] == lab]
        y = i + rng.uniform(-0.3, 0.3, len(s))
        col = np.where(~s["hit"], "0.75", np.where(s["logFC"] > 0, "tab:red", "tab:blue"))
        ax.scatter(s["logFC"], y, c=col, s=6, linewidths=0, rasterized=True)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set(xlabel=f"log fold change, {num} vs {den} (> 0 = more cells in {num})",
           title=f"{contrast}, {model}: one point = one neighbourhood (majority {lev} label); "
                 f"coloured = spatial FDR < {alpha}")
    ax.title.set_fontsize(8)
    written += save(fig, out / "figures" / f"logfc_by_label_{model}")
    plt.close(fig)
    if {"umap1", "umap2"} <= set(da.columns):
        fig, ax = plt.subplots(figsize=(6, 5.5))
        ax.scatter(d["umap1"], d["umap2"], s=4, c="0.85", linewidths=0, rasterized=True)
        h = d[d["hit"]]
        m = max(1e-6, float(np.abs(h["logFC"]).max())) if len(h) else 1
        sc_ = ax.scatter(h["umap1"], h["umap2"], c=h["logFC"], cmap="RdBu_r", vmin=-m, vmax=m, s=10,
                         linewidths=0, rasterized=True)
        if len(h):
            fig.colorbar(sc_, ax=ax, label=f"logFC ({num} vs {den})")
        ax.set(xticks=[], yticks=[], xlabel="UMAP1", ylabel="UMAP2",
               title=f"{model}: index cells; coloured = hits ({len(h)} of {len(d)})")
        written += save(fig, out / "figures" / f"umap_hits_{model}")
        plt.close(fig)

    # permutations (second step), if part 2 wrote them
    fp = out / f"milo_edger_perm_{model}.tsv.gz"
    if fp.exists():
        inputs[str(fp)] = md5sum(fp)
        pv = pd.read_csv(fp, sep="\t", index_col="nhood")
        kth = nh.loc[pv.index, "kth_distance"].to_numpy()
        perm = pd.DataFrame({"perm": pv.columns,
                             "n_hits": [int((milo.spatial_fdr(pv[c].to_numpy(), kth) < alpha).sum()) for c in pv]})
        p = out / f"milo_permutation_{model}.tsv"
        perm.to_csv(p, sep="\t", index=False)
        written.append(str(p))
        row.update({"n_perm": len(perm), "perm_median_hits": float(perm["n_hits"].median()),
                    "perm_share_ge_observed": float((perm["n_hits"] >= n_hit).mean())})
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.hist(perm["n_hits"], bins=30, color="0.5")
        ax.axvline(n_hit, color="tab:red", label=f"observed {n_hit}")
        ax.set(xlabel=f"neighbourhoods at spatial FDR < {alpha}", ylabel="permutations",
               title=f"{model}: group labels permuted among patients")
        ax.legend(fontsize=8)
        written += save(fig, out / "figures" / f"permutation_hits_{model}")
        plt.close(fig)
    hit_rows.append(row)
    log.info("%s: %d hits of %d tested (%d up in %s)%s", model, n_hit, int(tested.sum()), n_up, num,
             f"; permutations: median {row['perm_median_hits']:.0f} hits, share >= observed "
             f"{row['perm_share_ge_observed']:.2f}" if "n_perm" in row else "")

# %%
for name, rows in (("milo_summary_by_label.tsv", label_rows), ("milo_hits_summary.tsv", hit_rows)):
    t = pd.concat(rows) if name == "milo_summary_by_label.tsv" else pd.DataFrame(rows)
    t.to_csv(out / name, sep="\t", index=False)
    written.append(str(out / name))
write_session_info(out, __file__, inputs, written)
log.info("wrote %d files", len(written))
