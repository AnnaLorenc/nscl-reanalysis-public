# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L1c Milo, part 1: kNN graph, neighbourhoods and counts per patient
# Decisions: D-044, D-045, D-048.
# - Input: the 04 embedding (`milo.embedding`, md5 checked against `freeze_manifest`) and the obs of the frozen
#   object (md5 checked). The embedding holds only the cells kept for analysis (no `exclude_cell_flags` cell; checked).
# - Cells of the contrast's patients only (D-045; resp_vs_priR: CR + AR vs priR, 28 patients; NE never).
# - kNN graph on `milo.use_rep` (all stored PCs) with the repo's pynndescent wrapper; k = the smallest value of
#   `milo.k_grid` whose median neighbourhood size is >= `milo.size_factor` x number of patients (miloR vignette rule);
#   if no k up to the maximum meets it, the maximum, with a warning. `--k` fixes k (no grid).
# - Neighbourhoods by refined sampling (`milo.prop` of the cells as starting points), same algorithm as pertpy
#   1.0.3 / miloR (`nsclc_pbmc.milo`); cells counted per patient; majority CellTypist label per neighbourhood.
# - Writes the input of part 2 (edgeR, `02_edger.R`): patient x neighbourhood counts and the per-patient design table.
# Usage: `python 01_nhoods.py [--contrast resp_vs_priR] [--k 60]` (run from the repo root).
# Outputs: `<results_dir>/<contrast>/L1c_milo/`: `nhood_size_by_k.tsv`, `milo_counts.tsv`, `milo_design.tsv`,
#   `milo_nhoods.tsv` (one row per neighbourhood), `milo_nhoods.npz` + `milo_cells.txt` (cell x neighbourhood
#   membership, for L2c), `milo_settings.json`, figures, session log.

# %%
import argparse
import json
import time

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp

from nsclc_pbmc import milo
from nsclc_pbmc.embedding import neighbors
from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import save
from nsclc_pbmc.pseudobulk import add_irae_any, contrast_groups
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
b = cfg["biology06"]
mc = b["milo"]
seed = cfg["seed"]
set_seed(seed)
log = get_logger("06_L1c_nhoods")
ap = argparse.ArgumentParser()
ap.add_argument("--contrast", default=b["contrasts_run"][0])
ap.add_argument("--k", type=int, default=None, help="fixed k (no grid)")
args, _ = ap.parse_known_args()
contrast = args.contrast
spec_c = b["contrasts"][contrast]
out = path(b["results_dir"]) / contrast / "L1c_milo"
(out / "figures").mkdir(parents=True, exist_ok=True)
written = []

# %% Inputs, md5 checked against the manifest (as the pseudobulk builder)
manifest = pd.read_csv(path(b["freeze_manifest"]), sep="\t", index_col="file")
inputs = {}
for rel in (b["freeze_object"], mc["embedding"]):
    p = path(rel)
    if p.name not in manifest.index:
        raise ValueError(f"{p.name} has no row in {b['freeze_manifest']}")
    md5 = md5sum(p)
    if md5 != manifest.loc[p.name, "md5"]:
        raise ValueError(f"md5 of {p} ({md5}) differs from {b['freeze_manifest']}")
    inputs[str(p)] = md5
emb = ad.read_h5ad(path(mc["embedding"]))
obs = ad.read_h5ad(path(b["freeze_object"]), backed="r").obs
missing = emb.obs_names.difference(obs.index)
if len(missing):
    raise ValueError(f"{len(missing)} embedding cells are not in {b['freeze_object']}")
obs = obs.loc[emb.obs_names]
if not (obs["sample_id"].astype(str).to_numpy() == emb.obs["sample_id"].astype(str).to_numpy()).all():
    raise ValueError("sample_id differs between the embedding and the frozen object")
flagged = obs[cfg["exclude_cell_flags"]].astype(bool).any(axis=1)
if flagged.any():
    raise ValueError(f"{int(flagged.sum())} embedding cells carry an exclude_cell_flags flag")

# %% Cells of the contrast's patients (D-045)
group = contrast_groups(obs["response"], spec_c)
keep = group.notna().to_numpy()
x = np.asarray(emb.obsm[mc["use_rep"]])[keep]
cells = obs.index[keep]
sample = obs.loc[cells, "sample_id"].astype(str)
n_pat = sample.nunique()
target = mc["size_factor"] * n_pat
log.info("%s: %d of %d embedding cells, %d patients; %s, %d dims; size target %d", contrast, keep.sum(), emb.n_obs,
         n_pat, mc["use_rep"], x.shape[1], target)
a = ad.AnnData(obs=pd.DataFrame(index=cells))
a.obsm["X_rep"] = x

# %% k: smallest grid value meeting the size rule (or --k)
grid = [args.k] if args.k else milo.k_grid(mc["k_grid"]["start"], mc["k_grid"]["step"], mc["k_grid"]["max"])
rows = []
for k in grid:
    t0 = time.time()
    neighbors(a, n_neighbors=k, use_rep="X_rep", seed=seed)
    nh, idx, kth = milo.make_nhoods(a.obsp["connectivities"], a.obsp["distances"], x, mc["prop"], seed)
    size = milo.nhood_sizes(nh)
    rows.append({"k": k, "n_nhoods": len(idx), "median_size": float(np.median(size)),
                 "q10_size": float(np.quantile(size, 0.1)), "q90_size": float(np.quantile(size, 0.9)),
                 "median_cells_per_patient": float(np.median(size)) / n_pat, "seconds": round(time.time() - t0, 1)})
    log.info("k %d: %d neighbourhoods, median size %.0f (target %d), %.0f s", k, len(idx), np.median(size), target,
             rows[-1]["seconds"])
    if np.median(size) >= target:
        break
by_k = pd.DataFrame(rows)
by_k.to_csv(out / "nhood_size_by_k.tsv", sep="\t", index=False)
written.append(str(out / "nhood_size_by_k.tsv"))
k, met = (args.k, bool(rows[-1]["median_size"] >= target)) if args.k else \
    milo.choose_k(dict(zip(by_k["k"], by_k["median_size"])), n_pat, mc["size_factor"])
assert k == rows[-1]["k"]   # the last graph built is the chosen one
if not met:
    log.warning("size rule not met: k %d gives median size %.0f < %d", k, rows[-1]["median_size"], target)

# %% Counts, design, neighbourhood table
ids = [f"nh{i:05d}" for i in range(len(idx))]
counts = milo.count_nhoods(nh, sample, ids)
pm = obs.loc[cells].groupby("sample_id", observed=True)[["response", "irae_cat"]].first()
pm.index = pm.index.astype(str)
pm = add_irae_any(pm.loc[counts.index])
pm["group"] = contrast_groups(pm["response"], spec_c)
art = pd.read_csv(path(b["artefact_scores"]), sep="\t", index_col=0)
pm = pm.join(art[list(b["artefact_columns"])].rename(columns=b["artefact_columns"]))
pm.index.name = "sample_id"
counts.index.name = "sample_id"
counts.to_csv(out / "milo_counts.tsv", sep="\t")
pm.to_csv(out / "milo_design.tsv", sep="\t")
tab = pd.DataFrame({"nhood": ids, "index_cell": cells[idx], "size": size, "kth_distance": kth})
if "X_umap" in emb.obsm:
    u = np.asarray(emb.obsm["X_umap"])[keep][idx]
    tab["umap1"], tab["umap2"] = u[:, 0], u[:, 1]
for lev in mc["label_levels"]:
    ann = milo.annotate_nhoods(nh, obs.loc[cells, f"celltypist_{lev}"])
    tab[f"label_{lev}"], tab[f"label_frac_{lev}"] = ann["label"].to_numpy(), ann["label_frac"].to_numpy()
tab.to_csv(out / "milo_nhoods.tsv", sep="\t", index=False)
sp.save_npz(out / "milo_nhoods.npz", sp.csr_matrix(nh, dtype=np.int8))
pd.Series(cells).to_csv(out / "milo_cells.txt", index=False, header=False)
written += [str(out / f) for f in ("milo_counts.tsv", "milo_design.tsv", "milo_nhoods.tsv", "milo_nhoods.npz",
                                   "milo_cells.txt")]
n_grp = pm["group"].value_counts()

# %% Figures: neighbourhood size at the chosen k, median size by k
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(size, bins=60, color="0.4")
ax[0].axvline(target, color="tab:red", ls="--", label=f"{mc['size_factor']} x {n_pat} patients = {target}")
ax[0].axvline(np.median(size), color="k", label=f"median {np.median(size):.0f}")
ax[0].set(xlabel="cells per neighbourhood", ylabel="neighbourhoods", title=f"k = {k}, {len(idx)} neighbourhoods")
ax[0].legend(fontsize=8)
ax[1].plot(by_k["k"], by_k["median_size"], "o-", color="0.3")
ax[1].axhline(target, color="tab:red", ls="--")
ax[1].set(xlabel="k", ylabel="median cells per neighbourhood", title="size rule")
fig.tight_layout()
written += save(fig, out / "figures" / "nhood_size")
plt.close(fig)

# %% Settings and session log
settings = {"contrast": contrast, "k": int(k), "size_rule_met": bool(met), "size_target": int(target),
            "k_grid": grid, "prop": mc["prop"], "use_rep": mc["use_rep"], "n_dims": int(x.shape[1]), "seed": seed,
            "n_cells": int(keep.sum()), "n_patients": int(n_pat), "n_patients_by_group": n_grp.to_dict(),
            "n_nhoods": len(idx), "median_size": float(np.median(size)), "embedding": mc["embedding"],
            "embedding_md5": inputs[str(path(mc["embedding"]))]}
(out / "milo_settings.json").write_text(json.dumps(settings, indent=2))
written.append(str(out / "milo_settings.json"))
inputs[str(path(b["artefact_scores"]))] = md5sum(path(b["artefact_scores"]))
write_session_info(out, __file__, inputs, written)
log.info("k %d (rule met: %s), %d neighbourhoods, median size %.0f; groups %s; wrote %d files", k, met, len(idx),
         np.median(size), n_grp.to_dict(), len(written))
