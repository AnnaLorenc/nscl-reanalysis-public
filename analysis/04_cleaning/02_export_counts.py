# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 04.2 Export raw counts per sample for DecontX (R)
# Ambient RNA; decision D-022.
# DecontX runs on **all** 222,144 cells, before any removal: the RBC and platelet cells are the source profiles of
# the ambient haemoglobin and platelet RNA, so they must be present when contamination is estimated.
# Interface (Python -> R, one language per script): per sample, the raw counts of the sample's cells as the three
# vectors of a sparse matrix in gzip-compressed binary files (cells x genes CSR = genes x cells CSC, which R builds
# directly as a dgCMatrix) and the cluster labels (Immune_All_High) used by DecontX as `z`.
# Output: `data/interim/04_decontx/in/<sample>/{indptr,indices,data}.bin.gz` (int32, little-endian, gzip), `cells.tsv`
# (cell id, label), and `data/interim/04_decontx/in/genes.tsv` and `samples.tsv`.

# %%
import gzip

import numpy as np
import pandas as pd

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("02_export_counts")
c = cfg["clean"]
src = {"ingested": path(cfg["inputs"]["ingested"]), "annotated": path(cfg["inputs"]["annotated"])}
d_in = path(c["decontx_dir"]) / "in"
d_in.mkdir(parents=True, exist_ok=True)

# %% Load raw counts and labels (same cells, same order)
ing = read_h5ad(src["ingested"])
ann = read_h5ad(src["annotated"], backed=True)
if not (ing.obs_names == ann.obs_names).all():
    raise ValueError("ingested and annotated objects have different cells or order")
x = ing.X.tocsr()
if x.dtype.kind != "i":
    raise ValueError(f"raw counts expected as integers, got {x.dtype}")
labels = ann.obs[cfg["celltypist_cols"]["high"]].astype(str).to_numpy()
sample = ing.obs["sample_id"].astype(str).to_numpy()

# %% Write per sample
pd.Series(ing.var_names, name="gene").to_csv(d_in / "genes.tsv", sep="\t", index=False)
rows = []
for s in pd.unique(sample):
    idx = np.flatnonzero(sample == s)
    m = x[idx]
    m.sort_indices()
    d = d_in / s
    d.mkdir(exist_ok=True)
    for name, arr in (("indptr", m.indptr), ("indices", m.indices), ("data", m.data)):
        with gzip.open(d / f"{name}.bin.gz", "wb", compresslevel=6) as fh:
            fh.write(arr.astype("<i4").tobytes())
    pd.DataFrame({"cell": ing.obs_names[idx], "label": labels[idx]}).to_csv(d / "cells.tsv", sep="\t", index=False)
    rows.append({"sample_id": s, "n_cells": len(idx), "n_genes": x.shape[1], "nnz": m.nnz})
pd.DataFrame(rows).to_csv(d_in / "samples.tsv", sep="\t", index=False)
log.info("wrote %d samples, %d cells, %d non-zero counts", len(rows), x.shape[0], x.nnz)

write_session_info(path(c["results"]), "02_export_counts.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=[str(d_in / "samples.tsv"), str(d_in / "genes.tsv")])
