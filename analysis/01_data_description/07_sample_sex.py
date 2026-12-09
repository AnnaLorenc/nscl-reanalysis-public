# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.7 Sex per sample from expression (XIST, chrY genes)
# Pseudobulk per sample in non-myeloid cells (CellTypist High labels; limits ambient contamination).
# XIST is the decisive call. Consistency check: the paper table lists 3 females (config `sex.expected_n_female`).
# Inputs: `ingested.h5ad` (raw counts), `annotated.h5ad` (CellTypist labels; same cells, same order).
# Output: `results/01_data_description/sex_calls.tsv`.

# %%
import numpy as np
import pandas as pd

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.sex import sex_scores
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("07_sample_sex")
sx = cfg["sex"]
src_i, src_a = path(cfg["inputs"]["ingested"]), path(cfg["inputs"]["annotated"])
out = path(cfg["outputs"]["sex_calls"])
out.parent.mkdir(parents=True, exist_ok=True)

# %% Load
ing = read_h5ad(src_i)
obs = read_h5ad(src_a, backed=True).obs
if not (ing.obs_names == obs.index).all():
    raise ValueError("ingested and annotated objects have different cells or order")
label = obs[cfg["celltypist_cols"]["high"]].astype(str)
mask = ~label.str.contains(sx["exclude_label_regex"], regex=True).to_numpy()
log.info("cells used: %d of %d (labels excluded by regex %s)", mask.sum(), len(mask), sx["exclude_label_regex"])

# %% Scores and calls
calls = sex_scores(ing.X, ing.var_names, ing.obs["sample_id"], xist=sx["xist"], y_genes=sx["y_genes"],
                   cell_mask=mask, log2_margin=sx["log2_margin"])
log.info("chrY genes used: %s", calls["y_genes_used"].iloc[0])

# %% Consistency checks
n_f = int((calls["sex_inferred"] == "female").sum())
n_amb = int((calls["sex_inferred"] == "ambiguous").sum())
log.info("female: %d (expected %d), male: %d, ambiguous: %d", n_f, sx["expected_n_female"],
         int((calls["sex_inferred"] == "male").sum()), n_amb)
if n_f != sx["expected_n_female"] or n_amb:
    log.warning("sex calls differ from the paper table or are ambiguous: resolve before using sex for linking")
calls["sex_call_confidence"] = np.where(calls["sex_inferred"] == "ambiguous", "low", "high")

# %% Save
calls.round(4).to_csv(out, sep="\t")
write_session_info(out.parent, "07_sample_sex.py", inputs={str(src_i): md5sum(src_i), str(src_a): md5sum(src_a)},
                   outputs=[str(out)])
log.info("wrote %s", out)
