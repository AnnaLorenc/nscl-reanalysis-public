# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.5 Identity and metadata integrity
# (i) Cross-sample mixtures: in a male sample, XIST+ cells
# should be rare, in a female one chrY+ cells (non-myeloid cells, as for the sex calls of 01). (ii) All cells of a
# sample carry the same patient-level labels.
# Inputs: `ingested.h5ad` (raw counts, obs), `data/interim/03_cell_qc.parquet` (labels), `sex_calls.tsv` (01).
# Outputs in `results/03_qc_batch/identity/`: sex_mixture.tsv, label_consistency.tsv, figures/sex_mixture.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nsclc_pbmc import qc
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.plotting import save
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("07_identity_checks")
idc, sx = cfg["identity"], cfg["sex"]
out = path(cfg["outputs"]["results_03"]) / "identity"
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {"ingested": path(cfg["inputs"]["ingested"]), "cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]),
       "sex": path(cfg["outputs"]["sex_calls"])}
written = []

# %% Load
ing = read_h5ad(src["ingested"])
cells = pd.read_parquet(src["cell_qc"], columns=["sample_id", "celltype_high"])
if not (ing.obs_names == cells.index).all():
    raise ValueError("cell order differs between ingested.h5ad and 03_cell_qc.parquet")
sex = pd.read_csv(src["sex"], sep="\t", index_col=0)["sex_inferred"]
mask = ~cells["celltype_high"].str.contains(sx["exclude_label_regex"], regex=True).to_numpy()

# %% (i) XIST+ / chrY+ cells per sample
mix = qc.sex_mixture(ing.X, ing.var_names, ing.obs["sample_id"].astype(str), xist=sx["xist"], y_genes=sx["y_genes"],
                     min_counts=idc["xist_detect_counts"], cell_mask=mask).join(sex.rename("sex_inferred"))
mix["frac_discordant"] = np.where(mix["sex_inferred"] == "female", mix["frac_chrY_pos"], mix["frac_xist_pos"])
mix["mixture_flag"] = mix["frac_discordant"] > idc["mixture_frac"]
mix = mix.sort_values("frac_discordant", ascending=False)
mix.round(4).to_csv(out / "sex_mixture.tsv", sep="\t")
written.append(str(out / "sex_mixture.tsv"))
log.info("samples flagged as possible mixtures (> %.0f%% discordant cells): %s", 100 * idc["mixture_frac"],
         list(mix.index[mix["mixture_flag"]]) or "none")

fig, ax = plt.subplots(figsize=(5, 4.5))
for s_, c in [("male", "#4C72B0"), ("female", "#DD8452")]:
    d = mix[mix["sex_inferred"] == s_]
    ax.scatter(d["frac_xist_pos"] * 100, d["frac_chrY_pos"] * 100, c=c, s=25, label=f"{s_} (sex call, 01)")
for s_, r in mix[mix["mixture_flag"]].iterrows():
    ax.annotate(s_, (r["frac_xist_pos"] * 100, r["frac_chrY_pos"] * 100), fontsize=7)
ax.set_xlabel("XIST+ cells, % of the sample's non-myeloid cells")
ax.set_ylabel("chrY+ cells, % of the sample's non-myeloid cells")
ax.legend(frameon=False, fontsize=7)
ax.set_title("One point = one sample. A mixture would put a sample between the two clusters", fontsize=8, loc="left")
written += save(fig, out / "figures" / "sex_mixture")

# %% (ii) one value per sample for the patient-level labels
cols = [c for c in ["orig.ident", "SubType", "SampleID", "irAE", "response", "gsm"] if c in ing.obs.columns]
lab = qc.label_consistency(ing.obs, "sample_id", cols)
lab["consistent"] = lab[cols].eq(1).all(axis=1)
lab.to_csv(out / "label_consistency.tsv", sep="\t", index=False)
written.append(str(out / "label_consistency.tsv"))
log.info("samples with more than one value in a patient-level column: %s",
         list(lab.loc[~lab["consistent"], "sample_id"]) or "none")

write_session_info(out.parent, "07_identity_checks.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=written)
