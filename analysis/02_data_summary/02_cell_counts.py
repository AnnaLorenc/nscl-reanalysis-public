# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 02.2 Cell counts per patient and per patient x cell type; pseudobulk feasibility
# Count tables come from step 01 (config
# `summary.counts_tables`), so this script reruns on clean_vN in step 05 by pointing the config to new tables.
# Feasibility at the main threshold and at the strict one (config `summary.min_cells_per_patient_celltype{,_strict}`);
# the tables have a `min_cells` column.
# Outputs in `results/02_data_summary/`: patients_cell_count_flags.tsv, figures/cells_per_patient.{png,pdf}, feasibility_matrix.tsv,
# feasibility_by_arm.tsv, feasibility_failures.tsv, figures/heatmap_patient_x_celltype_<model>.{png,pdf}.

# %%
import pandas as pd

from nsclc_pbmc import summary as sm
from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import cells_per_patient_bars, count_heatmap, save
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("02_cell_counts")
sc = cfg["summary"]
out = path(cfg["outputs"]["results_02"])
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {f"counts_{m}": path(p) for m, p in sc["counts_tables"].items()}
src["patients"] = path(cfg["outputs"]["patients"])
written = []

pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
resp, irae = cfg["vocab"]["response_levels"], cfg["vocab"]["irae_levels"]
order = (pat.assign(r=pd.Categorical(pat["response"], resp), i=pd.Categorical(pat["irae_cat"], irae))
            .sort_values(["r", "i"]).index)
groups = pat[["response", "irae_cat"]].assign(response_x_irae=pat["response"] + "/" + pat["irae_cat"]).reset_index()
comparisons = {"response": resp, "irae_cat": irae,
               "response_x_irae": sorted(groups["response_x_irae"].unique())}

# %% Cells per patient: outlier flags
flags = sm.cell_count_flags(pat["n_cells"], sc["min_cells_per_patient"], sc["max_fold_median"]).loc[order]
flags = flags.join(pat[["response", "irae_cat"]])
flags.to_csv(out / "patients_cell_count_flags.tsv", sep="\t")
written.append(str(out / "patients_cell_count_flags.tsv"))
log.info("flagged samples:\n%s", flags[flags["flag"] != ""])
fig = cells_per_patient_bars(flags["n_cells"], flags["response"], cfg["colours"]["response"],
                             min_cells=sc["min_cells_per_patient"], max_cells=sc["max_fold_median"] * flags["median_all"].iloc[0])
written += save(fig, out / "figures" / "cells_per_patient")

# %% Per model: heatmap, feasibility per patient x cell type, patients per arm
thresholds = [sc["min_cells_per_patient_celltype"], sc["min_cells_per_patient_celltype_strict"]]
feas_all, arm_all = [], []
for model in sc["counts_tables"]:
    counts = pd.read_csv(src[f"counts_{model}"], sep="\t", index_col=0).loc[order]
    counts = counts[counts.sum().sort_values(ascending=False).index]
    if counts.sum(axis=1).ne(pat.loc[order, "n_cells"]).any():
        raise ValueError(f"{model}: cells per sample differ from patients.tsv n_cells")
    fig = count_heatmap(counts, title=f"Cells per patient x CellTypist {model} label (rows: response / irAE order)",
                        row_colours=pat["response"].map(cfg["colours"]["response"]))
    written += save(fig, out / "figures" / f"heatmap_patient_x_celltype_{model}")
    for t in thresholds:  # main threshold first, then the strict one
        feas = sm.feasibility_long(counts, t).assign(model=model, min_cells=t)
        arm = sm.feasibility_by_arm(feas, groups, comparisons, sc["min_patients_per_arm"]).assign(model=model, min_cells=t)
        feas_all.append(feas), arm_all.append(arm)

feas = pd.concat(feas_all, ignore_index=True)[["model", "min_cells", "sample_id", "celltype", "n_cells", "feasible"]]
arm = pd.concat(arm_all, ignore_index=True)
arm = arm[["model", "min_cells", "celltype", "comparison", "arm", "n_patients", "n_patients_feasible", "median_cells",
           "fails", "arm_too_small"]]
for df, name in [(feas, "feasibility_matrix.tsv"), (arm, "feasibility_by_arm.tsv"),
                 (arm[arm["fails"]], "feasibility_failures.tsv")]:
    df.to_csv(out / name, sep="\t", index=False)
    written.append(str(out / name))
for t, a in arm.groupby("min_cells"):
    log.info("threshold %d cells, min %d patients per arm: %d of %d arm x cell type rows fail (%d of them: arm too small)",
             t, sc["min_patients_per_arm"], int(a["fails"].sum()), len(a), int((a["fails"] & a["arm_too_small"]).sum()))

write_session_info(out, "02_cell_counts.py", inputs={str(f): md5sum(f) for f in src.values()}, outputs=written)
