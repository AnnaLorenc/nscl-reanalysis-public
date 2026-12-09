# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.4 Annotation inventory (CellTypist only; author labels are not available)
# Description only; assessment is in step 03.
# Outputs in `results/01_data_description/annotation/`: label counts per model, sample x label tables
# (`counts_sample_x_<model>.tsv`, `proportions_sample_x_<model>.tsv`), pairwise
# cross-tabs between models (counts + row-normalised), populations flagged for later scrutiny.

# %%
import pandas as pd

from nsclc_pbmc.annotate import sample_by_label
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("04_annotation_inventory")
out = path(cfg["outputs"]["results_01"]) / "annotation"
out.mkdir(parents=True, exist_ok=True)
src = path(cfg["inputs"]["annotated"])
o = read_h5ad(src, backed=True).obs
models = cfg["celltypist_cols"]
written = []

# %% Label counts per model (cells and patients)
for key, col in models.items():
    t = (o.groupby(col, observed=True)
           .agg(n_cells=("sample_id", "size"), n_patients=("sample_id", "nunique"))
           .sort_values("n_cells", ascending=False))
    t["pct_cells"] = (100 * t["n_cells"] / len(o)).round(3)
    f = out / f"labels_{key}.tsv"
    t.to_csv(f, sep="\t")
    written.append(str(f))
    log.info("%s: %d labels", col, len(t))

# %% Cells per sample x label, counts and proportions (input to the patient linking, step 09, and to 02)
for key in ("high", "low"):
    counts, props = sample_by_label(o, "sample_id", models[key])
    for kind, tab in [("counts", counts), ("proportions", props.round(5))]:
        f = out / f"{kind}_sample_x_{key}.tsv"
        tab.to_csv(f, sep="\t")
        written.append(str(f))

# %% Pairwise cross-tabs between models
for r, c in [("high", "low"), ("high", "covid"), ("low", "covid")]:
    ct = pd.crosstab(o[models[r]], o[models[c]])
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index, ct.sum().sort_values(ascending=False).index]
    for kind, tab in [("counts", ct), ("rownorm", ct.div(ct.sum(axis=1), axis=0).round(4))]:
        f = out / f"crosstab_{r}_x_{c}_{kind}.tsv"
        tab.to_csv(f, sep="\t")
        written.append(str(f))

# %% Agreement summary: for each Immune_All_High label, share of cells whose Low label is the most common one
top = (pd.crosstab(o[models["high"]], o[models["low"]])
         .apply(lambda r: pd.Series({"n_cells": r.sum(), "top_low_label": r.idxmax(),
                                     "frac_top_low": round(r.max() / r.sum(), 3)}), axis=1)
         .sort_values("n_cells", ascending=False))
top.to_csv(out / "high_to_low_top_label.tsv", sep="\t")
written.append(str(out / "high_to_low_top_label.tsv"))

# %% Populations to scrutinise later (step 03): unusual in PBMC, proliferating, platelets/erythroid
patterns = {
    "macrophage-like": r"(?i)macrophage|mono-mac|kupffer",
    "proliferating / cycling": r"(?i)cycling|prolif",
    "platelets / megakaryocytes": r"(?i)megakaryocyte|platelet",
    # erythroid cells only (not erythrophagocytic macrophages or the MEMP progenitor)
    "erythroid": r"(?i)^((early|mid|late) )?erythroid$|^erythrocytes?$|^RBC",
    "progenitors / thymocytes (unexpected in adult PBMC)": r"(?i)HSC|MPP|thymocyte|^ETP|precursor|progenitor",
    "non-immune (epithelial etc.)": r"(?i)epithelial|fibroblast|endothelial",
    "NK / ILC": r"(?i)\bNK\b|ILC|natural killer",
}
rows = []
for key, col in models.items():
    labs = o[col].astype(str)
    for group, pat in patterns.items():
        m = labs.str.contains(pat, regex=True)
        if m.any():
            rows.append({"model": key, "population": group,
                         "labels": "; ".join(sorted(labs[m].unique())), "n_cells": int(m.sum()),
                         "n_patients": int(o.loc[m.to_numpy(), "sample_id"].nunique())})
flag = pd.DataFrame(rows)
flag.to_csv(out / "populations_to_scrutinise.tsv", sep="\t", index=False)
written.append(str(out / "populations_to_scrutinise.tsv"))
log.info("\n%s", flag.to_string(index=False))

write_session_info(out.parent, "04_annotation_inventory.py", inputs={str(src): md5sum(src)}, outputs=written)
