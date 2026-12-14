# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.2 Cell-level metadata (`obs`): inventory, classification, consistency
# Outputs: `obs_dictionary.tsv`, `obs_consistency.tsv`, `sample_label_table.tsv`.

# %%
import numpy as np
import pandas as pd

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("02_obs_dictionary")
out = path(cfg["outputs"]["results_01"])
out.mkdir(parents=True, exist_ok=True)
src = path(cfg["inputs"]["annotated"])
a = read_h5ad(src, backed=True)
o = a.obs.copy()
ing_cols = set(read_h5ad(path(cfg["inputs"]["ingested"]), backed=True).obs.columns)

# %% Column classification and meaning (from GEO metadata, the paper, and checks below)
meta = {
    "orig.ident": ("technical", "patient/sample ID (Seurat orig.ident); identical to sample_id"),
    "sample_id": ("technical", "patient/sample ID, <group>_<initials>; 33 values, 1 sample = 1 patient"),
    "nCount_RNA": ("technical", "UMI per cell; equals row sum of layers['counts'] (MT/ribosomal genes absent)"),
    "nFeature_RNA": ("technical", "genes detected per cell; equals non-zero genes in layers['counts']"),
    "umap1": ("technical", "author UMAP coordinate 1 (= obsm['X_umap'][:, 0])"),
    "umap2": ("technical", "author UMAP coordinate 2 (= obsm['X_umap'][:, 1])"),
    "dataset_id": ("technical", "constant: GEO series label"),
    "gsm": ("technical", "constant: single GEO sample GSM8712033 for all patients (not a batch proxy)"),
    "SubType": ("clinical", "response group as deposited: CR / DR (= AR) / PD (= priR) / irAE (= not evaluable)"),
    "response": ("clinical", "copy of SubType"),
    "harmonized_response": ("clinical", "harmonisation of SubType added during file preparation (not by the authors); EMPTY for all DR cells - do not use"),
    "irAE": ("clinical", "irAE category: non / mild_irAE / severe_irAE"),
    "SampleID": ("clinical", "binary irAE flag (irAE / non); disagrees with irAE for DR_KYG"),
    "tissue": ("clinical", "constant: PBMCs"),
    "time_point": ("clinical", "constant: baseline (pre-ICI)"),
    "indication": ("clinical", "constant: NSCLC"),
    "treatment": ("clinical", "constant: ICI_monotherapy"),
    "celltypist_Immune_All_High": ("CellTypist", "label from Immune_All_High model (added during file preparation); no confidence score stored"),
    "celltypist_Immune_All_Low": ("CellTypist", "label from Immune_All_Low model (added during file preparation); no confidence score stored"),
    "celltypist_COVID19_HumanChallenge_Blood": ("CellTypist", "label from COVID19_HumanChallenge_Blood model (added during file preparation); "
                                                "no confidence score stored"),
}
not_available = {
    "% mitochondrial reads": ("technical", "not computable: no MT- genes in the deposited matrix"),
    "doublet score / call": ("technical", "not deposited (authors ran DoubletFinder per sample)"),
    "library / sequencing batch, processing date": ("technical", "not deposited; no proxy (single GSM, barcode suffix always .1)"),
    "author major cell type (11 types)": ("author annotation", "not deposited"),
    "author subtypes (CD8 x10, CD4 x12, NK)": ("author annotation", "not deposited"),
    "CellTypist confidence / probability, majority voting": ("CellTypist", "not stored; omitted from step 01 by decision"),
    "histology, PD-L1, ICI agent, stage, sex, smoking, regimen": ("clinical", "not in object; per paper patient only "
                                                                  "(data/metadata/patients_paper.tsv), linked to samples in 1.3b"),
    "age, collection date": ("clinical", "not available in any file"),
}

# %% Inventory
rows = []
for c in o.columns:
    s = o[c]
    per_patient = int(o.groupby("sample_id", observed=True)[c].nunique(dropna=False).max())
    rows.append({
        "column": c, "category": meta.get(c, ("unclassified", ""))[0], "dtype": str(s.dtype),
        "n_unique": int(s.nunique(dropna=True)), "pct_missing": round(100 * s.isna().mean(), 2),
        "level": "patient" if per_patient == 1 else "cell",
        "in_ingested": c in ing_cols,
        "examples": " | ".join(map(str, pd.unique(s.dropna())[:4])),
        "notes": meta.get(c, ("", "TODO: not classified"))[1],
    })
inv = pd.DataFrame(rows)
na = pd.DataFrame([{"column": k, "category": v[0], "dtype": "", "n_unique": 0, "pct_missing": 100.0,
                    "level": "", "in_ingested": False, "examples": "", "notes": "NOT AVAILABLE: " + v[1]}
                   for k, v in not_available.items()])
dictionary = pd.concat([inv, na], ignore_index=True)
dictionary.to_csv(out / "obs_dictionary.tsv", sep="\t", index=False)
assert (inv["category"] != "unclassified").all(), inv.loc[inv.category == "unclassified", "column"].tolist()

# %% Consistency checks
cons = []
def add(check, result, note=""):
    cons.append({"check": check, "result": str(result), "note": note})
    log.info("%s: %s", check, result)

add("orig.ident == sample_id", bool((o["orig.ident"].astype(str) == o["sample_id"].astype(str)).all()))
add("SubType == response", bool((o["SubType"].astype(str) == o["response"].astype(str)).all()))
add("n patients (sample_id)", o["sample_id"].nunique(), "paper: 33")
add("cell IDs follow <sample_id>.txt_<16-nt barcode>.1",
    bool(pd.Series(o.index).str.fullmatch(r".+\.txt_[ACGT]{16}\.1").all()
         and all(i.startswith(s + ".txt_") for i, s in zip(o.index, o["sample_id"].astype(str)))))
bc = pd.Series(o.index).str.extract(r"_([ACGT]{16})\.")[0]
add("barcodes shared between patients", int((bc.value_counts() > 1).sum()),
    "expected by chance with a shared 10x barcode list; barcode alone is not a unique cell ID")
add("cells per patient (min / median / max)",
    "/".join(str(int(x)) for x in o["sample_id"].value_counts().describe()[["min", "50%", "max"]]))
hr_na = o.loc[o["harmonized_response"].isna(), "SubType"].astype(str).value_counts()
add("harmonized_response missing, by SubType", hr_na.to_dict(), "all DR cells missing: do not use")
pat = o[["sample_id", "SubType", "irAE", "SampleID"]].drop_duplicates()
mism = pat[(pat["SampleID"].astype(str) == "irAE") != (pat["irAE"].astype(str) != "non")]
add("SampleID disagrees with irAE (patients)", ", ".join(f"{r.sample_id} (irAE={r.irAE}, SampleID={r.SampleID})"
                                                         for r in mism.itertuples()) or "none",
    "paper Suppl. Fig. 1C counts this patient as non-irAE; Fig. 1B / Suppl. Table 1 imply mild")
add("library/batch proxies", "none: one GSM; suffix .1 for all cells; cells stored in contiguous blocks per patient")
pd.DataFrame(cons).to_csv(out / "obs_consistency.tsv", sep="\t", index=False)

# %% Patient-level labels as deposited (one row per sample)
lab = (o.groupby(["sample_id", "SubType", "irAE", "SampleID", "harmonized_response"], observed=True, dropna=False)
        .size().rename("n_cells").reset_index())
lab["response"] = lab["SubType"].astype(str).map(cfg["vocab"]["response_from_subtype"])
lab["irae_cat"] = lab["irAE"].astype(str).map(cfg["vocab"]["irae_from_data"])
lab.to_csv(out / "sample_label_table.tsv", sep="\t", index=False)
log.info("patients per response: %s", lab["response"].value_counts().to_dict())
log.info("patients per irAE: %s", lab["irae_cat"].value_counts().to_dict())

write_session_info(out, "02_obs_dictionary.py", inputs={str(src): md5sum(src)},
                   outputs=[str(out / f) for f in ("obs_dictionary.tsv", "obs_consistency.tsv", "sample_label_table.tsv")])
