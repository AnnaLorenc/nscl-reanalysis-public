# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.3 Patient-level metadata
# One row per data sample. Paper patients P01–P33 (`patients_paper.tsv`, read from paper Fig. 1B and
# Suppl. Table 1) can only be linked where response x irAE identifies a single patient.
# Outputs: `data/metadata/patients.tsv`, `data/metadata/data_dictionary.tsv`,
# `results/01_data_description/patient_reconciliation.tsv`.

# %%
import pandas as pd

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("03_patient_table")
out = path(cfg["outputs"]["results_01"])
src = path(cfg["inputs"]["annotated"])
o = read_h5ad(src, backed=True).obs
paper = pd.read_csv(path(cfg["inputs"]["patients_paper"]), sep="\t")

# %% Deposited patient labels
pt = (o.groupby(["sample_id", "SubType", "irAE", "SampleID"], observed=True).size()
        .rename("n_cells").reset_index())
pt["response"] = pt["SubType"].astype(str).map(cfg["vocab"]["response_from_subtype"])
pt["irae_cat"] = pt["irAE"].astype(str).map(cfg["vocab"]["irae_from_data"])
pt["irae_flag_SampleID"] = pt["SampleID"].astype(str)

# %% Link to paper patients: candidates = same response and irAE category
cand = paper.groupby(["response", "irae_cat"])["paper_patient_id"].apply(list).to_dict()
pt["paper_candidates"] = [cand.get((r, i), []) for r, i in zip(pt["response"], pt["irae_cat"])]
pt["n_candidates"] = pt["paper_candidates"].str.len()
pt["paper_patient_id"] = [c[0] if len(c) == 1 else "" for c in pt["paper_candidates"]]
pt["paper_candidates"] = pt["paper_candidates"].str.join(",")
pt["link"] = pt["n_candidates"].map(lambda n: "unique" if n == 1 else ("none" if n == 0 else "ambiguous"))

clin = ["irae_grade", "irae_types", "sex", "smoking", "ici_class", "ici_agent", "stage", "pdl1", "histology",
        "prior_regimen"]
pt = pt.merge(paper[["paper_patient_id", *clin]], on="paper_patient_id", how="left")
pt["source"] = ["labels: GEO metadata (SubType, irAE, SampleID); clinical: paper Fig. 1B + Suppl. Table 1 via "
                f"unique response x irAE match ({p})" if p else
                "labels: GEO metadata (SubType, irAE, SampleID); clinical: not linkable" for p in pt["paper_patient_id"]]
pt = pt.rename(columns={"SubType": "subtype_geo", "irAE": "irae_geo"}).drop(columns=["SampleID"])
cols = ["sample_id", "n_cells", "subtype_geo", "response", "irae_geo", "irae_cat", "irae_flag_SampleID",
        "paper_patient_id", "link", "n_candidates", "paper_candidates", *clin, "source"]
pt = pt[cols].sort_values(["response", "irae_cat", "sample_id"])
pt.to_csv(path(cfg["outputs"]["patients"]), sep="\t", index=False)
log.info("links: %s", pt["link"].value_counts().to_dict())

# %% Reconcile counts with the paper
rec = []
def cmp(item, ours, paper_value):
    rec.append({"item": item, "ours": ours, "paper": paper_value, "match": str(ours) == str(paper_value)})

cmp("patients", len(pt), 33)
for k, v in {"CR": 7, "AR": 8, "priR": 13, "NE": 5}.items():
    cmp(f"response {k} (patients)", int((pt["response"] == k).sum()), v)
for k, v in {"none": 20, "mild_mod": 6, "severe": 7}.items():
    cmp(f"irAE {k} (patients, irAE column)", int((pt["irae_cat"] == k).sum()), v)
cmp("irAE yes (patients, SampleID flag)", int((pt["irae_flag_SampleID"] == "irAE").sum()), 13)
cells = o.assign(r=o["SubType"].astype(str).map(cfg["vocab"]["response_from_subtype"]),
                 i=o["irAE"].astype(str).map(cfg["vocab"]["irae_from_data"]))
for k, v in cfg["paper"]["suppfig1_cells"]["response"].items():
    cmp(f"cells response {k} (Suppl. Fig. 1B)", int((cells["r"] == k).sum()), v)
for k, v in cfg["paper"]["suppfig1_cells"]["irae"].items():
    cmp(f"cells irAE {k} (Suppl. Fig. 1C)", int((cells["i"] == k).sum()), v)
# Paper-side table (Fig. 1B) against the paper text
for k, v in {"high": 20}.items():
    cmp("paper table: PD-L1 high (patients)", int((paper["pdl1"] == k).sum()), v)
cmp("paper table: Adeno (patients; 54.5%)", int((paper["histology"] == "Adeno").sum()), 18)
cmp("paper table: SqCC (patients; 33.3%)", int((paper["histology"] == "SqCC").sum()), 11)
recon = pd.DataFrame(rec)
recon.to_csv(out / "patient_reconciliation.tsv", sep="\t", index=False)
log.info("mismatches:\n%s", recon[~recon["match"]].to_string(index=False))

# %% Data dictionary (controlled vocabulary for patients.tsv)
dd = pd.DataFrame([
    ("sample_id", "patient/sample ID in the data (<group>_<initials>)", "33 values"),
    ("n_cells", "cells in the deposited object", "integer"),
    ("subtype_geo", "response group as deposited (GEO SubType)", "CR, DR, PD, irAE"),
    ("response", "response group, paper vocabulary", "CR, AR, priR, NE (not evaluable; stopped ICI for AEs)"),
    ("irae_geo", "irAE category as deposited (GEO irAE)", "non, mild_irAE, severe_irAE"),
    ("irae_cat", "irAE category, controlled", "none, mild_mod (CTCAE G1-2), severe (G>=3)"),
    ("irae_flag_SampleID", "binary irAE flag as deposited (GEO SampleID)", "irAE, non"),
    ("paper_patient_id", "paper patient number, filled only when uniquely linkable", "P01-P33 or empty"),
    ("link", "how the sample links to the paper table", "unique, ambiguous, none"),
    ("n_candidates", "paper patients with the same response and irae_cat", "integer"),
    ("paper_candidates", "those paper patient IDs", "comma-separated"),
    ("irae_grade", "max irAE CTCAE grade (Suppl. Table 1)", "none, G1-G4"),
    ("irae_types", "irAE types (Suppl. Table 1)", "free text"),
    ("sex", "sex (Fig. 1B)", "M, F"),
    ("smoking", "smoking status (Fig. 1B)", "never, former, current"),
    ("ici_class", "ICI class (Fig. 1B)", "aPD-1, aPD-L1, NA"),
    ("ici_agent", "ICI drug (Fig. 1B)", "pembrolizumab, nivolumab, atezolizumab, NA"),
    ("stage", "stage with sub-stage letter (Fig. 1B)", "IIIA-IVB"),
    ("pdl1", "PD-L1 tumour proportion score (Fig. 1B)", "high (>=50%), low (1-49%), no (<1%)"),
    ("histology", "tumour histology (Fig. 1B)", "Adeno, SqCC, NSCLC_NOS"),
    ("prior_regimen", "previous treatment regimen (Fig. 1B)", "cis-pem, car-gem, car-pac, none_1st_line"),
    ("source", "where each field comes from", "free text"),
], columns=["column", "description", "values"])
dd.to_csv(path(cfg["outputs"]["data_dictionary"]), sep="\t", index=False)

write_session_info(out, "03_patient_table.py",
                   inputs={str(src): md5sum(src), cfg["inputs"]["patients_paper"]: md5sum(path(cfg["inputs"]["patients_paper"]))},
                   outputs=[cfg["outputs"]["patients"], cfg["outputs"]["data_dictionary"],
                            str(out / "patient_reconciliation.tsv")])
