# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 02.1 Patient-level design tables
# One row per patient (= sample).
# Response and irAE come from the data (`patients.tsv`), sex from expression (`sex_calls.tsv`), all other
# covariates from the paper table (`patients_paper.tsv`) through the links of step 01 (`patients_links.tsv`).
# The links are PROVISIONAL (mapping and threshold not fixed, D-007): by default all assigned links are used
# (config `summary.use_provisional_links`); `link_status` says which are accepted and which provisional.
# Outputs in `results/02_data_summary/`: patients_by_group.tsv, crosstab_response_x_irae.tsv,
# crosstab_outcome_x_covariate.tsv, association_tests.tsv, patient_covariates.tsv, provisional_links.tsv,
# figures/design_matrix.{png,pdf}.

# %%
import pandas as pd

from nsclc_pbmc import summary as sm
from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import design_matrix, save
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("01_design_tables")
sc = cfg["summary"]
out = path(cfg["outputs"]["results_02"])
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {k: path(cfg["outputs"][k]) for k in ("patients", "patients_links", "sex_calls")}
src["patients_paper"] = path(cfg["inputs"]["patients_paper"])
written = []


def tsv(df: pd.DataFrame, name: str, **kw) -> None:
    f = out / name
    df.to_csv(f, sep="\t", index=False, **kw)
    written.append(str(f))


# %% One covariate table per patient
d = sm.covariate_table(pd.read_csv(src["patients"], sep="\t"), pd.read_csv(src["patients_links"], sep="\t"),
                       pd.read_csv(src["patients_paper"], sep="\t"), pd.read_csv(src["sex_calls"], sep="\t"),
                       include_unaccepted=sc["use_provisional_links"])
resp, irae = cfg["vocab"]["response_levels"], cfg["vocab"]["irae_levels"]
d["response"] = pd.Categorical(d["response"], resp)
d["irae_cat"] = pd.Categorical(d["irae_cat"], irae)
d = d.sort_values(["response", "irae_cat", "sample_id"]).reset_index(drop=True)
tsv(d, "patient_covariates.tsv")
# samples whose covariates rest on a link that is not accepted (or missing): limitation of the covariate tables
weak = d.loc[d["link_status"] != "accepted", ["sample_id", "response", "irae_cat", "paper_patient_id",
                                              "link_status", "link_method", "covariates_used"]]
tsv(weak, "provisional_links.tsv")
log.info("patients: %d; links accepted %d, provisional %d, none %d; covariates used for %d",
         len(d), *(int((d["link_status"] == s).sum()) for s in ("accepted", "provisional", "none")),
         int(d["covariates_used"].sum()))

# %% Patients per group, response x irAE
tsv(pd.concat([sm.counts_by_group(d, "response", resp), sm.counts_by_group(d, "irae_cat", irae),
               sm.counts_by_group(d, "sex")]), "patients_by_group.tsv")
ct = pd.crosstab(d["response"], d["irae_cat"], margins=True, margins_name="total", dropna=False)
ct.to_csv(out / "crosstab_response_x_irae.tsv", sep="\t")
written.append(str(out / "crosstab_response_x_irae.tsv"))
log.info("response x irAE:\n%s", ct)

# %% Outcome x covariate (per patient; samples without covariates shown as 'not linked') and descriptive tests
# `analysable`: level has >= summary.min_patients_per_level patients (shown in the report, used in the tests)
long, tests = [], []
for outcome in ("response", "irae_cat"):
    for cov in sc["covariates"]:
        keep = sm.analysable_levels(d, cov, sc["min_patients_per_level"])
        ct = sm.crosstab_long(d, outcome, cov)
        long.append(ct.assign(analysable=ct["covariate_level"].isin(keep)))
        tests.append(sm.association_test(d, outcome, cov, levels=keep))
tsv(pd.concat(long, ignore_index=True), "crosstab_outcome_x_covariate.tsv")
tsv(pd.DataFrame(tests), "association_tests.tsv", float_format="%.4g")

# %% Design matrix figure: one column per patient, ordered by response then irAE
pal = {"response": cfg["colours"]["response"], "irae_cat": cfg["colours"]["irae"],
       "sex": {"male": "#8DA0CB", "female": "#E78AC3"},
       "link_status": {"accepted": "#4D4D4D", "provisional": "#BDBDBD", "none": "#FFFFFF"}}
fig = design_matrix(d.assign(response=d["response"].astype(str), irae_cat=d["irae_cat"].astype(str)),
                    sc["design_rows"], pal)
written += save(fig, out / "figures" / "design_matrix")

write_session_info(out, "01_design_tables.py", inputs={str(f): md5sum(f) for f in src.values()}, outputs=written)
