"""Step 02 helpers: patient-level design tables, cell-count feasibility and composition outliers.

Unit of replication = patient (one sample per patient). Everything here works on per-sample tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

# Covariates taken from the paper table (Fig. 1B) through the sample -> paper patient links
PAPER_COVARIATES = ["histology", "pdl1", "ici_agent", "line_of_therapy", "smoking", "stage"]


def line_of_therapy(prior_regimen: pd.Series) -> pd.Series:
    """'1st line' if no prior regimen (ICI first line), else '2nd+ line'; NA stays NA."""
    out = np.where(prior_regimen.isna(), None,
                   np.where(prior_regimen == "none_1st_line", "1st line", "2nd+ line"))
    return pd.Series(out, index=prior_regimen.index, dtype="object")


def covariate_table(patients: pd.DataFrame, links: pd.DataFrame, paper: pd.DataFrame,
                    sex_calls: pd.DataFrame, *, include_unaccepted: bool = True) -> pd.DataFrame:
    """One row per sample: response, irAE, n_cells, sex (from the data), link status and the paper
    covariates of the linked paper patient.

    `link_status`: 'accepted' (link above the margin threshold, or accepted by decision), 'provisional' (assigned by step 01 but
    not accepted) or 'none'. With `include_unaccepted=False`, provisional links get no paper covariates.
    `patients`: sample_id, n_cells, response, irae_cat. `links`: sample_id, paper_patient_id, accepted,
    link_method. `paper`: paper_patient_id + covariate columns (incl. prior_regimen).
    `sex_calls`: sample_id, sex_inferred."""
    d = patients[["sample_id", "n_cells", "response", "irae_cat"]].copy()
    d = d.merge(sex_calls[["sample_id", "sex_inferred"]].rename(columns={"sex_inferred": "sex"}),
                on="sample_id", how="left")
    lk = links[["sample_id", "paper_patient_id", "accepted", "link_method"]].copy()
    lk["link_status"] = np.where(lk["paper_patient_id"].isna(), "none",
                                 np.where(lk["accepted"].astype(bool), "accepted", "provisional"))
    d = d.merge(lk.drop(columns="accepted"), on="sample_id", how="left")
    d["link_status"] = d["link_status"].fillna("none")
    use = d["link_status"].isin(["accepted", "provisional"] if include_unaccepted else ["accepted"])
    pap = paper.copy()
    pap["line_of_therapy"] = line_of_therapy(pap["prior_regimen"])
    cols = [c for c in PAPER_COVARIATES if c in pap.columns]
    d = d.merge(pap[["paper_patient_id", *cols]], on="paper_patient_id", how="left")
    d.loc[~use, cols] = None
    d["covariates_used"] = use
    return d


def counts_by_group(d: pd.DataFrame, col: str, levels: list[str] | None = None) -> pd.DataFrame:
    """Patients per level of `col` (levels in the given order, zeros kept)."""
    vc = d[col].value_counts()
    levels = levels or list(vc.index)
    return pd.DataFrame({"variable": col, "level": levels, "n_patients": [int(vc.get(lv, 0)) for lv in levels]})


def crosstab_long(d: pd.DataFrame, outcome: str, covariate: str) -> pd.DataFrame:
    """Long table outcome x covariate (patients), NA covariate shown as 'not linked'."""
    cov = d[covariate].fillna("not linked")
    ct = pd.crosstab(d[outcome], cov)
    out = ct.stack().rename("n_patients").reset_index()
    out.columns = ["outcome_level", "covariate_level", "n_patients"]
    out.insert(0, "covariate", covariate)
    out.insert(0, "outcome", outcome)
    return out


def analysable_levels(d: pd.DataFrame, covariate: str, min_patients: int) -> list:
    """Covariate levels with at least `min_patients` patients (missing values excluded)."""
    vc = d[covariate].value_counts()
    return list(vc.index[vc >= min_patients])


def association_test(d: pd.DataFrame, outcome: str, covariate: str, levels: list | None = None) -> dict:
    """Descriptive association test on patients with a covariate value (NA dropped).

    `levels`: covariate levels to keep (e.g. from `analysable_levels`); default all.
    Fisher's exact test for 2x2 tables, chi-square otherwise. `min_expected` < 5 flags an unreliable
    chi-square (small cells). Returns NaN p-value if the table has fewer than 2 rows or columns."""
    sub = d[[outcome, covariate]].dropna()
    if levels is not None:
        sub = sub[sub[covariate].isin(levels)]
    ct = pd.crosstab(sub[outcome], sub[covariate])
    res = {"outcome": outcome, "covariate": covariate, "levels_used": ", ".join(map(str, ct.columns)),
           "n_patients": int(ct.to_numpy().sum()),
           "table_shape": f"{ct.shape[0]}x{ct.shape[1]}", "test": None, "p_value": np.nan,
           "min_expected": np.nan, "small_cells": None}
    if min(ct.shape) < 2:
        return res
    chi2, p, _, expected = chi2_contingency(ct)
    res["min_expected"] = float(expected.min())
    res["small_cells"] = bool((expected < 5).any())
    if ct.shape == (2, 2):
        res["test"], res["p_value"] = "fisher_exact", float(fisher_exact(ct)[1])
    else:
        res["test"], res["p_value"] = "chi2", float(p)
    return res


def cell_count_flags(n_cells: pd.Series, min_cells: int, max_fold_median: float) -> pd.DataFrame:
    """Flag samples with fewer than `min_cells` or more than `max_fold_median` x the median."""
    med = float(n_cells.median())
    flag = np.where(n_cells < min_cells, f"< {min_cells}",
                    np.where(n_cells > max_fold_median * med, f"> {max_fold_median:g}x median", ""))
    return pd.DataFrame({"n_cells": n_cells, "median_all": med, "flag": flag}, index=n_cells.index)


def feasibility_long(counts: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """samples x cell types -> long table with `feasible` = n_cells >= threshold."""
    out = counts.rename_axis(index="sample_id", columns="celltype").stack().rename("n_cells").reset_index()
    out["feasible"] = out["n_cells"] >= threshold
    return out


def feasibility_by_arm(feas: pd.DataFrame, groups: pd.DataFrame, comparisons: dict[str, list[str]],
                       min_patients: int) -> pd.DataFrame:
    """Patients per arm with enough cells, for each cell type and comparison.

    `groups`: sample_id + one column per comparison (e.g. response, irae_cat, response_x_irae).
    `comparisons`: column -> arm levels to report. An arm `fails` if fewer than `min_patients`
    patients reach the threshold; `arm_too_small` marks arms with fewer than `min_patients` patients at all."""
    f = feas.merge(groups, on="sample_id", how="left")
    rows = []
    for comp, levels in comparisons.items():
        g = f.groupby(["celltype", comp], observed=True)
        t = g.agg(n_patients=("sample_id", "nunique"), n_patients_feasible=("feasible", "sum"),
                  median_cells=("n_cells", "median")).reset_index().rename(columns={comp: "arm"})
        t = t[t["arm"].isin(levels)]
        t.insert(1, "comparison", comp)
        rows.append(t)
    out = pd.concat(rows, ignore_index=True)
    out["n_patients_feasible"] = out["n_patients_feasible"].astype(int)
    out["fails"] = out["n_patients_feasible"] < min_patients
    out["arm_too_small"] = out["n_patients"] < min_patients  # fails whatever the cell numbers
    return out


def robust_z(props: pd.DataFrame) -> pd.DataFrame:
    """Column-wise robust z-score: (x - median) / (1.4826 * MAD). Columns with MAD = 0 give NaN."""
    med = props.median()
    mad = (props - med).abs().median() * 1.4826
    return (props - med) / mad.replace(0, np.nan)


def composition_outliers(props: pd.DataFrame, z_threshold: float) -> pd.DataFrame:
    """Long table of sample x cell type with |robust z| above the threshold."""
    z = robust_z(props)
    out = z.rename_axis(index="sample_id", columns="celltype").stack().rename("robust_z").reset_index()
    out = out[out["robust_z"].abs() > z_threshold].copy()
    out["proportion"] = [props.loc[s, c] for s, c in zip(out["sample_id"], out["celltype"])]
    out["cohort_median"] = [props[c].median() for c in out["celltype"]]
    return out.sort_values("robust_z", key=np.abs, ascending=False).reset_index(drop=True)


def paper_group_proportions(bars: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Author-type proportions (digitised Suppl. Fig. 1A; rows = paper patients) summed into the
    mapping groups (`author_types`, ';'-separated) and renormalised. Author types in no group (e.g.
    'low') are dropped."""
    out = {}
    for _, row in mapping.drop_duplicates("group").iterrows():
        types = [t for t in str(row["author_types"]).split(";") if t in bars.columns]
        out[row["group"]] = bars[types].sum(axis=1)
    df = pd.DataFrame(out)
    return df.div(df.sum(axis=1), axis=0)
