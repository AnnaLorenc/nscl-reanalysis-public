"""Step 02 helpers: covariate table, tests, feasibility, outliers, paper groups."""

import numpy as np
import pandas as pd
import pytest

from nsclc_pbmc import summary as sm


def _inputs():
    patients = pd.DataFrame({"sample_id": ["a", "b", "c"], "n_cells": [100, 200, 300],
                             "response": ["CR", "priR", "priR"], "irae_cat": ["none", "none", "severe"]})
    links = pd.DataFrame({"sample_id": ["a", "b", "c"], "paper_patient_id": ["P1", "P2", None],
                          "accepted": [True, False, False], "link_method": ["proportions", "unresolved", "unresolved"]})
    paper = pd.DataFrame({"paper_patient_id": ["P1", "P2"], "histology": ["Adeno", "SqCC"], "pdl1": ["high", "no"],
                          "prior_regimen": ["none_1st_line", "cis-pem"]})
    sex = pd.DataFrame({"sample_id": ["a", "b", "c"], "sex_inferred": ["male", "female", "male"]})
    return patients, links, paper, sex


def test_covariate_table_link_status_and_switch():
    d = sm.covariate_table(*_inputs()).set_index("sample_id")
    assert list(d["link_status"]) == ["accepted", "provisional", "none"]
    assert d.loc["b", "histology"] == "SqCC" and d.loc["a", "line_of_therapy"] == "1st line"
    assert d.loc["b", "line_of_therapy"] == "2nd+ line" and pd.isna(d.loc["c", "histology"])
    strict = sm.covariate_table(*_inputs(), include_unaccepted=False).set_index("sample_id")
    assert pd.isna(strict.loc["b", "histology"]) and strict.loc["a", "histology"] == "Adeno"
    assert strict.loc["b", "sex"] == "female"  # sex comes from the data, not the link


def test_crosstab_long_and_association():
    d = pd.DataFrame({"response": ["CR"] * 4 + ["priR"] * 4,
                      "pdl1": ["high"] * 4 + ["no"] * 3 + [None]})
    long = sm.crosstab_long(d, "response", "pdl1")
    assert long.loc[long["covariate_level"] == "not linked", "n_patients"].sum() == 1
    t = sm.association_test(d, "response", "pdl1")
    assert t["test"] == "fisher_exact" and t["n_patients"] == 7 and t["small_cells"]
    assert sm.association_test(d.assign(pdl1="high"), "response", "pdl1")["test"] is None


def test_cell_count_flags():
    f = sm.cell_count_flags(pd.Series([1000, 5000, 6000, 20000], index=list("abcd")), 2000, 2.0)
    assert list(f["flag"]) == ["< 2000", "", "", "> 2x median"]


def test_feasibility_by_arm_counts_and_fails():
    counts = pd.DataFrame({"T": [30, 25, 5, 40], "DC": [1, 2, 30, 0]}, index=["a", "b", "c", "d"])
    feas = sm.feasibility_long(counts, 20)
    groups = pd.DataFrame({"sample_id": list("abcd"), "response": ["CR", "CR", "priR", "priR"]})
    arm = sm.feasibility_by_arm(feas, groups, {"response": ["CR", "priR"]}, min_patients=2).set_index(["celltype", "arm"])
    assert arm.loc[("T", "CR"), "n_patients_feasible"] == 2 and not arm.loc[("T", "CR"), "fails"]
    assert arm.loc[("T", "priR"), "n_patients_feasible"] == 1 and arm.loc[("T", "priR"), "fails"]
    assert arm.loc[("DC", "CR"), "fails"] and not arm["arm_too_small"].any()


def test_robust_z_and_outliers():
    props = pd.DataFrame({"T": [0.5, 0.52, 0.48, 0.51, 0.9], "const": [0.1] * 5}, index=list("abcde"))
    z = sm.robust_z(props)
    assert z["const"].isna().all() and z.loc["e", "T"] > 10
    out = sm.composition_outliers(props, 3.5)
    assert list(out["sample_id"]) == ["e"] and out.loc[0, "proportion"] == pytest.approx(0.9)


def test_paper_group_proportions_drops_unmapped_and_renormalises():
    bars = pd.DataFrame({"CD4": [0.4], "CD8": [0.2], "NK": [0.2], "low": [0.2]}, index=["P1"])
    mapping = pd.DataFrame({"group": ["CD4", "NK_CD8"], "author_types": ["CD4", "CD8;Pro_CD8;NK"]})
    g = sm.paper_group_proportions(bars, mapping)
    assert g.loc["P1"].to_dict() == pytest.approx({"CD4": 0.5, "NK_CD8": 0.5})
    assert np.isclose(g.sum(axis=1), 1).all()


def test_analysable_levels_and_restricted_test():
    d = pd.DataFrame({"response": ["CR"] * 6 + ["priR"] * 6,
                      "hist": ["Adeno"] * 5 + ["NOS"] + ["SqCC"] * 5 + ["NOS"]})
    keep = sm.analysable_levels(d, "hist", 5)
    assert sorted(keep) == ["Adeno", "SqCC"]
    t = sm.association_test(d, "response", "hist", levels=keep)
    assert t["n_patients"] == 10 and t["test"] == "fisher_exact" and t["levels_used"] == "Adeno, SqCC"
