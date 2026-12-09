"""Synthetic dataset (src/nsclc_pbmc/synthetic.py): layout as clean_vN and the planted effects visible in raw data."""

import numpy as np
import pandas as pd

from nsclc_pbmc.synthetic import artefact_table, make_synthetic


def test_layout_and_design():
    a = make_synthetic(seed=1, cells_per_sample=150, n_background=50)
    assert np.allclose(a.layers["counts"].data, np.round(a.layers["counts"].data))
    for col in ("sample_id", "response", "irae_cat", "sex", "celltypist_Immune_All_High", "celltypist_Immune_All_Low"):
        assert col in a.obs
    pm = a.obs.groupby("sample_id", observed=True)[["response", "sex"]].first()
    assert len(pm) == 33
    assert pm["response"].value_counts().to_dict() == {"priR": 13, "AR": 8, "CR": 7, "NE": 5}
    assert (pm["sex"] == "female").sum() == 3
    assert ((pm["response"].isin(["CR", "AR", "priR"])) & (pm["sex"] == "female")).sum() == 1
    t = artefact_table(a)
    assert set(t.index) == set(pm.index) and "ex_vivo_activation_marsh" in t


def test_planted_effects():
    a = make_synthetic(seed=2)
    truth = a.uns["synthetic_truth"]
    obs, c = a.obs, a.layers["counts"]
    resp = obs["response"].isin(["CR", "AR"]).to_numpy()
    prir = (obs["response"] == "priR").to_numpy()
    gi = [a.var_names.get_loc(g) for g in truth["de_genes"]]
    for types, expect_up in ((truth["de_types_high"], True), (["Monocytes"], False)):
        m = obs["celltypist_Immune_All_High"].isin(types).to_numpy()
        lib = np.asarray(c.sum(axis=1)).ravel()
        cpm = np.asarray(c[:, gi].sum(axis=1)).ravel() / lib
        ratio = cpm[m & resp].mean() / cpm[m & prir].mean()
        assert (ratio > 1.5) if expect_up else (0.7 < ratio < 1.4)
    share = pd.crosstab(obs["sample_id"], obs["celltypist_Immune_All_High"], normalize="index")[truth["composition_type_high"]]
    r = obs.groupby("sample_id", observed=True)["response"].first()
    assert share[r.isin(["CR", "AR"])].mean() > 1.2 * share[r == "priR"].mean()
