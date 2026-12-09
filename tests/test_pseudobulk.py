"""Synthetic tests for pseudobulk.py (no real data needed). filter_by_expr was also checked against
edgeR 4.8.2 filterByExpr on three synthetic sets (identical genes kept)."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from nsclc_pbmc.pseudobulk import (add_irae_any, aggregate_counts, filter_by_expr, gene_flags, list_celltypes,
                                   permute_within, read_profile, select_profiles, slugify)


def test_filter_by_expr_hand_example():
    # 4 samples, library 1e6 each -> CPM cutoff 10; smallest group n = 2
    counts = pd.DataFrame({"keep": [20, 20, 0, 0], "one_sample": [40, 0, 0, 0], "low_total": [10, 4, 0, 0]},
                          index=list("abcd"))
    counts["filler"] = 1_000_000 - counts.sum(axis=1)
    group = pd.Series(["x", "x", "y", "y"], index=list("abcd"))
    keep = filter_by_expr(counts, group)
    assert keep["keep"] and not keep["one_sample"] and not keep["low_total"]


def test_filter_by_expr_large_group_rule():
    # smallest group 20 > large_n 10 -> n = 10 + 10 * 0.7 = 17 samples needed
    counts = pd.DataFrame({"g17": [50] * 17 + [0] * 23, "g16": [50] * 16 + [0] * 24}, index=range(40))
    counts["filler"] = 1_000_000 - counts.sum(axis=1)
    keep = filter_by_expr(counts, pd.Series(["x"] * 20 + ["y"] * 20, index=range(40)))
    assert keep["g17"] and not keep["g16"]


def test_select_profiles_and_irae_any():
    meta = pd.DataFrame({"response": ["CR", "priR", "NE", "AR"], "n_cells": [50, 10, 80, 30],
                         "irae_cat": ["none", "severe", "severe", "mild_mod"]}, index=["a", "b", "c", "d"])
    assert list(select_profiles(meta, ["CR", "AR", "priR"], 20)) == ["a", "d"]
    assert list(select_profiles(meta, ["CR", "AR", "priR"], 20, exclude=["d"])) == ["a"]
    assert list(add_irae_any(meta)["irae_any"]) == ["none", "any", "any", "any"]


def test_gene_flags_vdj_only():
    genes = pd.Index(["TRBV5-1", "IGHV3-23", "IGHD1-1", "IGHD", "TRAC", "CD3D"])
    f = gene_flags(genes, [r"^TR[ABDG][VDJ]\d", r"^IG[HKL][VJ]\d", r"^IGHD\d"])
    assert list(f) == [True, True, True, False, False, False]


def test_permute_keeps_labels():
    lab = pd.Series(["CR"] * 7 + ["priR"] * 13)
    p = permute_within(lab, np.random.default_rng(0))
    assert sorted(p) == sorted(lab) and (p.index == lab.index).all()


def test_read_profile_roundtrip(tmp_path):
    d = tmp_path / "Immune_All_High"
    d.mkdir()
    pd.DataFrame({"cell_type": ["T cells"], "slug": ["t_cells"]}).to_csv(d / "index.tsv", sep="\t", index=False)
    pd.DataFrame({"G1": [1, 2], "G2": [3, 4]}, index=pd.Index(["s1", "s2"], name="sample_id")).to_csv(
        d / "t_cells_counts.tsv", sep="\t")
    pd.DataFrame({"response": ["CR", "priR"], "irae_cat": ["none", "severe"], "n_cells": [30, 40]},
                 index=pd.Index(["s2", "s1"], name="sample_id")).to_csv(d / "t_cells_meta.tsv", sep="\t")
    assert list(list_celltypes(tmp_path, "Immune_All_High")["slug"]) == ["t_cells"]
    counts, meta = read_profile(tmp_path, "Immune_All_High", "t_cells")
    assert list(meta.index) == ["s1", "s2"] and counts.dtypes.eq(np.int64).all()


def test_aggregate_counts_sums_per_group():
    counts = sp.csr_matrix(np.array([[1, 0], [2, 3], [0, 5], [4, 4]]))
    sums, labels = aggregate_counts(counts, pd.Series(["b", "a", "b", "a"]))
    assert list(labels) == ["a", "b"]
    assert sums.toarray().tolist() == [[6, 7], [1, 5]]


def test_slugify_keeps_marker_signs_apart():
    assert slugify("CD16+ NK cells") == "cd16pos_nk_cells"
    assert slugify("CD16- NK cells") == "cd16neg_nk_cells"
    assert slugify("Tcm/Naive helper T cells") == "tcm_naive_helper_t_cells"
    assert slugify("Non-classical monocytes") == "non_classical_monocytes"


def test_contrast_groups():
    from nsclc_pbmc.pseudobulk import contrast_groups
    resp = pd.Series(["CR", "AR", "priR", "NE"], index=list("abcd"))
    g = contrast_groups(resp, {"groups": {"resp": ["CR", "AR"], "priR": ["priR"]}})
    assert g.iloc[:3].tolist() == ["resp", "resp", "priR"] and pd.isna(g["d"])
    meta = pd.DataFrame({"group": g, "n_cells": [30, 10, 25, 40]})
    assert list(select_profiles(meta, ["resp", "priR"], 20, column="group")) == ["a", "c"]


def _loo_data():
    rng = np.random.default_rng(0)
    idx = [f"s{i}" for i in range(12)]
    cols = ["shift", "one_patient"] + [f"flat{j}" for j in range(20)]   # flat genes anchor the size factors
    x = pd.DataFrame(rng.poisson(100, (12, len(cols))), index=idx, columns=cols)
    x.loc[idx[:6], "shift"] *= 2                       # real effect: all six num samples doubled
    x.loc["s0", "one_patient"] = 3000                  # effect carried by one num sample
    group = pd.Series(["resp"] * 6 + ["priR"] * 6, index=idx)
    return x, group


def test_leave_one_out_lfc_flags_single_patient():
    from nsclc_pbmc.pseudobulk import leave_one_out_lfc
    x, group = _loo_data()
    r = leave_one_out_lfc(x, group, "resp", "priR")
    assert r.loc["shift", "lfc_all"] > 0.8 and r.loc["shift", "loo_frac_kept"] > 0.8
    assert r.loc["one_patient", "loo_patient"] == "s0"
    assert r.loc["one_patient", "loo_frac_kept"] < 0.2      # effect mostly gone without s0
    assert not r["loo_sign_flip"]["shift"]


def test_leave_one_out_lfc_matches_explicit_refit_of_means():
    from nsclc_pbmc.pseudobulk import leave_one_out_lfc
    x, group = _loo_data()
    r = leave_one_out_lfc(x, group, "resp", "priR")
    logx = np.log(x.astype(float))
    sf = np.exp((logx - logx.mean(axis=0)).median(axis=1))
    norm = x.div(sf, axis=0)
    keep = norm.drop(index="s0")
    g = group.drop(index="s0")
    expected = np.log2((keep[g == "resp"].mean() + 0.5) / (keep[g == "priR"].mean() + 0.5))
    assert np.isclose(r.loc["one_patient", "lfc_loo_patient"], expected["one_patient"])
    assert np.allclose(r["lfc_all"], np.log2((norm[group == "resp"].mean() + 0.5)
                                                 / (norm[group == "priR"].mean() + 0.5)))


def test_leave_one_out_lfc_ignores_other_groups_and_needs_two_per_group():
    from nsclc_pbmc.pseudobulk import leave_one_out_lfc
    x, group = _loo_data()
    g2 = group.copy()
    g2["s11"] = "NE"
    r = leave_one_out_lfc(x, g2, "resp", "priR")
    assert "s11" not in set(r["loo_patient"])
    import pytest
    with pytest.raises(ValueError):
        leave_one_out_lfc(x.iloc[[0, 6]], group.iloc[[0, 6]], "resp", "priR")
