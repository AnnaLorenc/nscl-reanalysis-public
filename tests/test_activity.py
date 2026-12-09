"""Tests for activity.py on synthetic statistics (no real data)."""

import decoupler as dc
import numpy as np
import pandas as pd

from nsclc_pbmc.activity import (
    bh,
    calibration,
    drivers,
    group_by_overlap,
    leading_genes,
    nuisance_matches,
    null_stats,
    prepare_net,
    spearman_within,
    top_by_abs,
    translate,
    translation_map,
    ulm_raw,
)


def test_translation_only_unique_links():
    miss = pd.DataFrame({"target": ["H2AZ1", "EPRS1", "X1", "X2"], "n_linked": [1, 2, 1, 1],
                         "data_genes_linked_by_hgnc": ["H2AFZ", "EPRS;QARS", "OLD", "OLD"]})
    tmap = translation_map(miss)
    assert tmap == {"H2AFZ": "H2AZ1"}                     # ambiguous target and two-way data gene dropped
    idx, done = translate(pd.Index(["H2AFZ", "CD3E"]), tmap)
    assert list(idx) == ["H2AZ1", "CD3E"] and len(done) == 1


def test_prepare_net_size_and_exclusion():
    net = pd.DataFrame({"source": ["A"] * 3 + ["B"] * 20, "target": [f"g{i}" for i in range(3)] + [f"g{i}" for i in range(20)]})
    n = prepare_net(net, pd.Index([f"g{i}" for i in range(30)]), (15, 500))
    assert set(n["source"]) == {"B"} and (n["weight"] == 1).all()
    assert prepare_net(net, pd.Index([f"g{i}" for i in range(30)]), (15, 500), exclude={"B"}).empty


def test_nuisance_match_by_gene_list():
    net = pd.DataFrame({"source": ["HYP"] * 10 + ["OTHER"] * 10, "target": [f"h{i}" for i in range(10)] + [f"o{i}" for i in range(10)]})
    assert nuisance_matches(net, {"hypoxia_set": {f"h{i}" for i in range(10)}}, 0.9) == {"HYP": "hypoxia_set"}


def test_ulm_raw_finds_planted_set_and_null_stats():
    rng = np.random.default_rng(1)
    genes = [f"g{i}" for i in range(1000)]
    obs = pd.Series(rng.normal(size=1000), index=genes)
    obs.iloc[:30] += 3                                     # planted shift in set A
    perms = pd.DataFrame(rng.normal(size=(100, 1000)), columns=genes, index=[f"p{i}" for i in range(100)])
    X = pd.concat([obs.to_frame("obs").T, perms])
    net = pd.DataFrame({"source": ["A"] * 30 + ["B"] * 30, "target": genes[:30] + genes[500:530], "weight": 1.0})
    es, p = ulm_raw(X, net, dc)
    assert es.loc["obs", "A"] > 5 and p.loc["obs", "A"] < 1e-6 and p.loc["obs", "B"] > 0.01
    ns = null_stats(es.loc["obs"], es.drop("obs"))
    assert ns.loc["A", "p_empirical"] == 1 / 101 and ns.loc["A", "z"] > 5 and abs(ns.loc["B", "z"]) < 3


def test_bh_matches_hand_example():
    assert bh(pd.Series([0.01, 0.04, 0.03, 0.5])).round(4).tolist() == [0.04, 0.0533, 0.0533, 0.5]


def test_top_drivers_grouping():
    assert top_by_abs(pd.Series([3, 2, -1, -4, 0.5], index=list("abcde")), 1).tolist() == [True, False, False, True, False]
    net = pd.DataFrame({"source": ["S"] * 3, "target": ["x", "y", "z"], "weight": [1.0, 1.0, -1.0]})
    assert drivers(pd.Series({"x": 2.0, "y": 0.5, "z": -3.0}), net, "S", 1, 2) == ["z", "x"]
    g = group_by_overlap(["a", "b", "c"], {"a": {1, 2, 3}, "b": {1, 2, 3, 4}, "c": {9}}, 0.5)
    assert g == {"a": "a", "b": "a", "c": "c"}
    m = {"a": {1, 2}, "b": {1, 2, 3, 4, 5, 6}}                  # overlap 2/2 = 1, Jaccard 2/6
    assert group_by_overlap(["a", "b"], m, 0.5, coefficient="overlap") == {"a": "a", "b": "a"}
    assert group_by_overlap(["a", "b"], m, 0.5, min_shared=3, coefficient="overlap") == {"a": "a", "b": "b"}
    assert leading_genes(pd.Series({"x": 2.5, "y": 1.0, "z": -3.0}), net, "S", 1, 2) == ["x", "z"]


def test_spearman_within_removes_the_group_difference():
    g = pd.Series(["a"] * 10 + ["b"] * 10)
    x = pd.Series(list(range(10)) + list(range(10, 20)), dtype=float)   # artefact: higher in b
    y = pd.Series([5.0] * 10 + [9.0] * 10) + pd.Series(np.tile([0.1, -0.1], 10))   # group difference only
    assert spearman_within(x, y, g) < 0.5 and pd.Series(x).corr(y, method="spearman") > 0.7
    assert spearman_within(x, x + g.eq("b") * 100, g) > 0.99


def test_calibration_under_the_null_is_low():
    rng = np.random.default_rng(2)
    c = calibration(pd.DataFrame(rng.normal(size=(100, 40))), alpha=0.1)
    assert c["share_perm_with_hit"] <= 0.2 and len(c["perm_max_abs_z"]) == 100
