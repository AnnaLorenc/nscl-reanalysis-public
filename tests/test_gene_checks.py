"""Tests for gene_checks.py (no real data)."""

import pandas as pd
import pytest

from nsclc_pbmc.gene_checks import (
    cpm,
    hgnc_annotation,
    origin_table,
    resolve_gene_set,
    set_membership,
)


def test_resolve_gene_set_three_forms(tmp_path):
    (tmp_path / "set.txt").write_text("A1\nA2\n")
    cfg = {"x": {"inline": ["G1", "G2"], "file": "set.txt", "d": {"genes": ["XIST"], "patterns": ["^RPS4Y"]}}}
    assert resolve_gene_set(cfg, "x.inline", tmp_path) == ({"G1", "G2"}, [])
    assert resolve_gene_set(cfg, "x.file", tmp_path) == ({"A1", "A2"}, [])
    assert resolve_gene_set(cfg, "x.d", tmp_path) == ({"XIST"}, ["^RPS4Y"])
    with pytest.raises(KeyError, match="x.missing"):
        resolve_gene_set(cfg, "x.missing", tmp_path)


def test_set_membership_genes_and_patterns():
    m = set_membership(pd.Index(["XIST", "RPS4Y1", "CD3E"]), {"sex": ({"XIST"}, ["^RPS4Y"])})
    assert m["nuis_sex"].tolist() == [True, True, False]


def test_origin_table_flags_gene_from_another_type():
    mean = pd.DataFrame({"T": [10.0, 50.0], "Mono": [500.0, 60.0]}, index=["LYZ", "IL7R"])
    hits = pd.DataFrame({"gene": ["LYZ", "IL7R"], "cell_type": ["T", "T"]})
    o = origin_table(mean, hits, ratio=3)
    assert o.loc[0, "origin_other_type"] == "Mono" and o.loc[0, "origin_ratio"] == 50 and o.loc[0, "origin_flag"]
    assert not o.loc[1, "origin_flag"]          # 60 / 50 = 1.2


def test_cpm_rows_sum_to_a_million():
    assert cpm(pd.DataFrame({"a": [1, 3], "b": [1, 1]})).sum(axis=1).round(6).eq(1e6).all()


def test_hgnc_annotation_prev_symbol_and_clone():
    hgnc = pd.DataFrame({"symbol": ["H2AZ1", "MLC1"], "name": ["H2A.Z variant 1", "modulator of VRAC 1"],
                         "locus_type": ["gene with protein product"] * 2, "prev_symbol": ["H2AFZ", None]})
    a = hgnc_annotation(pd.Index(["H2AFZ", "MLC1", "AL627309.1", "UNKNOWN"]), hgnc)
    assert a.loc["H2AFZ", "hgnc_symbol"] == "H2AZ1" and a.loc["H2AFZ", "hgnc_match"] == "prev_symbol"
    assert a.loc["MLC1", "hgnc_match"] == "approved"
    assert a.loc["AL627309.1", "clone_based"] and a.loc["UNKNOWN", "hgnc_match"] == "none"
