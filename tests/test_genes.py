import numpy as np
import pandas as pd
import scipy.sparse as sp

from nsclc_pbmc.genes import alias_hits, expected_ranks, gene_stats, odd_names, top_genes_by_group

NAMES = ["MALAT1", "MTND1", "RPS4X", "ENSG00000198888", "ACTB"]
X = sp.csr_matrix(np.array([[10, 5, 0, 1, 4], [20, 0, 3, 0, 4], [30, 7, 0, 0, 4]], dtype=float))


def test_alias_hits_finds_renamed_mito_and_var_columns():
    var = pd.DataFrame({"symbol": ["MALAT1", "MT-ND1", "RPS4X", "x", "ACTB"]}, index=NAMES)
    hits = alias_hits(NAMES, var, {"mito": r"(?i)^mt[-._]?", "ribo": r"^RP[SL]\d"})
    h = hits.set_index(["where", "pattern"])
    assert h.loc[("var_names", "mito"), "n_hits"] == 1       # MTND1
    assert h.loc[("symbol", "mito"), "n_hits"] == 1          # MT-ND1 in a var column
    assert h.loc[("var_names", "ribo"), "n_hits"] == 1


def test_gene_stats_and_ranks():
    st = gene_stats(X, NAMES)
    assert st.loc[0, "gene"] == "MALAT1" and st.loc[0, "rank"] == 1
    assert np.isclose(st["share_of_all_counts_pct"].sum(), 100)
    assert np.isclose(st.set_index("gene").loc["ACTB", "pct_cells"], 100)
    ex = expected_ranks(st, ["MALAT1", "B2M"])
    assert ex.set_index("gene").loc["B2M", "present"] == False  # noqa: E712


def test_top_genes_by_group_and_odd_names():
    top = top_genes_by_group(X, NAMES, pd.Series(["a", "a", "b"]), n=2)
    assert top.loc[top.sample_id == "a", "top_genes"].iloc[0].startswith("MALAT1")
    stats = pd.DataFrame({"gene": ["ACTB", "_unnamed.1", "AC092-x"], "rank": [1, 2, 3]})
    assert odd_names(stats, r"^[A-Z][A-Za-z0-9]*([-.][A-Za-z0-9]+)*$")["gene"].tolist() == ["_unnamed.1"]
