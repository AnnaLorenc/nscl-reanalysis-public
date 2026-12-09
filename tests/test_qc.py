"""Step 03 helpers: QC metrics, MAD flags, lineage thresholds and conflicts, HVG exclusion sets."""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from nsclc_pbmc import embedding as em
from nsclc_pbmc import qc


def test_cell_metrics_fractions():
    genes = ["HBB", "PPBP", "PF4", "MALAT1", "CD3D"]
    counts = sp.csr_matrix(np.array([[2, 0, 0, 3, 5], [0, 1, 1, 0, 8]]))
    m = qc.cell_metrics(counts, genes, hb_genes=["HBB"], platelet_genes=["PPBP", "PF4"], malat1_gene="MALAT1",
                        extra_genes=["PF4"])
    assert list(m["n_umi"]) == [10, 10] and list(m["n_genes"]) == [3, 3]
    assert np.allclose(m["frac_hb"], [0.2, 0.0]) and np.allclose(m["frac_platelet"], [0.0, 0.2])
    assert np.allclose(m["frac_malat1"], [0.3, 0.0]) and list(m["counts_PF4"]) == [0, 1]


def test_mad_flags_both_tails_and_min_cells():
    rng = np.random.default_rng(0)
    v = rng.normal(10, 1, 100)
    v[0], v[1] = 30, -10
    df = pd.DataFrame({"s": ["a"] * 100 + ["b"] * 5, "m": np.r_[v, [100, 0, 0, 0, 0]]})
    f = qc.mad_flags(df, ["s"], ["m"], n_mad=4, min_cells=30)
    assert f.loc[0, "mad_high_m"] and f.loc[1, "mad_low_m"]
    assert not f.iloc[100:].any().any()  # group b too small: never flagged


def test_lineage_thresholds_and_conflicts():
    scores = pd.DataFrame({"T": [3.0, 2.0, 0.0, 2.5, 0.0], "B": [0.0, 0.1, 2.0, 2.0, 0.0],
                           "monocyte": [0.0, 0.0, 0.0, 0.0, 3.0], "DC": [0.0, 0.0, 0.0, 0.0, 2.0]})
    own = pd.Series(["T", "T", "B", "T", "monocyte"])
    thr = qc.lineage_thresholds(scores, own, positive_quantile=0.0, min_positive=0.5, min_own_cells=1,
                                fallback_positive=1.0)
    assert thr.loc["DC", "source"].startswith("fallback") and thr.loc["DC", "positive"] == 1.0
    assert (thr["detected"] == 0).all()
    c = qc.marker_conflicts(scores, thr, related_pairs=[["monocyte", "DC"]])
    assert list(c["marker_conflict"]) == [False, False, False, True, False]  # mono+DC is a related pair
    assert c.loc[3, "marker_conflict_pair"] == "T+B"


def test_off_lineage_summary_excludes_own_lineage():
    scores = pd.DataFrame({"T": [1.0, 0.0], "B": [0.2, 1.0]})
    thr = pd.DataFrame({"detected": [0.0, 0.0], "positive": [0.5, 0.5]}, index=["T", "B"])
    o = qc.off_lineage_summary(scores, thr, pd.Series(["T", "B"]), pd.Series(["s", "s"]), pd.Series(["Tc", "Bc"]))
    row = o[(o["own_lineage"] == "T") & (o["marker_lineage"] == "B")].iloc[0]
    assert row["frac_detected_only"] == 1.0 and row["frac_positive"] == 0.0
    # a cell positive for the other lineage counts as positive, not as detected-only (ambient)
    scores2 = pd.DataFrame({"T": [1.0, 1.0], "B": [0.2, 0.9]})
    o2 = qc.off_lineage_summary(scores2, thr, pd.Series(["T", "T"]), pd.Series(["s", "s"]), pd.Series(["Tc", "Tc"]))
    row2 = o2[o2["marker_lineage"] == "B"].iloc[0]
    assert row2["frac_detected_only"] == 0.5 and row2["frac_positive"] == 0.5
    assert not ((o["own_lineage"] == o["marker_lineage"]).any())


def test_excluded_genes_patterns_and_keep_list():
    var = ["TRAV1-2", "TRAV12-1", "TRBV20-1", "IGHD", "IGHD1-1", "TRAF3", "XIST", "CD3D"]
    sets = {"tcr_bcr_vdj": {"patterns": [r"^TR[ABDG][VDJ]\d", r"^IGHD\d"]}, "sex": {"genes": ["XIST"]}}
    ex = em.excluded_genes(var, sets, ["tcr_bcr_vdj", "sex"], keep={"genes": ["TRAV1-2"], "patterns": ["^TRBV20"]})
    assert set(ex["gene"]) == {"TRAV12-1", "IGHD1-1", "XIST"}  # IGHD constant gene, TRAF3, keep list stay
