import pandas as pd

from nsclc_pbmc.clean import flag_counts, heterotypic_clusters


def test_heterotypic_clusters_needs_both_criteria():
    # c1: 3/4 multiplets, high nUMI -> heterotypic; c2: 3/4 multiplets, low nUMI -> not; c3: none
    cluster = pd.Series(["c1"] * 4 + ["c2"] * 4 + ["c3"] * 4)
    mult = pd.Series([1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    numi = pd.Series([900] * 4 + [100] * 4 + [300] * 4, dtype=float)
    t = heterotypic_clusters(cluster, mult, numi, min_frac=0.4, min_numi_ratio=1.5)
    assert t["heterotypic"].to_dict() == {"c1": True, "c2": False, "c3": False}
    assert t.loc["c1", "frac_multiplets"] == 0.75


def test_flag_counts_percent_of_sample_and_all():
    flags = pd.DataFrame({"a": [True, False, True, False]})
    sample = pd.Series(["s1", "s1", "s2", "s2"])
    t = flag_counts(flags, sample)
    assert t.loc["s1", "pct_a"] == 50 and t.loc["all", "n_a"] == 2 and t.loc["all", "n_cells"] == 4
