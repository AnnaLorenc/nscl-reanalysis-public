import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from nsclc_pbmc.sex import sex_scores

GENES = ["XIST", "DDX3Y", "UTY", "ACTB"]


def _counts(rows):
    return sp.csr_matrix(np.array(rows, dtype=float))


def test_female_male_ambiguous_calls():
    # columns: XIST, DDX3Y, UTY, ACTB
    X = _counts([[50, 0, 0, 50]] * 5      # sample f: XIST-high, no chrY
                + [[0, 20, 10, 70]] * 5   # sample m: chrY, no XIST
                + [[10, 10, 0, 80]] * 5)  # sample a: both similar
    groups = pd.Series(["f"] * 5 + ["m"] * 5 + ["a"] * 5)
    out = sex_scores(X, GENES, groups, xist="XIST", y_genes=["DDX3Y", "UTY", "KDM5D"])
    assert out.loc["f", "sex_inferred"] == "female"
    assert out.loc["m", "sex_inferred"] == "male"
    assert out.loc["a", "sex_inferred"] == "ambiguous"
    assert out.loc["f", "y_genes_used"] == "DDX3Y;UTY"  # KDM5D not in the data, ignored


def test_cell_mask_excludes_cells():
    # in sample s the first 3 cells carry XIST (e.g. contaminating myeloid cells), the others chrY
    X = _counts([[100, 0, 0, 0]] * 3 + [[0, 30, 0, 70]] * 7)
    groups = pd.Series(["s"] * 10)
    mask = np.array([False] * 3 + [True] * 7)
    assert sex_scores(X, GENES, groups, xist="XIST", y_genes=["DDX3Y"], cell_mask=mask).loc["s", "sex_inferred"] == "male"


def test_missing_genes_raise():
    X = _counts([[1, 1, 1, 1]])
    with pytest.raises(ValueError):
        sex_scores(X, ["A", "B", "C", "D"], pd.Series(["s"]), xist="XIST", y_genes=["DDX3Y"])
    with pytest.raises(ValueError):
        sex_scores(X, GENES, pd.Series(["s"]), xist="XIST", y_genes=["KDM5D"])
