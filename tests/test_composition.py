"""Synthetic tests for composition.py (no real data needed)."""

import numpy as np
import pandas as pd
import pytest

from nsclc_pbmc.composition import (aitchison_matrix, assign, assignment_margins, clr, group_proportions,
                                    jensen_shannon_matrix, renormalise)


def _props(rows, cols=("a", "b", "c"), index=None):
    return renormalise(pd.DataFrame(rows, columns=list(cols), index=index))


def test_clr_rows_sum_to_zero():
    p = _props([[1, 2, 3], [0, 1, 1]])
    assert np.allclose(clr(p).sum(axis=1), 0)


def test_distance_zero_for_identical_rows_and_symmetric_order():
    p = _props([[1, 2, 3], [3, 2, 1]], index=["x", "y"])
    for f in (aitchison_matrix, jensen_shannon_matrix):
        d = f(p, p)
        assert np.allclose(np.diag(d), 0)
        assert d.loc["x", "y"] > 0
        assert np.allclose(d, d.T)


def test_weights_change_distance():
    a, b = _props([[1, 1, 1]], index=["x"]), _props([[3, 1, 1]], index=["y"])
    assert aitchison_matrix(a, b, weights={"a": 4.0}).iloc[0, 0] > aitchison_matrix(a, b).iloc[0, 0]


def test_assign_respects_allowed_mask():
    cost = pd.DataFrame([[0.0, 5, 5], [5, 0.0, 5], [5, 5, 0.0]], index=list("xyz"), columns=list("XYZ"))
    allowed = pd.DataFrame(True, index=cost.index, columns=cost.columns)
    chosen, total = assign(cost, allowed)
    assert chosen.to_dict() == {"x": "X", "y": "Y", "z": "Z"} and total == 0
    allowed.loc["x", "X"] = False  # forbid the best pair for x
    chosen, total = assign(cost, allowed)
    assert chosen["x"] != "X"
    # impossible: x may only go to X, y also only to X
    allowed = pd.DataFrame(False, index=cost.index, columns=cost.columns)
    allowed.loc["x", "X"] = allowed.loc["y", "X"] = allowed.loc["z", "Z"] = True
    with pytest.raises(ValueError):
        assign(cost, allowed)


def test_margins_known_values():
    cost = pd.DataFrame([[0.0, 1.0], [1.0, 0.0]], index=["x", "y"], columns=["X", "Y"])
    allowed = pd.DataFrame(True, index=cost.index, columns=cost.columns)
    m = assignment_margins(cost, allowed)
    # best total 0; swapping costs 1 + 1 = 2
    assert m["margin"].tolist() == [2.0, 2.0]
    assert m["assigned"].tolist() == ["X", "Y"]
    # forced assignment: no alternative -> inf margin
    allowed.loc["x", "Y"] = False
    allowed.loc["y", "X"] = False
    m = assignment_margins(cost, allowed)
    assert np.isinf(m["margin"]).all()


def test_group_proportions_and_conflict():
    counts = pd.DataFrame({"Naive B cells": [2, 0], "Memory B cells": [2, 0], "NK cells": [1, 4], "Plasma": [1, 1]},
                          index=["s1", "s2"])
    mapping = pd.DataFrame({"group": ["B", "NK"], "model": ["low", "low"], "regex": ["B cells", "^NK"]})
    out = group_proportions(counts, mapping, "low")
    assert np.allclose(out.sum(axis=1), 1)
    assert np.isclose(out.loc["s1", "B"], 4 / 5)  # Plasma dropped, renormalised over B + NK
    bad = pd.DataFrame({"group": ["B", "NK"], "model": ["low", "low"], "regex": ["cells", "NK"]})
    with pytest.raises(ValueError):
        group_proportions(counts, bad, "low")
