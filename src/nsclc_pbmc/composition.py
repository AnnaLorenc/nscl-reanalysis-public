"""Composition helpers: compositional distances and one-to-one sample assignment (patient linking)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BIG = 1e6  # cost of a forbidden (sample, patient) pair


def renormalise(df: pd.DataFrame) -> pd.DataFrame:
    """Rows sum to 1."""
    return df.div(df.sum(axis=1), axis=0)


def clr(props: pd.DataFrame, pseudo: float = 0.005) -> pd.DataFrame:
    """Centred log-ratio of row-wise proportions; `pseudo` is added before renormalising (zeros)."""
    p = renormalise(props + pseudo)
    lg = np.log(p)
    return lg.sub(lg.mean(axis=1), axis=0)


def aitchison_matrix(a: pd.DataFrame, b: pd.DataFrame, *, pseudo: float = 0.005,
                     weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Aitchison distance (Euclidean in CLR space) between rows of `a` and rows of `b`.

    Columns must be the same groups. `weights` (group -> weight) scale the CLR coordinates by
    sqrt(weight), so robust groups count more. Result: len(a) x len(b)."""
    cols = list(a.columns)
    if set(cols) != set(b.columns):
        raise ValueError("a and b must have the same columns")
    ca, cb = clr(a[cols], pseudo), clr(b[cols], pseudo)
    w = np.sqrt(np.array([(weights or {}).get(c, 1.0) for c in cols]))
    diff = ca.to_numpy()[:, None, :] * w - cb.to_numpy()[None, :, :] * w
    return pd.DataFrame(np.linalg.norm(diff, axis=2), index=a.index, columns=b.index)


def jensen_shannon_matrix(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Jensen-Shannon distance (base 2, square root of the divergence) between rows of a and b."""
    cols = list(a.columns)
    pa, pb = renormalise(a[cols]).to_numpy(), renormalise(b[cols]).to_numpy()
    out = np.zeros((len(pa), len(pb)))
    for i, x in enumerate(pa):
        for j, y in enumerate(pb):
            m = (x + y) / 2
            kl = lambda p, q: np.sum(np.where(p > 0, p * np.log2(p / np.where(q > 0, q, 1)), 0.0))
            out[i, j] = np.sqrt(max((kl(x, m) + kl(y, m)) / 2, 0.0))
    return pd.DataFrame(out, index=a.index, columns=b.index)


def assign(cost: pd.DataFrame, allowed: pd.DataFrame) -> tuple[pd.Series, float]:
    """One-to-one assignment of rows to columns with minimum total cost (Hungarian).

    `allowed` (bool, same shape) forbids pairs. Returns (row -> column, total cost). Raises if no
    assignment exists without a forbidden pair."""
    c = cost.to_numpy(dtype=float).copy()
    c[~allowed.to_numpy()] = BIG
    r, k = linear_sum_assignment(c)
    if (c[r, k] >= BIG).any():
        raise ValueError("no complete assignment without forbidden pairs")
    return pd.Series(cost.columns[k], index=cost.index[r]), float(c[r, k].sum())


def assignment_margins(cost: pd.DataFrame, allowed: pd.DataFrame) -> pd.DataFrame:
    """For each row, the cost increase of the best *alternative* complete assignment that forbids
    the row's chosen pair. Large margin = the link is well separated; inf = no alternative exists."""
    chosen, total = assign(cost, allowed)
    rows = []
    for sample, patient in chosen.items():
        alt = allowed.copy()
        alt.loc[sample, patient] = False
        try:
            _, total_alt = assign(cost, alt)
            margin = total_alt - total
        except ValueError:
            margin = np.inf
        rows.append({"sample": sample, "assigned": patient, "distance": float(cost.loc[sample, patient]),
                     "margin": margin})
    return pd.DataFrame(rows).set_index("sample")


def group_proportions(counts: pd.DataFrame, mapping: pd.DataFrame, model: str) -> pd.DataFrame:
    """Sum label columns into comparable groups and renormalise.

    `counts`: samples x CellTypist labels. `mapping` columns: group, model, regex. Labels matching no
    row are dropped. Several rows may feed one group; a label may not match two groups."""
    m = mapping[mapping["model"] == model]
    out = {}
    used: dict[str, str] = {}
    for _, row in m.iterrows():
        hit = [c for c in counts.columns if pd.Series(c).str.contains(row["regex"], regex=True).iloc[0]]
        for c in hit:
            if c in used and used[c] != row["group"]:
                raise ValueError(f"label {c!r} matches groups {used[c]!r} and {row['group']!r}")
            used[c] = row["group"]
        out[row["group"]] = out.get(row["group"], 0) + counts[hit].sum(axis=1)
    return renormalise(pd.DataFrame(out))
