"""Sex inference per sample from XIST and chrY gene expression (pseudobulk)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def sex_scores(counts, var_names, groups: pd.Series, *, xist: str, y_genes: list[str],
               cell_mask: np.ndarray | None = None, log2_margin: float = 2.0) -> pd.DataFrame:
    """Per-group XIST and chrY expression in counts per million, and a sex call.

    `counts`: raw counts, cells x genes (sparse or dense). `groups`: sample per cell. `cell_mask`:
    cells to use (e.g. non-myeloid, to limit ambient contamination); default all.
    score = log2((XIST_cpm + 1) / (chrY_cpm + 1)). XIST is the decisive call: female if score >=
    log2_margin, male if score <= -log2_margin, else 'ambiguous'. chrY genes missing from the data
    are ignored and listed in `y_genes_used`."""
    names = pd.Index(var_names)
    if xist not in names:
        raise ValueError(f"{xist} not in var_names")
    y_used = [g for g in y_genes if g in names]
    if not y_used:
        raise ValueError("none of the chrY genes is in var_names")
    X = counts.tocsr() if sp.issparse(counts) else sp.csr_matrix(counts)
    mask = np.ones(X.shape[0], bool) if cell_mask is None else np.asarray(cell_mask, bool)
    total = np.asarray(X.sum(axis=1)).ravel()
    x_i = names.get_loc(xist)
    y_i = [names.get_loc(g) for g in y_used]
    xc = np.asarray(X[:, x_i].todense()).ravel()
    yc = np.asarray(X[:, y_i].sum(axis=1)).ravel()
    g = pd.Series(np.asarray(groups), dtype="object")
    rows = []
    for s in pd.unique(g):
        sel = (g.to_numpy() == s) & mask
        n_tot = total[sel].sum()
        if sel.sum() == 0 or n_tot == 0:
            rows.append({"sample_id": s, "n_cells_used": int(sel.sum())})
            continue
        x_cpm, y_cpm = 1e6 * xc[sel].sum() / n_tot, 1e6 * yc[sel].sum() / n_tot
        score = np.log2((x_cpm + 1) / (y_cpm + 1))
        call = "female" if score >= log2_margin else "male" if score <= -log2_margin else "ambiguous"
        rows.append({"sample_id": s, "n_cells_used": int(sel.sum()), "xist_cpm": x_cpm, "chrY_cpm": y_cpm,
                     "log2_score": score, "sex_inferred": call, "y_genes_used": ";".join(y_used)})
    return pd.DataFrame(rows).set_index("sample_id")
