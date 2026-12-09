"""Annotation helpers (label tables)."""

from __future__ import annotations

import pandas as pd


def sample_by_label(obs: pd.DataFrame, sample_col: str, label_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells per sample x label (counts) and row-normalised proportions. Labels that occur in no cell
    of the sample are zero; every cell is counted once (rows sum to the sample's cell number)."""
    counts = pd.crosstab(obs[sample_col], obs[label_col])
    counts = counts[counts.sum().sort_values(ascending=False).index]
    return counts, counts.div(counts.sum(axis=1), axis=0)
