import numpy as np
import pandas as pd

from nsclc_pbmc.annotate import sample_by_label


def test_sample_by_label_counts_and_proportions():
    obs = pd.DataFrame({"sample_id": ["a", "a", "a", "b", "b"], "lab": ["T", "T", "B", "B", "B"]})
    counts, props = sample_by_label(obs, "sample_id", "lab")
    assert counts.loc["a", "T"] == 2 and counts.loc["b", "T"] == 0
    assert counts.to_numpy().sum() == len(obs)
    assert np.allclose(props.sum(axis=1), 1)
    assert list(counts.columns)[0] == "B"  # most frequent label first
