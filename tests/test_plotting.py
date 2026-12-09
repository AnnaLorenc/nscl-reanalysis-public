import numpy as np
import pandas as pd

from nsclc_pbmc.plotting import sample_panels_vertical


def test_sample_panels_vertical_handles_empty_single_and_zero_samples():
    # s1: normal; s2: one cell; s3: no cells; s4: constant values; zeros with log=True are left out
    values = pd.Series([1.0, 10.0, 100.0, 0.0, 5.0, 3.0, 3.0])
    sample = pd.Series(["s1", "s1", "s1", "s1", "s2", "s4", "s4"])
    order = ["s1", "s2", "s3", "s4"]
    fig = sample_panels_vertical(
        [dict(kind="violin", values=values, sample=sample, xlabel="x", log=True),
         dict(kind="bar", values=pd.Series({"s1": 1.0, "s2": 2.0}), xlabel="y")],
        order, pd.Series({s: "#000000" for s in order}), title="t")
    assert len(fig.axes) == 2
    assert np.isfinite(fig.axes[0].get_xlim()).all()
