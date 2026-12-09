"""Digitiser on the real Suppl. Fig. 1A image (docs/paper/suppfig1A_bars.png; not included, tests skipped without it)."""

import numpy as np
import pytest

from nsclc_pbmc.digitise import bar_proportions, find_bars, load_rgb
from nsclc_pbmc.utils import load_config, path

cfg = load_config()
if not path(cfg["suppfig1A"]["image"]).exists():
    pytest.skip("Suppl. Fig. 1A image not included in the repository", allow_module_level=True)
IMG = load_rgb(path(cfg["suppfig1A"]["image"]))
PAL = cfg["suppfig1A"]["palette"]


def test_finds_33_bars():
    bars, _ = find_bars(IMG)
    assert len(bars) == cfg["paper"]["n_patients"]


def test_proportions_sum_to_one_and_few_unclassified():
    df = bar_proportions(IMG, PAL, tol=cfg["suppfig1A"]["tol"])
    types = list(PAL)
    assert np.allclose(df[types].sum(axis=1), 1)
    assert df["unclassified_fraction"].max() < 0.05


def test_known_bars_by_eye():
    # checked by eye on the figure : patient26 RBC ~11 %, patient28 RBC ~9 %,
    # patient33 B cell ~19 %
    df = bar_proportions(IMG, PAL, tol=cfg["suppfig1A"]["tol"])
    assert 0.08 < df.loc[25, "RBC"] < 0.15
    assert 0.06 < df.loc[27, "RBC"] < 0.12
    assert 0.14 < df.loc[32, "B cell"] < 0.24
