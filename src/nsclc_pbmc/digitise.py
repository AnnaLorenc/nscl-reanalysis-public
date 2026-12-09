"""Read per-bar stacked proportions from a raster stacked-bar image (paper Suppl. Fig. 1A)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def load_rgb(path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def _coloured(img: np.ndarray) -> np.ndarray:
    """True for bar pixels: not white (background, separators) and not near-black (axes, ticks)."""
    white = img.min(axis=2) >= 245
    black = img.sum(axis=2) < 200
    return ~(white | black)


def find_bars(img: np.ndarray, *, min_fill: float = 0.5) -> tuple[list[tuple[int, int]], tuple[int, int]]:
    """Locate the bars. Returns ([(x_start, x_end_exclusive), ...] left to right, (y_top, y_bottom)).

    The vertical extent is the span of rows that are mostly bar colour; a bar is a run of columns
    that are mostly bar colour inside that span (white gaps between bars separate the runs)."""
    col = _coloured(img)
    rows = np.where(col.mean(axis=1) > 0.3)[0]
    y0, y1 = int(rows.min()), int(rows.max())
    fill = col[y0 : y1 + 1].mean(axis=0) > min_fill
    bars, start = [], None
    for x, on in enumerate(fill):
        if on and start is None:
            start = x
        if not on and start is not None:
            bars.append((start, x))
            start = None
    if start is not None:
        bars.append((start, len(fill)))
    return bars, (y0, y1)


def bar_proportions(
    img: np.ndarray, palette: dict[str, str], *, tol: float = 30.0, margin: float = 0.2,
    min_fill: float = 0.5,
) -> pd.DataFrame:
    """Per-bar proportion of each palette colour, from pixel counts in the middle of each bar.

    Pixels farther than `tol` (RGB distance) from every palette colour are ignored; their share is
    reported as `unclassified_fraction`. Each row of proportions sums to 1 over classified pixels."""
    bars, (y0, y1) = find_bars(img, min_fill=min_fill)
    names = list(palette)
    pal = np.array([hex_to_rgb(palette[n]) for n in names], dtype=float)
    rows = []
    for x0, x1 in bars:
        w = x1 - x0
        sub = img[y0 : y1 + 1, x0 + int(margin * w) : x1 - int(margin * w)].reshape(-1, 3).astype(float)
        keep = _coloured(sub.reshape(-1, 1, 3)).ravel()
        sub = sub[keep]
        d = np.linalg.norm(sub[:, None, :] - pal[None, :, :], axis=2)
        nearest, dist = d.argmin(axis=1), d.min(axis=1)
        ok = dist <= tol
        counts = np.bincount(nearest[ok], minlength=len(names)).astype(float)
        row = dict(zip(names, counts / counts.sum()))
        row["unclassified_fraction"] = 1 - ok.mean()
        rows.append(row)
    return pd.DataFrame(rows)
