"""Loading objects, checksums and the data manifest."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import anndata as ad
import pandas as pd

MANIFEST_COLS = ["file", "md5", "size_bytes", "source", "date_added"]


def md5sum(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_h5ad(path: str | Path, backed: bool = False) -> ad.AnnData:
    """Read an .h5ad; backed=True keeps X on disk (fast metadata access, low memory)."""
    return ad.read_h5ad(path, backed="r" if backed else None)


def update_manifest(manifest: str | Path, files: list[Path], source: str,
                    allow_change: bool = False) -> pd.DataFrame:
    """Add rows (file name, md5, size) to a MANIFEST.tsv next to the data.

    A file already listed with a different md5 means the input changed: this raises an error
    unless allow_change=True (then the new md5 is recorded)."""
    manifest = Path(manifest)
    old = pd.read_csv(manifest, sep="\t") if manifest.exists() else pd.DataFrame(columns=MANIFEST_COLS)
    rows = []
    for f in files:
        f = Path(f)
        prev = old.loc[old["file"] == f.name]
        md5 = md5sum(f)
        if len(prev) and prev["md5"].iloc[0] != md5 and not allow_change:
            raise ValueError(f"{f.name}: md5 {md5} differs from {manifest} ({prev['md5'].iloc[0]}). "
                             "The input changed; check it, then rerun with allow_change=True.")
        rows.append({"file": f.name, "md5": md5, "size_bytes": f.stat().st_size,
                     "source": f"{source}/{f.name}",
                     "date_added": prev["date_added"].iloc[0] if len(prev) else date.today().isoformat()})
    new = pd.DataFrame(rows)
    out = pd.concat([old[~old["file"].isin(new["file"])], new]).sort_values("file")
    out.to_csv(manifest, sep="\t", index=False)
    return out
