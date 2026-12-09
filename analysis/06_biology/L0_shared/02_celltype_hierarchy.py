# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 shared: CellTypist fine -> coarse assignment (from the data)
# The two CellTypist models (`Immune_All_Low`, `Immune_All_High`) label cells independently, so a fine type is
# assigned to the coarse type that most of its cells carry (provisional). Used by the reports to
# show each coarse type next to its fine types.
# - Reads only the cell labels of the frozen `clean_vN.h5ad` (obs, backed mode); stops if its md5 differs from the
#   manifest (06 B0).
# Output: `<pseudobulk_dir>/celltype_hierarchy.tsv` (`results/06_biology/L0_shared/pseudobulk/`): fine type, coarse type, share of the fine type's
# cells carrying that coarse label, cells, second coarse type and its share; `split` = share below 0.8.

# %%
import pandas as pd

from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.utils import get_logger, load_config, path, write_session_info

cfg = load_config()
b = cfg["biology06"]
log = get_logger("06_02_celltype_hierarchy")
obj, manifest = path(b["freeze_object"]), path(b["freeze_manifest"])
out = path(b["pseudobulk_dir"])
out.mkdir(parents=True, exist_ok=True)
SPLIT = 0.8   # a fine type with less than this share of its cells in one coarse type is flagged

md5 = md5sum(obj)
man = pd.read_csv(manifest, sep="\t")
rec = man.loc[man["file"] == obj.name, "md5"]
if rec.empty or rec.iloc[0] != md5:
    raise ValueError(f"{obj.name}: md5 {md5} not in {manifest} (recorded: {list(rec)}). Not the frozen object.")

obs = read_h5ad(obj, backed=True).obs
tab = pd.crosstab(obs["celltypist_Immune_All_Low"].astype(str), obs["celltypist_Immune_All_High"].astype(str))
share = tab.div(tab.sum(axis=1), axis=0)
rows = []
for fine in tab.index:
    s = share.loc[fine].sort_values(ascending=False)
    rows.append({"fine_type": fine, "coarse_type": s.index[0], "share": round(float(s.iloc[0]), 3),
                 "n_cells": int(tab.loc[fine].sum()),
                 "second_coarse_type": s.index[1] if len(s) > 1 and s.iloc[1] > 0 else "",
                 "second_share": round(float(s.iloc[1]), 3) if len(s) > 1 else 0.0})
h = pd.DataFrame(rows)
h["split"] = h["share"] < SPLIT
h = h.sort_values(["coarse_type", "n_cells"], ascending=[True, False])
f = out / "celltype_hierarchy.tsv"
h.to_csv(f, sep="\t", index=False)
log.info("%d fine types assigned to %d coarse types; %d split (share < %.1f): %s", len(h), h["coarse_type"].nunique(),
         int(h["split"].sum()), SPLIT, list(h.loc[h["split"], "fine_type"]))
write_session_info(out, __file__, {str(obj): md5}, [str(f)])
