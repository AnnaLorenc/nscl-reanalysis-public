# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.8 Digitise Suppl. Fig. 1A (per-patient cell-type proportions of the paper)
# Input: `docs/paper/suppfig1A_bars.png` (embedded image of the stacked-bar chart, extracted from page 1 of the
# paper's supplementary file 3; not included in this repository, see `config/01_describe.yaml`). Without it the
# script stops and the digitised table already in git is kept. Bars are labelled patient1..patient33 in the figure;
# the assumption "patientN = paper PN" is tested in step 09, not here.
# Output: `data/metadata/suppfig1A_proportions.tsv` (one row per bar).

# %%
import pandas as pd

from nsclc_pbmc.digitise import bar_proportions, load_rgb
from nsclc_pbmc.io import md5sum
from nsclc_pbmc.utils import get_logger, load_config, path, write_session_info

cfg = load_config()
log = get_logger("08_digitise_suppfig1A")
img_path = path(cfg["suppfig1A"]["image"])
out = path(cfg["outputs"]["suppfig1A_proportions"])
out.parent.mkdir(parents=True, exist_ok=True)
if not img_path.exists():
    log.warning("%s not found: keeping the digitised table %s", img_path, out)
    raise SystemExit(0)

# %% Digitise
props = bar_proportions(load_rgb(img_path), cfg["suppfig1A"]["palette"], tol=cfg["suppfig1A"]["tol"])
n_expected = cfg["paper"]["n_patients"]
if len(props) != n_expected:
    raise ValueError(f"found {len(props)} bars, expected {n_expected}: check {img_path}")
props.insert(0, "figure_label", [f"patient{i + 1}" for i in range(len(props))])
props.insert(1, "paper_patient_id", [f"P{i + 1:02d}" for i in range(len(props))])
log.info("max unclassified pixel fraction: %.4f", props["unclassified_fraction"].max())

# %% Save
props.round(5).to_csv(out, sep="\t", index=False)
write_session_info(path(cfg["outputs"]["results_01"]), "08_digitise_suppfig1A.py",
                   inputs={str(img_path): md5sum(img_path)}, outputs=[str(out)])
log.info("wrote %s", out)
