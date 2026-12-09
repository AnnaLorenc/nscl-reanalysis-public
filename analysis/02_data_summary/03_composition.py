# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 02.3 Composition by response and irAE; composition outliers
# Descriptive only (one point = one patient), no tests.
# Paper side: a RECONSTRUCTION, not read from Fig. 1D / Suppl. Fig. S7A: per-patient author-type proportions from our
# pixel reading of the Suppl. Fig. 1A bars (step 01, 08_digitise_suppfig1A.py), grouped by our Fig. 1B transcription.
# Our side: CellTypist `Immune_All_Low` counts summed into the same groups with the PROVISIONAL paper-comparison mapping
# (`data/metadata/paper_comparison_celltype_mapping.tsv`; MAIT and gamma-delta T in CD8 to match the author types, here only);
# author type "low" has no counterpart and is dropped.
# Outliers: robust z of each `Immune_All_High` proportion (rare labels pooled as "other").
# Outputs in `results/02_data_summary/`: proportions_groups_data.tsv, proportions_groups_paper.tsv,
# composition_outliers.tsv, figures/composition_by_response.{png,pdf}, figures/composition_by_irae.{png,pdf}.

# %%
import pandas as pd

from nsclc_pbmc import summary as sm
from nsclc_pbmc.composition import group_proportions
from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import composition_strips, save
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("03_composition")
sc = cfg["summary"]
out = path(cfg["outputs"]["results_02"])
(out / "figures").mkdir(parents=True, exist_ok=True)
src = {"counts_high": path(sc["counts_tables"]["high"]), "counts_low": path(sc["counts_tables"]["low"]),
       "patients": path(cfg["outputs"]["patients"]), "patients_paper": path(cfg["inputs"]["patients_paper"]),
       "bars": path(cfg["outputs"]["suppfig1A_proportions"]), "mapping": path(sc["paper_comparison_mapping"])}
written = []

pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
paper = pd.read_csv(src["patients_paper"], sep="\t").set_index("paper_patient_id")
mapping = pd.read_csv(src["mapping"], sep="\t")
groups_order = list(mapping.drop_duplicates("group")["group"])

# %% Comparable groups: data (CellTypist Low via mapping) and paper (author types via mapping)
data_g = group_proportions(pd.read_csv(src["counts_low"], sep="\t", index_col=0), mapping, "low")[groups_order]
paper_g = sm.paper_group_proportions(pd.read_csv(src["bars"], sep="\t").set_index("paper_patient_id"),
                                     mapping)[groups_order]
for df, name in [(data_g, "proportions_groups_data.tsv"), (paper_g, "proportions_groups_paper.tsv")]:
    df.round(5).to_csv(out / name, sep="\t")
    written.append(str(out / name))

# %% Figures: paper (Suppl. Fig. 1A bars by Fig. 1B groups) above data (CellTypist), by response and by irAE
for outcome, col, levels, colours in [
        ("response", "response", cfg["vocab"]["response_levels"], cfg["colours"]["response"]),
        ("irae", "irae_cat", cfg["vocab"]["irae_levels"], cfg["colours"]["irae"])]:
    fig = composition_strips(
        [(f"Paper, RECONSTRUCTED: pixel reading of Suppl. Fig. 1A bars (author types), grouped by Fig. 1B {col} "
          f"(not read from {'Fig. 1D' if outcome == 'response' else 'Suppl. Fig. S7A'})", paper_g, paper[col]),
         (f"Data: CellTypist Immune_All_Low in the same groups (PROVISIONAL mapping), by {col}", data_g, pat[col])],
        levels, colours, seed=cfg["seed"])
    written += save(fig, out / "figures" / f"composition_by_{outcome}")

# %% Composition outliers (Immune_All_High proportions, rare labels pooled)
high = pd.read_csv(src["counts_high"], sep="\t", index_col=0)
props = high.div(high.sum(axis=1), axis=0)
rare = props.columns[(high.sum() / high.to_numpy().sum()) < sc["composition_min_frac"]]
props = props.drop(columns=rare).assign(other=props[rare].sum(axis=1))
outl = sm.composition_outliers(props, sc["composition_z"]).merge(
    pat[["response", "irae_cat"]].reset_index(), on="sample_id", how="left")
outl.round(4).to_csv(out / "composition_outliers.tsv", sep="\t", index=False)
written.append(str(out / "composition_outliers.tsv"))
log.info("composition outliers (|robust z| > %s): %d sample x cell type pairs, %d samples\n%s",
         sc["composition_z"], len(outl), outl["sample_id"].nunique(), outl.head(20))

write_session_info(out, "03_composition.py", inputs={str(f): md5sum(f) for f in src.values()}, outputs=written)
