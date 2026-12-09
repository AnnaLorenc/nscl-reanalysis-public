# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 04.1 Per-cell flags (flags first, subset second)
# Decisions D-018 to D-026 (config `clean.flags`).
# One `qc_flag_<name>` column per decision, on all 222,144 cells, from the 03 outputs. `qc_remove` = any flag with
# `remove: true` (candidate multiplets, RBC, platelets); all other flags are kept for 06
# sensitivity analyses. Nothing is removed here: 05_build_objects applies `qc_remove`.
# Inputs: `data/interim/03_cell_qc.parquet`, `03_lineage_flags.parquet`, `03_embeddings.h5ad` (obs: clusters);
# raw counts (`ingested.h5ad`: chrY genes and XIST) and the 01 sex calls (`sex_calls.tsv`) for D-026.
# Outputs: `data/interim/04_cell_flags.parquet` (per cell) and in `results/04_cleaning/flags/`:
# flag_definitions.tsv, flag_counts_by_sample.tsv (n and % of the sample's cells; row `all`: % of all cells),
# heterotypic_clusters.tsv (D-018 rule per cluster), flag_overlap.tsv (cells per pair of flags).

# %%
import numpy as np
import pandas as pd

from nsclc_pbmc import qc
from nsclc_pbmc.clean import flag_counts, heterotypic_clusters
from nsclc_pbmc.io import md5sum, read_h5ad
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("01_flag_cells")
c, q = cfg["clean"], cfg["qc"]
out = path(c["results"]) / "flags"
out.mkdir(parents=True, exist_ok=True)
src = {"cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]),
       # NOTE: file name derived from the 03 cell-QC path, not from config; same in rule flag_cells (04_clean.smk)
       "lineage_flags": path(cfg["outputs"]["interim_03_cell_qc"]).with_name("03_lineage_flags.parquet"),
       "embeddings": path(cfg["outputs"]["interim_03_embeddings"]), "ingested": path(cfg["inputs"]["ingested"]),
       "sex": path(cfg["outputs"]["sex_calls"])}
p_flags = path(c["interim_cell_flags"])
written = []

# %% Load the 03 per-cell outputs (same cells, same order)
cells = pd.read_parquet(src["cell_qc"])
lin = pd.read_parquet(src["lineage_flags"])
emb = read_h5ad(src["embeddings"], backed=True).obs
for o in (lin, emb):
    if not (o.index == cells.index).all():
        raise ValueError("03 per-cell outputs have different cells or order")
for col in ("sample_id", "celltype_high", "celltype_low", "lineage"):
    cells[col] = cells[col].astype(str)
log.info("%d cells, %d samples", len(cells), cells["sample_id"].nunique())

# %% Flags
f = pd.DataFrame(index=cells.index)
# D-018: candidate multiplets, and clearly heterotypic clusters of the 03 unintegrated clustering
f["multiplet"] = lin["marker_conflict"].astype(bool)
mc = c["multiplet_cluster"]
het = heterotypic_clusters(emb[mc["clustering"]], f["multiplet"], cells["n_umi"],
                           min_frac=mc["min_frac_multiplets"], min_numi_ratio=mc["min_numi_ratio"])
f["multiplet_cluster"] = emb[mc["clustering"]].astype(str).isin(het.index[het["heterotypic"]]).to_numpy()
# D-019: RBC and platelets, by lineage of the Immune_All_High label
for name, lineage in c["remove_lineages"].items():
    f[name] = cells["lineage"] == lineage
# D-020: platelet-monocyte complexes
f["platelet_monocyte"] = cells["platelet_high"] & (cells["lineage"] == c["platelet_monocyte_lineage"])
# D-021: nUMI / nGenes tails, as flagged in 03 (sample x Immune_All_High)
f["low_quality_low"] = cells["mad_low_log1p_n_umi"] | cells["mad_low_log1p_n_genes"]
f["low_quality_high"] = cells["mad_high_log1p_n_umi"] | cells["mad_high_log1p_n_genes"]
# D-024: MALAT1 tails per sample x Immune_All_Low
m = qc.mad_flags(cells, ["sample_id", c["malat1_group"]], ["frac_malat1"], n_mad=q["mad_n"],
                 min_cells=q["mad_min_cells"])
f["malat1_high"], f["malat1_low"] = m["mad_high_frac_malat1"], m["mad_low_frac_malat1"]
# D-026: sex-discordant cells: >= min UMI of chrY genes in a female sample, or of XIST in a male sample
ing = read_h5ad(src["ingested"], backed=True)
if not (ing.obs_names == cells.index).all():
    raise ValueError("ingested.h5ad and 03 per-cell outputs have different cells or order")
y_genes = [g for g in cfg["sex"]["y_genes"] if g in ing.var_names]
# WARNING: if none of the chrY genes is in var_names, no cell of a female sample is flagged and the run does not
# stop; check the chrY genes listed in the log line below
cols = [ing.var_names.get_loc(g) for g in [*y_genes, cfg["sex"]["xist"]]]
sx_counts = ing.X[:, cols]
sx_counts = sx_counts.toarray() if hasattr(sx_counts, "toarray") else np.asarray(sx_counts)
sample_sex = cells["sample_id"].map(pd.read_csv(src["sex"], sep="\t", index_col=0)["sex_inferred"])
k = c["sex_discordant_min_umi"]   # UMI threshold (k is reused as a loop variable below)
f["sex_discordant"] = (((sample_sex == "female") & (sx_counts[:, :-1].sum(axis=1) >= k))
                       | ((sample_sex == "male") & (sx_counts[:, -1] >= k))).to_numpy()
log.info("sex_discordant: chrY genes %s; samples without a female/male call (not flagged): %s", y_genes,
         sorted(cells.loc[~sample_sex.isin(["female", "male"]), "sample_id"].unique()) or "none")

missing = set(c["flags"]) ^ set(f.columns)
if missing:
    raise ValueError(f"flags in config and code differ: {sorted(missing)}")
f = f[list(c["flags"])].astype(bool)
removing = [k for k, v in c["flags"].items() if v["remove"]]
out_cols = f.add_prefix("qc_flag_")
out_cols["qc_remove"] = f[removing].any(axis=1)
out_cols.to_parquet(p_flags)
written.append(str(p_flags))
log.info("qc_remove: %d cells (%.2f%% of all cells)", out_cols["qc_remove"].sum(), 100 * out_cols["qc_remove"].mean())

# %% Tables
defs = pd.DataFrame(c["flags"]).T.rename_axis("flag")
defs.insert(0, "column", "qc_flag_" + defs.index)
defs["n_cells"] = f.sum()
defs["pct_of_all_cells"] = (100 * f.mean()).round(3)
defs.to_csv(out / "flag_definitions.tsv", sep="\t")
cnt = flag_counts(out_cols[[*f.add_prefix("qc_flag_").columns, "qc_remove"]], cells["sample_id"])
cnt.round(3).to_csv(out / "flag_counts_by_sample.tsv", sep="\t", index_label="sample_id")
het.round(4).to_csv(out / "heterotypic_clusters.tsv", sep="\t")
ov = f.T.astype(int) @ f.astype(int)
ov.to_csv(out / "flag_overlap.tsv", sep="\t", index_label="flag")
written += [str(out / n) for n in ("flag_definitions.tsv", "flag_counts_by_sample.tsv", "heterotypic_clusters.tsv",
                                   "flag_overlap.tsv")]
log.info("heterotypic clusters: %s", ", ".join(het.index[het["heterotypic"]]) or "none")
log.info("\n%s", defs[["decision", "remove", "n_cells", "pct_of_all_cells"]].to_string())

write_session_info(out.parent, "01_flag_cells.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=written)
log.info("wrote %d files", len(written))
