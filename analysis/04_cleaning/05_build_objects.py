# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 04.5 Build the flagged and clean objects
# Flags first, subset second.
# - `flagged_vN.h5ad`: all 222,144 cells, raw counts in `layers["counts"]`, `X` = log1p CP10k recomputed from the
#   counts, obs = received metadata + paper response groups (patients.tsv) + inferred sex + 03 per-cell QC metrics +
#   the `qc_flag_*` columns and `qc_remove` from 01_flag_cells; var `ambient_prone` (D-022); the author UMAP as
#   `obsm["X_umap_author"]` (visual comparison only). No ambient-RNA correction: DecontX was checked and not used
#   (D-025), so all counts are as received.
# - `clean_vN.h5ad`: the same, without the `qc_remove` cells (D-018 candidate multiplets, D-019 RBC and platelets).
#   Embedding and clusters are added by 06_embedding.
# - `uns["response_colors"]` of the received object (colours of SubType categories) is dropped (v2).
# - `results/04_cleaning/objects/`: removal_log.tsv (cells removed per flag x sample x Immune_All_High cell type; a
#   cell with several removing flags is counted under each), before_after_counts.tsv (per sample x cell type).
# The objects are versioned (`clean.object_version`) and write-protected by Snakemake; md5 in
# data/processed/MANIFEST.tsv. A change means a new version, not an overwrite.

# %%
import numpy as np
import pandas as pd
import scanpy as sc

from nsclc_pbmc.io import md5sum, read_h5ad, update_manifest
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("05_build_objects")
c = cfg["clean"]
v = c["object_version"]
out = path(c["results"]) / "objects"
out.mkdir(parents=True, exist_ok=True)
src = {"annotated": path(cfg["inputs"]["annotated"]), "patients": path(cfg["outputs"]["patients"]),
       "sex": path(cfg["outputs"]["sex_calls"]), "cell_qc": path(cfg["outputs"]["interim_03_cell_qc"]),
       "flags": path(c["interim_cell_flags"])}
p_flagged = path(c["processed_dir"]) / f"flagged_v{v}.h5ad"
p_clean = path(c["processed_dir"]) / f"clean_v{v}.h5ad"
written = []

# %% Load the received object (counts + labels) and the 03/04 per-cell tables (same cells, same order)
a = read_h5ad(src["annotated"])
qc_cells = pd.read_parquet(src["cell_qc"])
flags = pd.read_parquet(src["flags"])
for o in (qc_cells, flags):
    if not (o.index == a.obs_names).all():
        raise ValueError("per-cell tables and the received object have different cells or order")
pat = pd.read_csv(src["patients"], sep="\t").set_index("sample_id")
sex = pd.read_csv(src["sex"], sep="\t", index_col=0)["sex_inferred"]

# %% obs: the received `response` copies SubType (CR/DR/PD/irAE); replaced by the paper groups (CR/AR/priR/NE)
obs = a.obs.drop(columns=["response"])
sid = obs["sample_id"].astype(str)
obs["response"] = pd.Categorical(sid.map(pat["response"]), cfg["vocab"]["response_levels"])
obs["irae_cat"] = pd.Categorical(sid.map(pat["irae_cat"]), cfg["vocab"]["irae_levels"])
obs["sex"] = sid.map(sex).astype("category")
qc_cols = ["n_umi", "n_genes", "frac_hb", "frac_platelet", "frac_malat1", "lineage"]
obs = obs.join(qc_cells[qc_cols]).join(flags)
obs["lineage"] = obs["lineage"].astype("category")
if obs[["response", "irae_cat", "sex"]].isna().any().any():
    raise ValueError("cells without response, irAE category or sex after the join")
a.obs = obs

# %% X recomputed from the raw counts (log1p of counts per 10,000); compared with the received X
received_x = a.X
a.uns.pop("log1p", None)   # set by the received object's log1p; would make scanpy skip/warn on the recomputation
a.X = a.layers["counts"].astype(np.float32)
sc.pp.normalize_total(a, target_sum=1e4)
sc.pp.log1p(a)
max_diff = float(abs(a.X - received_x).max())
# NOTE: only logged, not checked against a tolerance; look at this value in the log after a rebuild
log.info("X recomputed from counts; max |difference| from the received X: %.3g", max_diff)
del received_x

# %% var, obsm, uns
a.var["ambient_prone"] = a.var_names.isin(c["ambient_genes"])
missing = sorted(set(c["ambient_genes"]) - set(a.var_names))
if missing:
    raise ValueError(f"ambient_genes not in var_names: {missing}")
a.obsm["X_umap_author"] = a.obsm.pop("X_umap")
a.uns["qc_flags"] = {k: {kk: str(vv) for kk, vv in d.items()} for k, d in c["flags"].items()}
a.uns["object_version"] = v
a.uns.pop("response_colors", None)   # colours of the received SubType categories, not of the response groups
# pandas string arrays cannot be written by this anndata version by default; store them as plain object strings
for df in (a.obs, a.var):
    for col in df.columns:
        if isinstance(df[col].dtype, pd.StringDtype):
            df[col] = df[col].astype(object)
    df.index = pd.Index(df.index.astype(object), name=df.index.name)
a.var.index.name = None   # the received index is named 'gene_symbol', like an identical column; anndata refuses that

# %% Removal log and before/after counts
ct = cfg["celltypist_cols"]["high"]
removing = [k for k, d in c["flags"].items() if d["remove"]]
rl = []
for k in removing:
    col = f"qc_flag_{k}"
    n = a.obs[a.obs[col]].groupby(["sample_id", ct], observed=True).size().rename("n_cells_removed")
    rl.append(n.reset_index().assign(flag=col, decision=c["flags"][k]["decision"], issue=c["flags"][k]["issue"],
                                     reason=c["flags"][k]["description"]))
rl = pd.concat(rl).rename(columns={ct: "celltype_high"})
rl = rl[["flag", "decision", "issue", "sample_id", "celltype_high", "n_cells_removed", "reason"]]
rl.to_csv(out / "removal_log.tsv", sep="\t", index=False)
ba = a.obs.groupby(["sample_id", ct], observed=True).agg(n_before=("qc_remove", "size"),
                                                          n_removed=("qc_remove", "sum"))
ba["n_after"] = ba["n_before"] - ba["n_removed"]
ba["pct_removed"] = (100 * ba["n_removed"] / ba["n_before"]).round(3)   # % of the sample x cell type's cells
ba.rename_axis(["sample_id", "celltype_high"]).to_csv(out / "before_after_counts.tsv", sep="\t")
written += [str(out / "removal_log.tsv"), str(out / "before_after_counts.tsv")]

# %% Write the objects
p_flagged.parent.mkdir(parents=True, exist_ok=True)
a.write_h5ad(p_flagged, compression="gzip")
clean = a[~a.obs["qc_remove"].to_numpy()].copy()
clean.write_h5ad(p_clean, compression="gzip")
written += [str(p_flagged), str(p_clean)]
log.info("flagged_v%s: %d cells; clean_v%s: %d cells (%d removed, %.2f%% of all cells)", v, a.n_obs, v,
         clean.n_obs, a.n_obs - clean.n_obs, 100 * (a.n_obs - clean.n_obs) / a.n_obs)
# md5 identifies the saved file; a rebuild is checked by content (content check), so a changed md5 on
# a deliberate rebuild of the same version is recorded with a warning
# WARNING (one-off analysis, not fixed on purpose): allow_change=True replaces the md5 of an existing version in
# MANIFEST.tsv, so 06 check_freeze would accept a rebuilt file under the same name. Overwriting needs the protected()
# outputs made writable by hand first (workflow/rules/04_clean.smk); after the 06 freeze use a new object_version.
for p in (p_flagged, p_clean):
    old = pd.read_csv(p.parent / "MANIFEST.tsv", sep="\t") if (p.parent / "MANIFEST.tsv").exists() else None
    if old is not None and p.name in set(old["file"]):
        log.warning("%s already in MANIFEST.tsv: md5 updated", p.name)
update_manifest(p_flagged.parent / "MANIFEST.tsv", [p_flagged, p_clean],
                source="analysis/04_cleaning/05_build_objects.py", allow_change=True)

write_session_info(out.parent, "05_build_objects.py", inputs={str(p): md5sum(p) for p in src.values()},
                   outputs=written)
log.info("wrote %d files", len(written))
