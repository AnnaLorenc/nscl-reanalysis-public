# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.1 Verify the received object against its specification
# Output: `results/01_data_description/object_check.md` (+ `object_check.tsv`),
# `data/raw/MANIFEST.tsv` (md5 of the inputs).

# %%
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from nsclc_pbmc.io import read_h5ad, update_manifest
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("01_object_check")
out = path(cfg["outputs"]["results_01"])
out.mkdir(parents=True, exist_ok=True)
checks: list[dict] = []


def check(item: str, expected: str, observed, status: str) -> None:
    """status: PASS (matches spec), DEVIATION (differs from spec; documented), INFO (descriptive)."""
    checks.append({"check": item, "expected": expected, "observed": str(observed), "status": status})
    log.info("%-10s %s: %s", status, item, observed)


# %% Checksums of the inputs -> data/raw/MANIFEST.tsv
raw = [path(cfg["inputs"][k]) for k in ("annotated", "ingested", "geo_tar")]
manifest = update_manifest(path(cfg["outputs"]["raw_manifest"]), raw, cfg["inputs"]["source"])
md5 = dict(zip(manifest["file"], manifest["md5"]))

# %% Load
a = read_h5ad(path(cfg["inputs"]["annotated"]))
log.info("%s", a)

# %% Shape, storage, names
check("n cells", f"{cfg['paper']['n_cells']:,} (paper)", f"{a.n_obs:,}",
      "PASS" if a.n_obs == cfg["paper"]["n_cells"] else "DEVIATION")
check("n genes", "-", f"{a.n_vars:,}", "INFO")
check("X storage", "sparse, cells x genes", f"{type(a.X).__name__}, {a.X.dtype}",
      "PASS" if sp.issparse(a.X) else "DEVIATION")
check("X density (fraction non-zero)", "-", f"{a.X.nnz / (a.n_obs * a.n_vars):.4f}", "INFO")
check("obs_names unique", "yes", a.obs_names.is_unique, "PASS" if a.obs_names.is_unique else "DEVIATION")
check("var_names unique", "yes", a.var_names.is_unique, "PASS" if a.var_names.is_unique else "DEVIATION")
vn = pd.Series(a.var_names)
n_ens = int(vn.str.match(r"^ENSG\d+").sum())
check("gene IDs", "symbols or Ensembl", f"symbols ({n_ens} Ensembl-like IDs)", "INFO")
# Seurat/make.unique-style duplicates: "<symbol>.<n>" where "<symbol>" also exists
base = vn.str.extract(r"^(.+)\.(\d+)$")[0]
dedup = vn[base.notna() & base.isin(set(vn))]
check("symbols de-duplicated with .N suffix (base symbol also present)", "-",
      f"{len(dedup)}: {', '.join(dedup.head(10))}", "INFO")

# %% Raw counts layer
C = a.layers["counts"]
nonint = float(np.mean(np.mod(C.data, 1) != 0))
check("layers['counts'] integer-valued", "raw integer counts", f"fraction non-integer = {nonint:.2e}; "
      f"min {C.data.min():g}, max {C.data.max():g}", "PASS" if nonint == 0 else "DEVIATION")
tot = np.asarray(C.sum(axis=1)).ravel()
ngenes = np.diff(C.tocsr().indptr)
check("nCount_RNA == row sums of counts", "equal", bool(np.array_equal(a.obs["nCount_RNA"].to_numpy(), tot)), "INFO")
check("nFeature_RNA == genes > 0 per cell", "equal",
      bool(np.array_equal(a.obs["nFeature_RNA"].to_numpy(), ngenes)), "INFO")
f = cfg["paper"]["filters"]
inside = (ngenes > f["min_genes"]) & (ngenes < f["max_genes"]) & (tot < f["max_umi"])
check("cells inside author filters (genes 200-5000, UMI < 20,000)", "all, if this is the post-QC matrix",
      f"{inside.mean():.4%}; UMI {tot.min():,.0f}-{tot.max():,.0f}; genes {ngenes.min()}-{ngenes.max()}",
      "PASS" if inside.all() else "DEVIATION")

# %% X reproduced from counts (normalise_total 1e4 + log1p) on a random subset
rng = np.random.default_rng(cfg["seed"])
idx = np.sort(rng.choice(a.n_obs, cfg["x_reproduce_n_cells"], replace=False))
sub = sc.AnnData(C[idx].astype(np.float64))
sc.pp.normalize_total(sub, target_sum=1e4)
sc.pp.log1p(sub)
diff = abs(sub.X - a.X[idx].astype(np.float64)).max()
check(f"X == log1p(normalise_total(counts, 1e4)) on {len(idx)} random cells", "equal (float32 rounding)",
      f"max abs diff = {diff:.2e}", "PASS" if diff < 1e-4 else "DEVIATION")
check("uns['log1p']", "-", dict(a.uns.get("log1p", {})), "INFO")

# %% Gene groups needed for QC in step 03
mt = vn[vn.str.match(r"^MT-")]
mt_alt = vn[vn.str.match(r"(?i)^(mt[._]|MTND|MTCO|MTATP|MTCYB|MTRNR)")]
ribo = vn[vn.str.match(r"^RP[SL]\d|^RPLP|^RPSA")]
hb = vn[vn.str.match(r"^HB[ABDEGMQZ]\d?$")]
check("mitochondrial genes (MT-)", "present", f"{len(mt)} MT- genes", "PASS" if len(mt) else "DEVIATION")
check("possible renamed mitochondrial genes", "-",
      f"{len(mt_alt)}: {', '.join(mt_alt)} (MTRNR2L* are nuclear MT-RNR2-like genes, not mtDNA)", "INFO")
check("ribosomal protein genes (RPS/RPL)", "present", f"{len(ribo)}", "PASS" if len(ribo) else "DEVIATION")
check("haemoglobin genes", "present", f"{len(hb)}: {', '.join(hb)}", "PASS" if len(hb) else "DEVIATION")

# %% Author UMAP
um = a.obsm["X_umap"]
check("author UMAP obsm['X_umap']", "present", f"shape {um.shape}; cells without coordinates: "
      f"{int(np.isnan(um).any(axis=1).sum())}", "PASS")
check("obs umap1/umap2 == obsm['X_umap']", "equal",
      bool(np.allclose(a.obs[["umap1", "umap2"]].to_numpy(), um)), "INFO")

# %% Annotated vs ingested object (same source data?)
ing = read_h5ad(path(cfg["inputs"]["ingested"]))
same_cells = bool((ing.obs_names == a.obs_names).all()) and bool((ing.var_names == a.var_names).all())
check("ingested vs annotated: same cells and genes, same order", "yes", same_cells, "PASS" if same_cells else "DEVIATION")
neq = (ing.X.astype(np.float32) != C.astype(np.float32)).nnz
check("ingested X == annotated layers['counts']", "equal", f"cells x genes differing: {neq}",
      "PASS" if neq == 0 else "DEVIATION")
del ing

# %% Write outputs
tab = pd.DataFrame(checks)
tab.to_csv(out / "object_check.tsv", sep="\t", index=False)
md = ["# 01 Object check: `annotated.h5ad` against its specification\n",
      f"Input md5: `{md5['annotated.h5ad']}` (annotated.h5ad), `{md5['ingested.h5ad']}` (ingested.h5ad).\n",
      "Status: **PASS** matches the specification; **DEVIATION** differs (see notes); **INFO** descriptive.\n",
      "| Check | Expected | Observed | Status |", "|---|---|---|---|"]
md += [f"| {r.check} | {r.expected} | {r.observed} | **{r.status}** |" for r in tab.itertuples()]
md += ["", f"Summary: {tab.status.value_counts().to_dict()}"]
(out / "object_check.md").write_text("\n".join(md) + "\n")
write_session_info(out, __file__ if "__file__" in dir() else "01_object_check.py",
                   inputs={str(p): md5[p.name] for p in raw},
                   outputs=[str(out / "object_check.md"), str(out / "object_check.tsv"),
                            cfg["outputs"]["raw_manifest"]])
log.info("done: %s", tab.status.value_counts().to_dict())
