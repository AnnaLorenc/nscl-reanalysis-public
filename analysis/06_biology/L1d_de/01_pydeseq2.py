# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L1d: pseudobulk gene expression differences (PyDESeq2, primary)
# - Contrast from config (`contrasts`, D-038): only its patients enter the model (e.g. resp_vs_priR: CR + AR vs
#   priR, 28 patients); column `group` = contrast group. Profiles with at least `min_cells_profile` cells; a cell type
#   is tested only with >= `min_patients_per_arm` profiles in each group. Cell types in `pydeseq2.skip_cell_types`
#   (per level, D-051) are not tested (status "not run").
# - Genes: edgeR filterByExpr rule, once per cell type on the primary profile set; the same genes for every model.
# - Model `~ [covariates +] group` (two levels), Wald test num vs den, apeGLM-shrunk log2FC for effect sizes.
#   log2FC > 0 = higher in num. padj = PyDESeq2's BH (with independent filtering) within cell type x model.
# - Models: config `models_run` (definitions in `models`; now primary and + ex vivo activation score as a check,
#   D-049). Defined sensitivity models: + irAE any, without DR_KYG, + ex vivo activation score (D-027, D-042),
#   irAE + ex vivo activation (D-036, D-040). No sex model (one woman in resp_vs_priR).
# - Per gene, DESeq2's Cook's-distance outlier handling (D-043): `cooks_replaced`, `cooks_max`, `cooks_max_patient`,
#   `cooks_pvalue_removed` (input of the L2a single-patient check).
# - Checks: p-value histograms, library size vs cells per profile by group, per-patient plots of the top genes,
#   group-label permutation among patients for `perm_models`: number of false hits, and the Wald statistic of every
#   gene per permutation (`de_permutation_stats_<slug>_<model>.parquet`, input of L2b). The permuted labels are drawn
#   first (from the seed) and saved (`de_permutation_labels_<slug>_<model>.tsv`, permutation x patient); the fits then
#   run in parallel (`--perm-workers`, one core each), so the results do not depend on the number of workers.
# Usage: `python 01_pydeseq2.py [--contrast resp_vs_priR] [--level Immune_All_Low] [--min-cells 50]
#         [--models primary plus_ex_vivo] [--n-perm 0] [--perm-workers 8] [--permutations-only]` (defaults from
#         config: first of `contrasts_run` and `levels`, `min_cells_profile`, `models_run`, n_perm, perm_workers).
# --permutations-only: only the permutations, written to de_permutation_pydeseq2.tsv and the parquet files;
#   the model results of an earlier run are left as they are.
# Inputs: `<pseudobulk_dir>/<level>/` (layout: `src/nsclc_pbmc/pseudobulk.py`).
# Outputs: `<results_dir>/<contrast>/<level>_min<min_cells>/L1d_de/` (one folder per contrast and variant).

# %%
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy.stats import mannwhitneyu

from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import save
from nsclc_pbmc.pseudobulk import (
    contrast_groups,
    filter_by_expr,
    gene_flags,
    list_celltypes,
    permute_within,
    read_profile,
    select_profiles,
)
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
b = cfg["biology06"]
seed = cfg["seed"]
set_seed(seed)
rng = np.random.default_rng(seed)
log = get_logger("06_L1d_pydeseq2")
pd_cfg = b["pydeseq2"]
ap = argparse.ArgumentParser()
ap.add_argument("--contrast", default=b["contrasts_run"][0])
ap.add_argument("--models", nargs="+", default=list(b["models_run"]))
ap.add_argument("--n-perm", type=int, default=pd_cfg["n_perm"])
ap.add_argument("--perm-models", nargs="+", default=pd_cfg["perm_models"])
ap.add_argument("--perm-workers", type=int, default=pd_cfg["perm_workers"])
ap.add_argument("--level", default=b["levels"][0])
ap.add_argument("--min-cells", type=int, default=b["min_cells_profile"])
ap.add_argument("--permutations-only", action="store_true")
args, _ = ap.parse_known_args()
level, min_cells, contrast = args.level, args.min_cells, args.contrast

spec_c = b["contrasts"][contrast]
num, den = spec_c["num"], spec_c["den"]
groups = [den, num]   # den first = reference level
alpha = pd_cfg["alpha"]
pb_dir = path(b["pseudobulk_dir"])
out = path(b["results_dir"]) / contrast / f"{level}_min{min_cells}" / "L1d_de"
(out / "figures").mkdir(parents=True, exist_ok=True)
flag_patterns = [p for s in b["flag_gene_sets"] for p in cfg["hvg_exclude_sets"][s].get("patterns", [])]
colours = cfg["colours"]["response"]
inference = DefaultInference(n_cpus=pd_cfg["n_cpus"])
inputs, written = {}, []


def fit(counts: pd.DataFrame, meta: pd.DataFrame, covariates: list[str], shrink: bool, inference=inference):
    """PyDESeq2 fit and Wald test num vs den. Returns (results, design, dds)."""
    md = meta[["group"]].copy()
    md["group"] = pd.Categorical(md["group"], categories=groups)
    # a covariate that is constant or has missing values is dropped (shown in the `design` column of the summary)
    covs = [c for c in covariates if meta[c].notna().all() and meta[c].nunique() > 1]
    for c in covs:   # categorical as text; continuous (artefact scores) centred and scaled
        x = meta[c]
        md[c] = (x - x.mean()) / x.std() if pd.api.types.is_numeric_dtype(x) else x.astype(str)
    design = "~ " + " + ".join([*covs, "group"])
    dds = DeseqDataSet(counts=counts, metadata=md, design=design, refit_cooks=True, inference=inference, quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["group", num, den], alpha=alpha, inference=inference, quiet=True)
    ds.summary()
    res = ds.results_df.rename(columns={"log2FoldChange": "log2FC"}).copy()
    if shrink:
        ds.lfc_shrink(coeff=f"group[T.{num}]")
        res["log2FC_shrunk"] = ds.results_df["log2FoldChange"]
    # DESeq2's own single-patient outlier handling (Cook's distance, D-043), saved for L2a: count replaced and gene
    # refitted (groups with >= min_replicates samples); largest Cook's value and its patient (before replacement);
    # p-value set to NA for a remaining outlier.
    cooks = pd.DataFrame(dds.layers["cooks"], index=dds.obs_names, columns=dds.var_names)
    res["cooks_replaced"] = dds.var["replaced"].reindex(res.index).astype(bool).to_numpy()
    res["cooks_max"] = cooks.max(axis=0).reindex(res.index).to_numpy()
    top = cooks.fillna(-np.inf).idxmax(axis=0).where(cooks.notna().any(axis=0))   # NA for genes without Cook's
    res["cooks_max_patient"] = top.reindex(res.index).to_numpy()
    outlier = pd.Series(np.asarray(dds.cooks_outlier()), index=dds.var_names)
    res["cooks_pvalue_removed"] = outlier.reindex(res.index).astype(bool).to_numpy()
    return res, design, dds


def perm_fit(counts: pd.DataFrame, meta: pd.DataFrame, labels: np.ndarray, covariates: list[str]) -> dict:
    """One permutation (runs in a worker process, one core): fit with the given group labels.
    Returns the per-gene Wald statistics and the hit counts, or the error."""
    mp = meta.copy()
    mp["group"] = labels
    try:
        r, _, _ = fit(counts, mp, covariates, shrink=False, inference=DefaultInference(n_cpus=1))
    except Exception as e:
        return {"error": str(e)}
    return {"stat": r["stat"].astype("float32"), "n_padj_lt_alpha": int((r.padj < alpha).sum()),
            "n_p_lt_0.01": int((r.pvalue < 0.01).sum())}


# %%
summary, perm_rows, libsize_rows = [], [], []
lev_out = out / level
lev_out.mkdir(parents=True, exist_ok=True)
cts = list_celltypes(pb_dir, level)
skip = list(pd_cfg.get("skip_cell_types", {}).get(level, []))   # not tested in L1d (D-051)
if unknown := set(skip) - set(cts["cell_type"]):
    raise ValueError(f"pydeseq2.skip_cell_types: not cell types of {level}: {sorted(unknown)}")
primary_fits = {}
for ct, slug in zip(cts["cell_type"], cts["slug"]):
    for f in (f"{slug}_counts.tsv", f"{slug}_meta.tsv"):
        inputs[str(pb_dir / level / f)] = md5sum(pb_dir / level / f)
    counts, meta = read_profile(pb_dir, level, slug)
    meta["group"] = contrast_groups(meta["response"], spec_c)
    prim = select_profiles(meta, groups, min_cells, column="group")
    n_arm = meta.loc[prim, "group"].value_counts()
    base = {"contrast": contrast, "level": level, "cell_type": ct, **{f"n_{g}": int(n_arm.get(g, 0)) for g in groups}}
    if ct in skip:
        summary.append({**base, "model": "all", "status": "not run: pydeseq2.skip_cell_types (D-051)"})
        log.info("%s %s: not run (pydeseq2.skip_cell_types)", level, ct)
        continue
    if min(n_arm.get(num, 0), n_arm.get(den, 0)) < b["min_patients_per_arm"]:
        summary.append({**base, "model": "all", "status": "not tested: too few patients per arm"})
        log.info("%s %s: not tested (%s)", level, ct, dict(n_arm))
        continue
    # library size vs cells per profile, by group (06 L1d); a difference by group is a sensitivity covariate
    lib = counts.loc[prim].sum(axis=1)
    m = meta.loc[prim]
    libsize_rows.append({"contrast": contrast, "level": level, "cell_type": ct,
                         **{f"median_lib_{g}": float(lib[m.group == g].median()) for g in groups},
                         **{f"median_cells_{g}": float(m.n_cells[m.group == g].median()) for g in groups},
                         "p_lib_num_vs_den": mannwhitneyu(lib[m.group == num], lib[m.group == den]).pvalue,
                         "spearman_lib_vs_cells": lib.corr(m.n_cells, method="spearman")})
    keep = filter_by_expr(counts.loc[prim], meta.loc[prim, "group"], **b["gene_filter"])
    genes = keep.index[keep]
    flags = gene_flags(genes, flag_patterns)
    if not args.permutations_only:
        p = lev_out / f"genes_kept_{slug}.tsv"
        pd.Series(genes, name="gene").to_csv(p, sep="\t", index=False)
        written.append(str(p))
    for model in ([] if args.permutations_only else args.models):
        spec = b["models"][model]
        idx = select_profiles(meta, groups, min_cells, spec["exclude_samples"], column="group")
        row = {**base, "model": model, "n_genes": len(genes),
               **{f"n_{g}": int((meta.loc[idx, "group"] == g).sum()) for g in groups}}
        try:
            res, design, dds = fit(counts.loc[idx, genes], meta.loc[idx], spec["covariates"], pd_cfg["shrink"])
        except Exception as e:  # e.g. a covariate confounded with the contrast
            summary.append({**row, "status": f"failed: {e}"})
            log.warning("%s %s %s failed: %s", level, ct, model, e)
            continue
        res["flag_vdj"] = flags.reindex(res.index).to_numpy()
        p = lev_out / f"de_pydeseq2_{slug}_{contrast}_{model}.tsv"
        res.rename_axis("gene").to_csv(p, sep="\t")
        written.append(str(p))
        sig = res["padj"] < alpha
        summary.append({**row, "design": design, "status": "ok", "n_padj_lt_alpha": int(sig.sum()),
                        "n_up": int((sig & (res.log2FC > 0)).sum()), "n_down": int((sig & (res.log2FC < 0)).sum())})
        if model == "primary":
            primary_fits[ct] = (res, dds, meta.loc[idx, "response"].astype(str))
        log.info("%s %s %s: %d genes, %d at padj < %s", level, ct, model, len(genes), sig.sum(), alpha)

    # group-label permutation among patients: false hits at these group sizes, and per-gene Wald statistics (L2b)
    for model in (args.perm_models if args.n_perm > 0 else []):
        spec = b["models"][model]
        idx = select_profiles(meta, groups, min_cells, spec["exclude_samples"], column="group")
        # all permuted labels first (sequential draws from the seeded generator), saved, then fitted in parallel
        labels = pd.DataFrame([permute_within(meta.loc[idx, "group"], rng) for _ in range(args.n_perm)])
        labels.index.name = "perm"
        p = lev_out / f"de_permutation_labels_{slug}_{model}.tsv"
        labels.to_csv(p, sep="\t")
        written.append(str(p))
        log.info("%s %s %s: %d permutations, %d workers", level, ct, model, args.n_perm, args.perm_workers)
        results = Parallel(n_jobs=args.perm_workers)(
            delayed(perm_fit)(counts.loc[idx, genes], meta.loc[idx], labels.loc[i].to_numpy(), spec["covariates"])
            for i in range(args.n_perm))
        stats = {}
        for i, r in enumerate(results):
            row = {"contrast": contrast, "level": level, "cell_type": ct, "model": model, "perm": i}
            if "error" in r:
                perm_rows.append({**row, "error": r["error"]})
                continue
            stats[i] = r["stat"]
            perm_rows.append({**row, "n_padj_lt_alpha": r["n_padj_lt_alpha"], "n_p_lt_0.01": r["n_p_lt_0.01"]})
        log.info("%s %s %s: %d of %d permutations fitted", level, ct, model, len(stats), args.n_perm)
        if stats:
            p = lev_out / f"de_permutation_stats_{slug}_{model}.parquet"
            pd.DataFrame(stats).T.rename_axis("perm").to_parquet(p)   # permutation x gene
            written.append(str(p))

# %% figures for the primary model: p-value histograms, volcano, per-patient top genes
if primary_fits:
    n = len(primary_fits)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 6), squeeze=False)
    for j, (ct, (res, _, _)) in enumerate(primary_fits.items()):
        axes[0, j].hist(res["pvalue"].dropna(), bins=40, color="grey")
        axes[0, j].set(title=ct, xlabel="p-value", ylabel="genes" if j == 0 else None)
        lfc = res["log2FC_shrunk"] if "log2FC_shrunk" in res else res["log2FC"]
        sig = (res["padj"] < alpha).to_numpy()
        axes[1, j].scatter(lfc, -np.log10(res["pvalue"]), s=3, c=np.where(sig, "#D6181E", "#BBBBBB"),
                           rasterized=True)
        axes[1, j].set(xlabel=f"log2FC {num}/{den} (shrunk)", ylabel="-log10 p" if j == 0 else None)
    fig.suptitle(f"{level}: PyDESeq2 {num} vs {den}, primary model; red = padj < {alpha}; unit = patient")
    written += save(fig, out / "figures" / f"pvalues_volcano_{level}")

    top_n = 6
    fig, axes = plt.subplots(n, top_n, figsize=(2.2 * top_n, 2.4 * n), squeeze=False)
    for i, (ct, (res, dds, resp)) in enumerate(primary_fits.items()):
        normed = pd.DataFrame(dds.layers["normed_counts"], index=dds.obs_names, columns=dds.var_names)
        grp = dds.obs["group"].astype(str)
        for j, g in enumerate(res.sort_values("pvalue").index[:top_n]):
            ax = axes[i, j]
            for k, gr in enumerate(groups):   # x = contrast group, colour = response label (e.g. CR, AR within resp)
                ids = grp.index[grp == gr]
                y = np.log2(normed.loc[ids, g] + 1)
                ax.scatter(np.full(len(y), k) + rng.uniform(-0.15, 0.15, len(y)), y, s=12,
                           c=[colours[r] for r in resp.loc[ids]])
            ax.set_xticks(range(len(groups)), groups, fontsize=7)
            ax.set_title(f"{ct}: {g}\npadj {res.loc[g, 'padj']:.2g}", fontsize=7)
    fig.suptitle(f"{level}: top genes by p, log2(normalised count + 1); one point = one patient, colour = response")
    written += save(fig, out / "figures" / f"top_genes_per_patient_{level}")

# %%
tables = [("de_permutation_pydeseq2.tsv", perm_rows)]
if not args.permutations_only:   # a permutations-only run leaves the model results of the earlier run untouched
    tables += [("de_summary_pydeseq2.tsv", summary), ("library_size_check.tsv", libsize_rows)]
for name, rows in tables:
    if rows:
        p = out / name
        pd.DataFrame(rows).convert_dtypes().to_csv(p, sep="\t", index=False)   # counts stay integers next to NaN
        written.append(str(p))
write_session_info(out, __file__.replace(".py", "_permutations.py") if args.permutations_only else __file__,
                   inputs, written)
log.info("wrote %d files to %s", len(written), out)
