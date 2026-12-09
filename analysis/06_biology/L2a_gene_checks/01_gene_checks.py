# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L2a: gene checks of the L1d hits
# Reads only L1 / L0 outputs (no refit). Contrast, levels, cell-count variants, cell types and models are discovered
# from the L1 output files (`src/nsclc_pbmc/l1_results.py`); roles come from config (`l2.hit_models`, default
# `pydeseq2.perm_models`; the contrast's groups from `contrasts.<discovered name>`).
# Per hit (padj < `pydeseq2.alpha` in a hit model) and cell type:
# 1. effect with 95 % CI (log2FC ± 1.96 lfcSE), shrunken log2FC, baseMean, V(D)J flag;
# 2. robustness: log2FC / padj / same sign in every model found, and in the other `min<n>` variants of the level;
# 3. single-patient influence (D-043): leave-one-patient-out log2FC (`pseudobulk.leave_one_out_lfc`, primary-model
#    samples, no refit) with the `l2.loo_flag` rule; DESeq2 Cook's columns copied from L1d when present;
# 4. nuisance flags from `l2.nuisance_sets` (flag -> config key path);
# 5. HGNC annotation (L0c snapshot) and clone-based names;
# 6. cell-type origin: mean CPM in every type of the level (contrast's patients, profiles >= min cells),
#    flag if another type has >= `l2.origin_ratio` x the hit type's;
# 7. within-type composition for hits in a coarse type: the gene in its fine types (hierarchy from L0b) and the
#    L1b propeller results of those fine types (all denominators found).
# Outputs per variant `<out>/<contrast>/<level>_min<n>/L2a_gene_checks/`: `gene_checks.tsv` (one row per hit x cell
# type), `within_type.tsv`, `gene_checks_summary.tsv`, `figures/top_hits.{png,pdf}`; `<out>/<contrast>/l2_inputs.tsv`.

# %%
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nsclc_pbmc.gene_checks import (
    cpm,
    hgnc_annotation,
    origin_table,
    resolve_gene_set,
    set_membership,
)
from nsclc_pbmc.l1_results import contrast_profiles, discover
from nsclc_pbmc.plotting import save
from nsclc_pbmc.pseudobulk import leave_one_out_lfc
from nsclc_pbmc.utils import get_logger, load_config, path, repo_root, write_session_info

cfg = load_config()
b = cfg["biology06"]
l2 = b["l2"]
log = get_logger("06_L2a_gene_checks")
ap = argparse.ArgumentParser()
ap.add_argument("--l1-dir", default=str(path(b["results_dir"]) / b["contrasts_run"][0]),
                help="folder with the <level>_min<n> variant folders of one contrast")
ap.add_argument("--pseudobulk-dir", default=str(path(b["pseudobulk_dir"])))
ap.add_argument("--out-dir", default=str(path(b["results_dir"])))
ap.add_argument("--layer-dirs", default=None, help="override l2.layer_dirs, e.g. L1d=R3_de,L1b=R2_composition")
ap.add_argument("--top-plot", type=int, default=12, help="hits shown in the per-patient figure per variant")
args = ap.parse_args()
layer_dirs = dict(kv.split("=") for kv in args.layer_dirs.split(",")) if args.layer_dirs else l2["layer_dirs"]
pb_dir = path(args.pseudobulk_dir)
alpha = b["pydeseq2"]["alpha"]

# %% Inputs (discovered) and roles (config)
inputs = discover(args.l1_dir, pb_dir, layer_dirs)
contrast = inputs["contrast"].iloc[0]
if contrast not in b["contrasts"]:
    raise KeyError(f"contrast {contrast!r} (from the L1 file names) is not defined in config contrasts")
spec = b["contrasts"][contrast]
num, den = spec["num"], spec["den"]
out_c = path(args.out_dir) / contrast
out_c.mkdir(parents=True, exist_ok=True)
inputs.to_csv(out_c / "l2_inputs.tsv", sep="\t", index=False)
de_in = inputs[inputs["kind"] == "de"]
models = sorted(de_in["model"].unique())
hit_models = l2["hit_models"] or b["pydeseq2"]["perm_models"]
missing = [m for m in hit_models if m not in models]
if missing:
    raise ValueError(f"hit models {missing} have no L1d tables; models found: {models}")
primary = hit_models[0]
excl = b["models"].get(primary, {}).get("exclude_samples", [])
log.info("contrast %s (%s vs %s); hit models %s; models found %s", contrast, num, den, hit_models, models)

sets = {name: resolve_gene_set(cfg, kp, repo_root()) for name, kp in l2["nuisance_sets"].items()}
hgnc = pd.read_csv(path(b["resources"]["files"]["gene_annotation"]), sep="\t", dtype=str,
                   usecols=["symbol", "name", "locus_type", "prev_symbol"])
hier = pd.read_csv(pb_dir / "celltype_hierarchy.tsv", sep="\t")


# %% Pseudobulk per level and cell-count threshold: samples of the contrast, CPM, mean CPM per type
_cache: dict = {}


def level_data(level: str, min_cells: int) -> tuple[dict, pd.DataFrame]:
    """{cell_type: (counts, group)} of retained profiles and mean CPM (genes x cell types) for one level."""
    if (level, min_cells) not in _cache:
        prof = {ct: (c, m["group"]) for ct, (c, m) in contrast_profiles(pb_dir, level, min_cells, spec, excl).items()}
        _cache[(level, min_cells)] = (prof, pd.DataFrame({ct: cpm(c).mean() for ct, (c, _) in prof.items()}))
    return _cache[(level, min_cells)]


def de_table(level: str, min_cells: int, ct: str, model: str) -> pd.DataFrame | None:
    r = de_in[(de_in["level"] == level) & (de_in["min_cells"] == min_cells) & (de_in["cell_type"] == ct)
              & (de_in["model"] == model)]
    return pd.read_csv(r["path"].iloc[0], sep="\t", index_col="gene") if len(r) else None


def l1b_tables(level: str, min_cells: int, model: str) -> pd.DataFrame:
    """Propeller results of one variant and model, all denominators found (column `denominator` from the file)."""
    r = inputs[(inputs["kind"] == "L1b") & (inputs["level"] == level) & (inputs["min_cells"] == min_cells)]
    if r.empty or not r["present"].iloc[0]:
        return pd.DataFrame()
    pre, suf = f"composition_propeller_{contrast}_", f"_{model}.tsv"
    frames = [pd.read_csv(f, sep="\t").assign(denominator=f.name[len(pre):-len(suf)])
              for f in sorted((path(r["path"].iloc[0]) / level).glob(f"{pre}*{suf}"))]
    return pd.concat(frames) if frames else pd.DataFrame()


# coarse level = the level with the largest share of its types among the hierarchy's coarse labels (levels share
# some names, e.g. a type can be both a coarse and a fine label); the other levels are fine
coarse_types = set(hier["coarse_type"])
share = {lev: len(set(t := pd.read_csv(pb_dir / lev / "index.tsv", sep="\t")["cell_type"]) & coarse_types) / len(t)
         for lev in de_in["level"].unique()}
coarse_level = max(share, key=share.get)
fine_level_of = {lev: "coarse" if lev == coarse_level else "fine" for lev in share}
fine_levels = [lev for lev, k in fine_level_of.items() if k == "fine"]
log.info("coarse level %s, fine level(s) %s (share of types that are coarse labels: %s)", coarse_level, fine_levels,
         {k: round(v, 2) for k, v in share.items()})

# %% One variant at a time
written, summary_all = [str(out_c / "l2_inputs.tsv")], []
for (level, mc), v in de_in.groupby(["level", "min_cells"]):
    out = out_c / f"{level}_min{mc}" / "L2a_gene_checks"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    prof, mean_cpm = level_data(level, mc)
    rows, within = [], []
    for ct in sorted(v["cell_type"].unique()):
        tabs = {m: de_table(level, mc, ct, m) for m in models}
        hit_in = {}
        for hm in hit_models:
            t = tabs[hm]
            for g in t.index[t["padj"] < alpha]:
                hit_in.setdefault(g, []).append(hm)
        if not hit_in:
            continue
        genes = pd.Index(sorted(hit_in))
        p = tabs[primary].reindex(genes)
        h = pd.DataFrame({"contrast": contrast, "level": level, "min_cells": mc, "cell_type": ct, "gene": genes,
                          "hit_in_models": [";".join(hit_in[g]) for g in genes], "model": primary,
                          "baseMean": p["baseMean"].to_numpy(), "log2FC": p["log2FC"].to_numpy(),
                          "lfcSE": p["lfcSE"].to_numpy(), "padj": p["padj"].to_numpy(),
                          "log2FC_shrunk": p["log2FC_shrunk"].to_numpy(), "flag_vdj": p["flag_vdj"].to_numpy()})
        h["ci_low"], h["ci_high"] = h["log2FC"] - 1.96 * h["lfcSE"], h["log2FC"] + 1.96 * h["lfcSE"]
        cook_cols = [c for c in ("cooks_replaced", "cooks_max", "cooks_max_patient", "cooks_pvalue_removed") if c in p]
        h["cooks_available"] = bool(cook_cols)
        for c in cook_cols:
            h[c] = p[c].to_numpy()
        # robustness across models (columns named from the files) and across min<n> variants of the level
        sign = np.sign(h["log2FC"].to_numpy())
        same, sig = np.zeros(len(h), int), np.zeros(len(h), int)
        for m in models:
            t = tabs[m].reindex(genes)
            h[f"log2FC__{m}"], h[f"padj__{m}"] = t["log2FC"].to_numpy(), t["padj"].to_numpy()
            same += (np.sign(t["log2FC"].to_numpy()) == sign)
            sig += (t["padj"].to_numpy() < alpha)
        h["n_models"], h["n_models_same_sign"], h["n_models_sig"] = len(models), same, sig
        for omc in sorted(set(de_in.loc[de_in["level"] == level, "min_cells"]) - {mc}):
            t = de_table(level, omc, ct, primary)
            t = t.reindex(genes) if t is not None else pd.DataFrame(index=genes, columns=["log2FC", "padj"])
            h[f"log2FC__min{omc}"], h[f"padj__min{omc}"] = t["log2FC"].to_numpy(), t["padj"].to_numpy()
        # single-patient influence (D-043), primary-model samples; size factors from all genes
        counts, group = prof[ct]
        loo = leave_one_out_lfc(counts, group, num, den).reindex(genes)
        for c in ("lfc_all", "loo_patient", "lfc_loo_patient", "loo_frac_kept", "loo_sign_flip"):
            h[c] = loo[c].to_numpy()
        lf = l2["loo_flag"]
        h["loo_flag"] = ((h["loo_sign_flip"].fillna(False).astype(bool) & lf["sign_flip"])
                         | (h["loo_frac_kept"] < lf["shrink_frac"]))
        # nuisance, annotation, origin
        h = h.join(set_membership(genes, sets).reset_index(drop=True))
        nuis_cols = [c for c in h.columns if c.startswith("nuis_")]
        h["nuisance_any"] = h[nuis_cols].any(axis=1) | h["flag_vdj"].astype(bool)
        h = h.join(hgnc_annotation(genes, hgnc).reset_index(drop=True))
        h = h.join(origin_table(mean_cpm, h, l2["origin_ratio"]))
        rows.append(h)
        # within-type composition: a coarse type's hits in its fine types (same min<n>)
        if fine_level_of[level] == "coarse":
            for flev in fine_levels:
                if not ((de_in["level"] == flev) & (de_in["min_cells"] == mc)).any():
                    continue
                fprof, _ = level_data(flev, mc)
                comp = l1b_tables(flev, mc, primary)
                for ft in hier.loc[hier["coarse_type"] == ct, "fine_type"]:
                    if ft not in fprof:
                        continue
                    fc, fg = fprof[ft]
                    fcpm = cpm(fc).reindex(columns=genes)
                    rec = {"fine_level": flev, "fine_type": ft, "n_" + num: int((fg == num).sum()),
                           "n_" + den: int((fg == den).sum())}
                    cr = comp[comp["cell_type"] == ft] if len(comp) else comp
                    for g in genes:
                        r = {**rec, "cell_type": ct, "gene": g,
                             f"mean_cpm_{num}": fcpm.loc[fg == num, g].mean(), f"mean_cpm_{den}": fcpm.loc[fg == den, g].mean()}
                        for _, c in cr.iterrows():
                            r[f"PropRatio__{c['denominator']}"], r[f"FDR__{c['denominator']}"] = c["PropRatio"], c["FDR"]
                        within.append(r)
    if not rows:
        log.info("%s_min%d: no hits", level, mc)
        continue
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(out / "gene_checks.tsv", sep="\t", index=False)
    written.append(str(out / "gene_checks.tsv"))
    if within:
        pd.DataFrame(within).to_csv(out / "within_type.tsv", sep="\t", index=False)
        written.append(str(out / "within_type.tsv"))
    summ = res.groupby("cell_type").agg(
        n_hits=("gene", "size"), n_up=("log2FC", lambda x: int((x > 0).sum())),
        n_down=("log2FC", lambda x: int((x < 0).sum())), n_loo_flag=("loo_flag", "sum"),
        n_nuisance=("nuisance_any", "sum"), n_origin_flag=("origin_flag", "sum"),
        n_clone_based=("clone_based", "sum"),
        n_all_models_same_sign=("n_models_same_sign", lambda x: int((x == len(models)).sum()))).reset_index()
    summ.insert(0, "min_cells", mc)
    summ.insert(0, "level", level)
    summ.insert(0, "contrast", contrast)
    summ.to_csv(out / "gene_checks_summary.tsv", sep="\t", index=False)
    written.append(str(out / "gene_checks_summary.tsv"))
    summary_all.append(summ)
    # per-patient plot of the top hits (primary padj): log2(CPM + 1) by group, one point per patient
    top = res.nsmallest(args.top_plot, "padj")
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(len(top) / ncol)), ncol, figsize=(3.2 * ncol, 2.8 * np.ceil(len(top) / ncol)),
                             squeeze=False)
    for ax, (_, r) in zip(axes.flat, top.iterrows()):
        c, g = prof[r["cell_type"]]
        y = np.log2(cpm(c)[r["gene"]] + 1)
        for i, grp in enumerate([den, num]):
            yy = y[g == grp]
            ax.scatter(np.full(len(yy), i) + np.random.default_rng(cfg["seed"]).uniform(-0.12, 0.12, len(yy)), yy,
                       s=14, alpha=0.8, color=f"C{i}")
            ax.hlines(yy.median(), i - 0.25, i + 0.25, color="k", lw=1)
        flags = [k for k, f in (("LOO", r["loo_flag"]), ("nuis", r["nuisance_any"]), ("origin", r["origin_flag"])) if f]
        ax.set_title(f"{r['gene']} · {r['cell_type']}\nlog2FC {r['log2FC']:.2f}, padj {r['padj']:.2g}"
                     + (f"\n[{', '.join(flags)}]" if flags else ""), fontsize=8)
        ax.set_xticks([0, 1], [f"{den} (n={int((g == den).sum())})", f"{num} (n={int((g == num).sum())})"], fontsize=7)
        ax.set_ylabel("log2(CPM + 1)", fontsize=7)
    for ax in list(axes.flat)[len(top):]:
        ax.axis("off")
    fig.suptitle(f"{contrast} · {level}_min{mc} · top hits ({primary}); one point per patient", fontsize=9)
    fig.tight_layout()
    written += save(fig, out / "figures" / "top_hits")
    plt.close(fig)
    log.info("%s_min%d: %d hits in %d cell types", level, mc, len(res), res["cell_type"].nunique())

if summary_all:
    log.info("summary:\n%s", pd.concat(summary_all).to_string(index=False))
write_session_info(out_c, __file__, dict(zip(inputs.loc[inputs["kind"] == "de", "path"],
                                             inputs.loc[inputs["kind"] == "de", "md5"])), written)
