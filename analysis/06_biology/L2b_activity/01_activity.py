# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L2b: pathway and TF activity (decoupler 2.2.0; D-050)
# Reads only L1 / L0 outputs. Names (contrast, levels, variants, cell types, models) come from the L1 files; roles
# from config. Per variant x cell type x model (hit models + `models_run` + the artefact-adjusted model `l2.artefact_check.model`
# or `--artefact-model` + `l2.irae_model`, those found in the files; `--levels` / `--min-cells` restrict the variants):
# 1. input: the PyDESeq2 Wald `stat` of all tested genes; data gene names translated to current HGNC symbols where
#    L0c links them to exactly one resource target; per-permutation statistics (L1d parquet) if present;
# 2. ULM for PROGENy (top `progeny_top` by padj), CollecTRI, Hallmark, GO BP (sets with `set_size` tested genes);
#    resource sets matching a nuisance set (`nuisance_match_jaccard`) are not scored. Raw ULM p computed here
#    (decoupler 2.2.0 returns BH-adjusted p);
# 3. null: with permutations, z = (obs - null mean) / null SD and empirical p; resources in `z_rank_resources` are
#    reported as the top `z_top` per direction by |z| (no p-values, exploratory); the others by BH on the empirical p
#    within resource x cell type x model. Without permutations: parametric p in `*_parametric` columns only,
#    ranking by the ULM t, `null_available` False ("not interpretable");
# 4. GSEA (decoupler, its own gene permutations) as the second method: Hallmark all sets, GO BP the reported sets;
# 5. drivers of reported sets (top `driver_top`) and leading genes (all targets pushing the score with |stat| >=
#    `theme.lead_min_abs_stat`, for the L2d themes); nuisance-driven sets rescored without nuisance genes; GO BP grouped;
# 6. per-patient check of reported sets: ULM per patient (log2 CPM + 1, centred per gene), Mann-Whitney between
#    the groups, direction agreement, Spearman with `artefact_*` columns and `irae_column` (plain and within groups);
#    per-patient scores of the primary model saved (`activity_patient_scores.tsv`, for the L2d artefact plots);
# 7. calibration diagnostic (with permutations only).
# Outputs `<out>/<contrast>/<level>_min<n>/L2b_activity/`: `activity_<resource>.tsv`, `activity_drivers.tsv`,
# `activity_patient_level.tsv`, `calibration.tsv`, `translation.tsv`, `excluded_sets.tsv`.

# %%
import argparse

import decoupler as dc
import numpy as np
import pandas as pd
from scipy import stats

from nsclc_pbmc.activity import (
    bh,
    calibration,
    drivers,
    group_by_overlap,
    leading_genes,
    nuisance_matches,
    null_stats,
    prepare_net,
    spearman_within,
    top_by_abs,
    translate,
    translation_map,
    ulm_raw,
)
from nsclc_pbmc.gene_checks import cpm, resolve_gene_set, set_membership
from nsclc_pbmc.l1_results import contrast_profiles, discover
from nsclc_pbmc.utils import get_logger, load_config, path, repo_root, write_session_info

cfg = load_config()
b = cfg["biology06"]
l2 = b["l2"]
log = get_logger("06_L2b_activity")
ap = argparse.ArgumentParser()
ap.add_argument("--l1-dir", default=str(path(b["results_dir"]) / b["contrasts_run"][0]))
ap.add_argument("--pseudobulk-dir", default=str(path(b["pseudobulk_dir"])))
ap.add_argument("--out-dir", default=str(path(b["results_dir"])))
ap.add_argument("--layer-dirs", default=None, help="override l2.layer_dirs, e.g. L1d=R3_de,L1b=R2_composition")
ap.add_argument("--gene-check", default=str(path(b["results_dir"]) / "L0_shared" / "resources" / "resource_gene_check_missing.tsv"))
ap.add_argument("--artefact-model", default=l2["artefact_check"]["model"], help="artefact-adjusted model, also scored")
ap.add_argument("--levels", default=None, help="comma-separated levels to run (default: all found)")
ap.add_argument("--min-cells", default=None, help="comma-separated min cells to run (default: all found)")
args = ap.parse_args()
layer_dirs = dict(kv.split("=") for kv in args.layer_dirs.split(",")) if args.layer_dirs else l2["layer_dirs"]
pb_dir, alpha, size = path(args.pseudobulk_dir), l2["alpha"], tuple(l2["set_size"])

# %% Inputs and roles
inputs = discover(args.l1_dir, pb_dir, layer_dirs)
contrast = inputs["contrast"].iloc[0]
spec = b["contrasts"][contrast]
num, den = spec["num"], spec["den"]
de_in = inputs[inputs["kind"] == "de"]
found = sorted(de_in["model"].unique())
hit_models = l2["hit_models"] or b["pydeseq2"]["perm_models"]
models = [m for m in dict.fromkeys([*hit_models, *b.get("models_run", []), args.artefact_model, l2["irae_model"]])
          if m in found]
if args.levels:
    de_in = de_in[de_in["level"].isin(args.levels.split(","))]
if args.min_cells:
    de_in = de_in[de_in["min_cells"].isin([int(x) for x in args.min_cells.split(",")])]
if hit_models[0] not in found:
    raise ValueError(f"primary hit model {hit_models[0]!r} has no L1d tables; models found: {found}")
log.info("contrast %s (%s vs %s); models scored %s (found %s)", contrast, num, den, models, found)

# resources (L0c snapshot); PROGENy cut: top progeny_top by padj per pathway among the stored padj < 0.05 genes
rf = b["resources"]["files"]
nets = {}
for r in l2["resources"]:
    n = pd.read_csv(path(rf[r]), sep="\t")
    if r == "progeny":
        n = n.sort_values("padj").groupby("source").head(l2["progeny_top"])
    nets[r] = n[["source", "target"] + (["weight"] if "weight" in n else [])]
nuis_sets = {k: resolve_gene_set(cfg, kp, repo_root()) for k, kp in l2["nuisance_sets"].items()}
excluded = {r: nuisance_matches(n, {k: g for k, (g, _) in nuis_sets.items()}, l2["nuisance_match_jaccard"])
            for r, n in nets.items()}
log.info("resource sets not scored (match a nuisance set): %s", {r: e for r, e in excluded.items() if e})
tmap = translation_map(pd.read_csv(args.gene_check, sep="\t"))
irae_col = l2["irae_column"]


def de_stats(row: pd.Series) -> tuple[pd.Series, pd.DataFrame | None, pd.DataFrame]:
    """Observed Wald statistics and, if present, permutation statistics on the same (translated) genes."""
    s = pd.read_csv(row["path"], sep="\t", index_col="gene")["stat"].dropna()
    perm = None
    pr = inputs[(inputs["kind"] == "perm_stats") & (inputs["level"] == row["level"]) & (inputs["min_cells"] == row["min_cells"])
                & (inputs["cell_type"] == row["cell_type"]) & (inputs["model"] == row["model"])]
    if len(pr) and pr["present"].iloc[0]:
        perm = pd.read_parquet(pr["path"].iloc[0])
        perm = perm.loc[:, perm.notna().all()]
        s = s[s.index.isin(perm.columns)]
        perm = perm[s.index]
    idx, done = translate(s.index, tmap)
    s.index = idx
    if perm is not None:
        perm.columns = idx
        perm.index = [f"perm{i}" for i in range(len(perm))]
    return s, perm, done


_profiles: dict = {}


def per_patient(level: str, mc: int, ct: str, model: str, net: pd.DataFrame, sources: list[str]) -> tuple[list, pd.DataFrame]:
    """ULM per patient profile (log2 CPM + 1, centred per gene) for the reported sets; group test and correlations
    (plain and within groups). Also returns the per-patient scores (patients x sets)."""
    excl = tuple(b["models"].get(model, {}).get("exclude_samples", []))
    if (level, mc, excl) not in _profiles:   # read each level once per sample selection
        _profiles[(level, mc, excl)] = contrast_profiles(pb_dir, level, mc, spec, list(excl))
    prof = _profiles[(level, mc, excl)].get(ct)
    if prof is None or not sources:
        return [], pd.DataFrame()
    counts, meta = prof
    y = np.log2(cpm(counts) + 1)
    y = y - y.mean()
    y.columns, _ = translate(y.columns, tmap)
    sc, _ = dc.mt.ulm(y, net[net["source"].isin(sources)], tmin=1)
    covs = [c for c in meta.columns if c.startswith("artefact_")] + ([irae_col] if irae_col in meta else [])
    rows = []
    for src in sc.columns:
        v, g = sc[src], meta["group"]
        a, d = v[g == num], v[g == den]
        rec = {"source": src, "patient_diff_median": a.median() - d.median(),
               "patient_mwu_p": stats.mannwhitneyu(a, d, alternative="two-sided").pvalue}
        for c in covs:
            x = meta[c] if pd.api.types.is_numeric_dtype(meta[c]) else pd.Series(pd.Categorical(meta[c]).codes, index=meta.index)
            rec[f"spearman__{c}"] = stats.spearmanr(v, x).statistic if x.nunique() > 1 else np.nan
            rec[f"spearman_within__{c}"] = spearman_within(x.astype(float), v, g) if x.nunique() > 1 else np.nan
        rows.append(rec)
    return rows, sc


# %% One variant at a time
written = []
for (level, mc), v in de_in[de_in["model"].isin(models)].groupby(["level", "min_cells"]):
    out = path(args.out_dir) / contrast / f"{level}_min{mc}" / "L2b_activity"
    out.mkdir(parents=True, exist_ok=True)
    act = {r: [] for r in nets}
    drv, pat, cal, trans, pscores = [], [], [], [], []
    for _, row in v.iterrows():
        ct, model = row["cell_type"], row["model"]
        s, perm, done = de_stats(row)
        trans.append(done.assign(cell_type=ct, model=model))
        X = s.to_frame("obs").T if perm is None else pd.concat([s.to_frame("obs").T, perm])
        key = {"contrast": contrast, "level": level, "min_cells": mc, "cell_type": ct, "model": model}
        for r, full in nets.items():
            net = prepare_net(full, s.index, size, exclude=set(excluded[r]))
            if net.empty:
                continue
            es, praw = ulm_raw(X, net, dc)
            t = pd.DataFrame({"source": es.columns, "n_genes": net.groupby("source").size().reindex(es.columns).to_numpy(),
                              "score": es.loc["obs"].to_numpy(), "p_parametric": praw.loc["obs"].to_numpy()})
            t["padj_parametric"] = bh(t["p_parametric"]).to_numpy()
            t["null_available"] = perm is not None
            zrank = r in l2["z_rank_resources"]
            if perm is not None:
                t = t.join(null_stats(es.loc["obs"], es.drop("obs")).reset_index(drop=True))
                if zrank:
                    t["reported"], t["rank_basis"] = top_by_abs(t["z"], l2["z_top"]).to_numpy(), "z_null"
                else:
                    t["padj_empirical"] = bh(t["p_empirical"]).to_numpy()
                    t["reported"], t["rank_basis"] = (t["padj_empirical"] < alpha).to_numpy(), "empirical_p"
                c = calibration(es.drop("obs"), alpha)
                obs_max = np.nanmax(np.abs(t["z"]))
                cal.append({**key, "resource": r, "n_sets": len(t), "share_perm_with_hit": c["share_perm_with_hit"],
                            "obs_max_abs_z": obs_max,
                            "rank_obs_max_among_perm": (1 + (c["perm_max_abs_z"] >= obs_max).sum()) / (len(c["perm_max_abs_z"]) + 1)})
            elif zrank:
                t["reported"], t["rank_basis"] = top_by_abs(t["score"], l2["z_top"]).to_numpy(), "ulm_t (no null)"
            else:
                t["reported"], t["rank_basis"] = (t["padj_parametric"] < alpha).to_numpy(), "parametric (no null)"
            t["exploratory"] = zrank or perm is None
            # second method: GSEA (all Hallmark-type sets; reported sets of z-ranked resources)
            if r in l2["gsea_resources"]:
                gs = t.loc[t["reported"], "source"] if zrank else t["source"]
                if len(gs):
                    ges, gp = dc.mt.gsea(s.to_frame("obs").T, net[net["source"].isin(gs)], tmin=1)
                    t["gsea_es"] = t["source"].map(ges.loc["obs"])
                    t["gsea_padj"] = t["source"].map(gp.loc["obs"])
                    agree = np.sign(t["gsea_es"]) == np.sign(t["score"])
                    t["robust"] = agree if zrank else agree & t["reported"] & (t["gsea_padj"] < alpha)
            # drivers, nuisance-driven rescoring, GO grouping, per-patient check (reported sets only)
            rep = t[t["reported"]]
            members = {src: set(net.loc[net["source"] == src, "target"]) for src in rep["source"]}
            for _, sr in rep.iterrows():
                d = drivers(s, net, sr["source"], sr["score"], l2["driver_top"])
                nm = set_membership(pd.Index(d), nuis_sets).any(axis=1) if d else pd.Series(dtype=bool)
                lead = leading_genes(s, net, sr["source"], sr["score"], l2["theme"]["lead_min_abs_stat"])
                rec = {**key, "resource": r, "source": sr["source"], "score": sr["score"], "drivers": ";".join(d),
                       "leading_genes": ";".join(lead),
                       "nuisance_drivers": ";".join(nm.index[nm]), "nuisance_share": nm.mean() if len(nm) else 0.0}
                if rec["nuisance_share"] >= l2["nuisance_driver_share"]:
                    nuis_genes = set(set_membership(s.index, nuis_sets).any(axis=1).loc[lambda x: x].index)
                    sub = net[(net["source"] == sr["source"]) & ~net["target"].isin(nuis_genes)]
                    if sub["target"].nunique() >= size[0]:
                        es2, _ = ulm_raw(X, sub, dc)
                        rec["rescored_score"] = es2.loc["obs", sr["source"]]
                        if perm is not None:
                            rec["rescored_z"] = null_stats(es2.loc["obs"], es2.drop("obs")).loc[sr["source"], "z"]
                drv.append(rec)
            if r == "go_bp" and len(rep):
                order = rep.assign(k=(rep["z"] if "z" in rep else rep["score"]).abs()).sort_values("k", ascending=False)
                grp = {}
                for sign in (1, -1):
                    sub = order[np.sign(order["score"]) == sign]["source"].tolist()
                    grp.update(group_by_overlap(sub, members, l2["go_group_jaccard"]))
                t["go_group"] = t["source"].map(grp)
            prows, psc = per_patient(level, mc, ct, model, net, rep["source"].tolist())
            if model == hit_models[0] and len(psc):   # per-patient scores of the primary model (L2d plots)
                pscores.append(psc.rename_axis("patient").reset_index().melt(id_vars="patient", var_name="source",
                                                                             value_name="patient_score")
                               .assign(**key, resource=r))
            for p in prows:
                sc = t.set_index("source").loc[p["source"], "score"]
                pat.append({**key, "resource": r, **p, "direction_agrees": np.sign(p["patient_diff_median"]) == np.sign(sc)})
            act[r].append(pd.concat([pd.DataFrame([key] * len(t)), t.reset_index(drop=True)], axis=1))
        log.info("%s_min%d %s %s: %d genes (%d renamed), null %s", level, mc, ct, model, len(s), len(done),
                 "yes" if perm is not None else "no")
    for r, frames in act.items():
        if frames:
            f = out / f"activity_{r}.tsv"
            pd.concat(frames, ignore_index=True).to_csv(f, sep="\t", index=False)
            written.append(str(f))
    for name, rows in (("activity_drivers", drv), ("activity_patient_level", pat), ("calibration", cal)):
        if rows:
            pd.DataFrame(rows).to_csv(out / f"{name}.tsv", sep="\t", index=False)
            written.append(str(out / f"{name}.tsv"))
    if pscores:
        pd.concat(pscores).to_csv(out / "activity_patient_scores.tsv", sep="\t", index=False)
        written.append(str(out / "activity_patient_scores.tsv"))
    pd.concat(trans).to_csv(out / "translation.tsv", sep="\t", index=False)
    pd.DataFrame([(r, s_, n) for r, e in excluded.items() for s_, n in e.items()],
                 columns=["resource", "source", "nuisance_set"]).to_csv(out / "excluded_sets.tsv", sep="\t", index=False)
    written += [str(out / "translation.tsv"), str(out / "excluded_sets.tsv")]

write_session_info(path(args.out_dir) / contrast, __file__,
                   dict(zip(de_in["path"], de_in["md5"])) | {str(path(rf[r])): "" for r in rf}, written)
