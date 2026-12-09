# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L2d: synthesis per contrast (D-052)
# Reads L2a, L2b and L1b outputs only. One row per finding (L1d gene hit, L2b reported set, L1b composition hit, L1b
# ratio hit) with the checks side by side and a label:
# - **robust**: significant in the primary model, the check models (`models_run` other than the primary, if any were
#   run) significant with the same sign, and every check passed (genes: no leave-one-out, nuisance or origin flag;
#   a possible composition shift does NOT block robust, it is written in `comment`;
#   sets: permutation null available, empirical-p family, patient-level direction agrees, not nuisance-driven,
#   GSEA agrees where run);
# - **model-dependent**: as robust, except that a check model is not significant or has the other sign;
# - **exploratory**: everything else (a failed check, no check model run, no null, or a z-ranked resource).
# `reason` lists what kept a finding from *robust*. Sets reported in the same direction in >= `systemic_min_types`
# coarse cell types are marked systemic; every set row has `types_same_direction` of `types_tested`.
# Gene hits possibly carried by a composition shift keep their label; `comment` names the shifted type(s).
# Artefact robustness per finding (`l2.artefact_check`), separate from the label, each check with its
# number: (1) effect kept in the artefact-adjusted model = adjusted / primary effect (genes log2FC, sets ULM score,
# composition log PropRatio), >= `min_effect_kept`; (2) not a nuisance gene / not nuisance-driven; (3) Spearman rho of
# the per-patient value (sets: ULM score from L2b; genes: log2 CPM) with the artefact score WITHIN groups (partial
# Spearman given group), |rho| < `max_abs_rho`; the plain rho is kept as a column. Source d: effect kept with the irAE
# model. Figures `artefact_<slug>.png`: per cell type, the top sets and genes, per-patient value vs artefact score.
# `artefact_verdict`: sensitive (any check fails) / robust (all three pass) / robust (correlation only, ...) / not checked.
# Themes: reported sets of one cell type grouped across resources by their leading genes (from L2b; `l2.theme`:
# overlap = shared / smaller set >= min_overlap and >= min_shared genes shared);
# `gene_overlap.tsv`: per cell type, each driver gene with the reported sets it drives and its own L1d result.
# Candidate sources a-g: columns `src_a`..`src_g` = ruled out / possible / not checked / not testable,
# summarised in `candidate_sources`; the label is unchanged.
# L1b ratio hits (D-054; method 1 FDR < composition.alpha, primary model) enter only the variants of the ratios' level
# (`composition_ratios.level`): cell_type = "<num group> / <den group>", feature = the row name, effect = ratio fold;
# not robust if the beta-binomial check disagrees (`reason`); small counts and sister-group rows noted in `comment`.
# Outputs `<out-dir>/<contrast>/<level>_min<n>/L2d_synthesis/`: `synthesis.tsv`, `label_counts.tsv`, `gene_overlap.tsv`,
# `figures/heatmap_<resource>.{png,pdf}` (cell type x set, primary model; z if a null exists, else the ULM t).

# %%
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from nsclc_pbmc.activity import group_by_overlap, spearman_within
from nsclc_pbmc.gene_checks import cpm
from nsclc_pbmc.l1_results import contrast_profiles, discover
from nsclc_pbmc.plotting import save
from nsclc_pbmc.utils import get_logger, load_config, path, write_session_info

cfg = load_config()
b = cfg["biology06"]
l2 = b["l2"]
log = get_logger("06_L2d_synthesis")
ap = argparse.ArgumentParser()
ap.add_argument("--l1-dir", default=str(path(b["results_dir"]) / b["contrasts_run"][0]))
ap.add_argument("--pseudobulk-dir", default=str(path(b["pseudobulk_dir"])))
ap.add_argument("--out-dir", default=str(path(b["results_dir"])), help="root of the L2a/L2b outputs and of L2d (<out-dir>/<contrast>/...)")
ap.add_argument("--layer-dirs", default=None)
ap.add_argument("--ratios-dir", default=None, help="L1b ratios folder (default <l1-dir>/<layer_dirs L1b_ratios>)")
ap.add_argument("--artefact-model", default=l2["artefact_check"]["model"])
ap.add_argument("--artefact-score", default=l2["artefact_check"]["score"], help="patient_meta column")
ap.add_argument("--levels", default=None, help="comma-separated levels to run (default: all found)")
ap.add_argument("--min-cells", default=None, help="comma-separated min cells to run (default: all found)")
args = ap.parse_args()
am, ascore, max_rho = args.artefact_model, args.artefact_score, l2["artefact_check"]["max_abs_rho"]
min_kept = l2["artefact_check"]["min_effect_kept"]
im = l2["irae_model"]   # source d (shared with irAE), used only if found in the L1 outputs
layer_dirs = dict(kv.split("=") for kv in args.layer_dirs.split(",")) if args.layer_dirs else l2["layer_dirs"]
alpha_g, alpha_s, alpha_c = b["pydeseq2"]["alpha"], l2["alpha"], b["composition"]["alpha"]
ratios_dir = path(args.ratios_dir) if args.ratios_dir else path(args.l1_dir) / layer_dirs.get("L1b_ratios", "L1b_ratios")

inputs = discover(args.l1_dir, path(args.pseudobulk_dir), layer_dirs, with_md5=False)
contrast = inputs["contrast"].iloc[0]
found = sorted(inputs.loc[inputs["kind"] == "de", "model"].unique())
hit_models = l2["hit_models"] or b["pydeseq2"]["perm_models"]
primary = hit_models[0]
check_models = [m for m in b.get("models_run", []) if m != primary and m in found]
hier = pd.read_csv(path(args.pseudobulk_dir) / "celltype_hierarchy.tsv", sep="\t")
coarse_types = set(hier["coarse_type"])
# coarse level = the level with the largest share of its types among the hierarchy's coarse labels (as L2a)
share = {lv: len(set(t := pd.read_csv(path(args.pseudobulk_dir) / lv / "index.tsv", sep="\t")["cell_type"]) & coarse_types)
         / len(t) for lv in inputs["level"].unique()}
coarse_level = max(share, key=share.get)
parent = dict(zip(hier["fine_type"], hier["coarse_type"]))
slug_of = {(lv, c): sl for lv, c, sl in inputs[["level", "cell_type", "slug"]].drop_duplicates().itertuples(index=False)}
log.info("contrast %s; primary %s; check models %s; artefact model %s (%s), score %s", contrast, primary,
         check_models or "none run", am, "found" if am in found else "NOT found", ascore)


def kept(adjusted: float, primary_effect: float) -> float:
    """Effect kept in another model: adjusted / primary effect (1 = unchanged, < 0 = other sign); NaN if missing."""
    return adjusted / primary_effect if pd.notna(adjusted) and primary_effect else np.nan


def verdict(kept_frac, nuis_ok, rho_w):
    """Artefact verdict and the failed checks: effect kept in the artefact-adjusted model >= min_kept (same sign);
    not nuisance; |rho within groups| < max_rho. NaN = check not available."""
    adj = None if pd.isna(kept_frac) else bool(kept_frac >= min_kept)
    rho_ok = None if pd.isna(rho_w) else bool(abs(rho_w) < max_rho)
    fails = [t for t, f in ((f"effect kept {kept_frac:.0%}" if adj is False else "", adj), ("nuisance", nuis_ok),
                            (f"|rho within| {abs(rho_w):.2f}" if rho_ok is False else "", rho_ok)) if f is False]
    if fails:
        return "sensitive", "; ".join(fails)
    if rho_ok and adj:
        return "robust", ""
    if rho_ok:
        return "robust (correlation only, no adjusted model)", ""
    if adj:
        return "robust (adjusted model only, no correlation)", ""
    return "not checked", ""


def read(p):
    return pd.read_csv(p, sep="\t") if p.exists() else pd.DataFrame()


def label(sig: bool, checks_ok: bool, models_ok: bool | None) -> str:
    if sig and checks_ok and models_ok:
        return "robust"
    if sig and checks_ok and models_ok is False:
        return "model-dependent"
    return "exploratory"


SRC_ORDER = ["ruled out", "possible", "not checked", "not testable"]
gc_sets = {(r_, x) for r_, xs in (l2.get("glucocorticoid_sets") or {}).items() for x in xs}


def sources(syn: pd.DataFrame) -> None:
    """Candidate sources a-g per finding (in place): src_a..src_g and the text `candidate_sources`; drops the _ columns."""
    txt = {k: [""] * len(syn) for k in "abcdefg"}
    syn["src_a"], syn["src_b"], syn["src_c"] = "not testable", "not testable", "not testable"
    for i, (_, r) in enumerate(syn.iterrows()):
        if r["systemic"]:
            txt["a"][i] = f"set systemic: same direction in {int(r['coarse_types_same_direction'])} coarse types"
        if (r["resource"], r["feature"]) in gc_sets:
            txt["c"][i] = "glucocorticoid-like activity: steroids possible"
    syn["src_d"] = ["not checked" if pd.isna(x) else ("ruled out" if x >= min_kept else "possible") for x in syn["irae_effect_kept"]]
    txt["d"] = ["" if pd.isna(x) else f"effect kept with {im}: {x:.0%}" for x in syn["irae_effect_kept"]]
    syn["src_e"] = ["ruled out" if v.startswith("robust") else "possible" if v == "sensitive" else "not checked"
                    for v in syn["artefact_verdict"]]
    txt["e"] = list(syn["artefact_fails"].fillna(""))
    syn["src_f"] = syn["_comp"]
    txt["f"] = [c.split(";")[0].replace("composition shift possible: ", "shift: ") if v == "possible" else ""
                for v, c in zip(syn["_comp"], syn["comment"].fillna(""))]
    syn["src_g"] = [o[0] for o in syn["_one"]]
    txt["g"] = [o[1] for o in syn["_one"]]
    out = []
    for i in range(len(syn)):
        parts = []
        for val in SRC_ORDER:
            ks = [k for k in "abcdefg" if syn[f"src_{k}"].iloc[i] == val]
            if ks:
                notes = "; ".join(f"{k}: {txt[k][i]}" for k in ks if txt[k][i])
                parts.append(f"{', '.join(ks)} {val}" + (f" ({notes})" if notes else ""))
        out.append("; ".join(parts))
    syn["candidate_sources"] = out
    syn.drop(columns=["_one", "_comp"], inplace=True)


written = []
de_rows = inputs[inputs["kind"] == "de"]
if args.levels:
    de_rows = de_rows[de_rows["level"].isin(args.levels.split(","))]
if args.min_cells:
    de_rows = de_rows[de_rows["min_cells"].isin([int(x) for x in args.min_cells.split(",")])]
spec = b["contrasts"][contrast]
num, den = spec["num"], spec["den"]
for (level, mc), _ in de_rows.groupby(["level", "min_cells"]):
    vdir = path(args.out_dir) / contrast / f"{level}_min{mc}"
    out = vdir / "L2d_synthesis"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    key = {"contrast": contrast, "level": level, "min_cells": mc}
    rows = []
    is_coarse = level == coarse_level

    # composition (L1b, all denominators found), needed by the gene rows too
    comp = pd.DataFrame()
    l1b = inputs[(inputs["kind"] == "L1b") & (inputs["level"] == level) & (inputs["min_cells"] == mc)]
    if len(l1b) and l1b["present"].iloc[0]:
        frames = []
        for m in dict.fromkeys([primary, *check_models, am, im]):
            pre, suf = f"composition_propeller_{contrast}_", f"_{m}.tsv"
            for f in sorted((path(l1b["path"].iloc[0]) / level).glob(f"{pre}*{suf}")):
                frames.append(pd.read_csv(f, sep="\t").assign(model=m, denominator=f.name[len(pre):-len(suf)]))
        comp = pd.concat(frames) if frames else comp

    # 1. L1d gene hits (L2a)
    g = read(vdir / "L2a_gene_checks" / "gene_checks.tsv")
    w = read(vdir / "L2a_gene_checks" / "within_type.tsv")
    prof = contrast_profiles(path(args.pseudobulk_dir), level, mc, spec) if len(g) else {}
    for _, r in g.iterrows():
        sig = r["padj"] < alpha_g
        # artefact checks of the gene (adjusted model columns from L2a; per-patient log2 CPM vs the artefact score)
        adj = kept(r.get(f"log2FC__{am}", np.nan), r["log2FC"]) if am != primary else np.nan
        rho = rho_w = np.nan
        if r["cell_type"] in prof and ascore in prof[r["cell_type"]][1] and r["gene"] in prof[r["cell_type"]][0]:
            cnt, meta = prof[r["cell_type"]]
            yv = np.log2(cpm(cnt)[r["gene"]] + 1)
            rho = stats.spearmanr(yv, meta[ascore]).statistic
            rho_w = spearman_within(meta[ascore].astype(float), yv, meta["group"])
        av, ar = verdict(adj, not bool(r["nuisance_any"]), rho_w)
        irae = kept(r.get(f"log2FC__{im}", np.nan), r["log2FC"])
        # source g (one patient): leave-one-out flag (L2a) and DESeq2 Cook's outlier handling (L1d, if saved)
        cooks = bool(r.get("cooks_available", False))
        cook_flag = cooks and any(bool(r.get(c, False)) for c in ("cooks_replaced", "cooks_pvalue_removed"))
        if bool(r["loo_flag"]) or cook_flag:
            one = ("possible", ", ".join(t for t, f in (("leave-one-out", bool(r["loo_flag"])), ("Cook's", cook_flag)) if f))
        else:
            one = ("ruled out", "" if cooks else "leave-one-out only; Cook's not available")
        reasons = [k for k, f in (("leave-one-out", r["loo_flag"]), ("nuisance gene", r["nuisance_any"]),
                                  ("other cell type", r["origin_flag"])) if f]
        mods = [(np.sign(r.get(f"log2FC__{m}", np.nan)) == np.sign(r["log2FC"]) and r.get(f"padj__{m}", 1) < alpha_g)
                for m in check_models]
        models_ok = all(mods) if mods else None
        if models_ok is None:
            reasons.append("no check model run")
        elif not models_ok:
            reasons.append("check model differs")
        # composition shift: does not change the label; stated in `comment`
        shifts = []   # (type, denominator, FDR)
        if len(w):    # coarse-type hit: its fine types (L2a within_type.tsv)
            ww = w[(w["cell_type"] == r["cell_type"]) & (w["gene"] == r["gene"])]
            for _, f in ww.iterrows():
                shifts += [(f["fine_type"], c[len("FDR__"):], f[c]) for c in ww.filter(like="FDR__") if f[c] < alpha_c]
        elif len(comp):   # fine-type hit: the type itself
            cc = comp[(comp["cell_type"] == r["cell_type"]) & (comp["model"] == primary) & (comp["FDR"] < alpha_c)]
            shifts += [(r["cell_type"], c["denominator"], c["FDR"]) for _, c in cc.iterrows()]
        comment = ""
        if shifts:
            comment = ("composition shift possible: " + "; ".join(f"{t} changes in proportion (L1b FDR {q:.3g}, "
                       f"denominator {dn})" for t, dn, q in shifts)
                       + "; the expression difference may partly come from the change in subtype mix")
        rows.append({**key, "finding": "gene", "cell_type": r["cell_type"], "resource": "L1d", "feature": r["gene"],
                     "direction": np.sign(r["log2FC"]), "effect": r["log2FC"], "significance": r["padj"],
                     "significance_kind": "padj (DESeq2 Wald)", "null_available": True,
                     "label": label(sig, not set(reasons) - {"no check model run", "check model differs"}, models_ok),
                     "reason": "; ".join(reasons), "comment": comment, "systemic": False,
                     "artefact_effect_kept": adj, "artefact_rho": rho, "artefact_rho_within": rho_w,
                     "artefact_verdict": av, "artefact_fails": ar, "irae_effect_kept": irae, "_one": one, "_comp": ("possible" if shifts else "ruled out") if (len(w) or len(comp))
                     else "not checked"})

    # 2. L2b reported sets
    adir = vdir / "L2b_activity"
    drv, pat = read(adir / "activity_drivers.tsv"), read(adir / "activity_patient_level.tsv")
    act = {}
    for r in l2["resources"]:
        t = read(adir / f"activity_{r}.tsv")
        if t.empty:
            continue
        act[r] = t
        p_ = t[t["model"] == primary]
        for _, s in p_[p_["reported"]].iterrows():
            z_family = r in l2["z_rank_resources"]
            sig = bool(s["null_available"]) and not z_family and s["reported"]
            reasons = []
            if not s["null_available"]:
                reasons.append("no permutation null")
            if z_family:
                reasons.append("z-ranked resource (no p-value)")
            d = drv[(drv["cell_type"] == s["cell_type"]) & (drv["model"] == primary) & (drv["resource"] == r)
                    & (drv["source"] == s["source"])] if len(drv) else drv
            if len(d) and d["nuisance_share"].iloc[0] >= l2["nuisance_driver_share"]:
                reasons.append("nuisance-driven")
            pp = pat[(pat["cell_type"] == s["cell_type"]) & (pat["model"] == primary) & (pat["resource"] == r)
                     & (pat["source"] == s["source"])] if len(pat) else pat
            if len(pp) and not bool(pp["direction_agrees"].iloc[0]):
                reasons.append("patient-level direction differs")
            if "robust" in s and pd.notna(s.get("robust")) and not bool(s["robust"]) and not z_family:
                reasons.append("GSEA disagrees")
            o = t[(t["model"] == am) & (t["cell_type"] == s["cell_type"]) & (t["source"] == s["source"])]
            adj = kept(o["score"].iloc[0], s["score"]) if len(o) and am != primary else np.nan
            rho = pp[f"spearman__{ascore}"].iloc[0] if len(pp) and f"spearman__{ascore}" in pp else np.nan
            rho_w = pp[f"spearman_within__{ascore}"].iloc[0] if len(pp) and f"spearman_within__{ascore}" in pp else np.nan
            av, ar = verdict(adj, not (len(d) and d["nuisance_share"].iloc[0] >= l2["nuisance_driver_share"]), rho_w)
            o = t[(t["model"] == im) & (t["cell_type"] == s["cell_type"]) & (t["source"] == s["source"])]
            irae = kept(o["score"].iloc[0], s["score"]) if len(o) else np.nan
            mods = []
            for m in check_models:
                o = t[(t["model"] == m) & (t["cell_type"] == s["cell_type"]) & (t["source"] == s["source"])]
                mods.append(bool(len(o)) and np.sign(o["score"].iloc[0]) == np.sign(s["score"]) and bool(o["reported"].iloc[0]))
            models_ok = all(mods) if mods else None
            if models_ok is None:
                reasons.append("no check model run")
            elif not models_ok:
                reasons.append("check model differs")
            hard = set(reasons) - {"no check model run", "check model differs"}
            effect = s["z"] if "z" in s and pd.notna(s.get("z")) else s["score"]
            sigval = s.get("padj_empirical", np.nan) if not z_family else np.nan
            if pd.isna(sigval):
                sigval = s["padj_parametric"]
            rows.append({**key, "finding": "set", "cell_type": s["cell_type"], "resource": r, "feature": s["source"],
                         "direction": np.sign(s["score"]), "effect": effect, "significance": sigval,
                         "significance_kind": s["rank_basis"], "null_available": bool(s["null_available"]),
                         "label": label(sig, not hard, models_ok), "reason": "; ".join(reasons), "comment": "",
                         "systemic": False, "artefact_effect_kept": adj, "artefact_rho": rho,
                         "artefact_rho_within": rho_w, "artefact_verdict": av, "irae_effect_kept": irae,
                         "artefact_fails": ar, "drivers": d["drivers"].iloc[0] if len(d) else "",
                         "leading_genes": d["leading_genes"].iloc[0] if len(d) and "leading_genes" in d else "",
                         "_one": ("not checked", ""), "_comp": "not checked"})

    # 3. L1b composition hits (primary model, each denominator)
    if len(comp):
        cp = comp[comp["model"] == primary]
        for _, c in cp[cp["FDR"] < alpha_c].iterrows():
            mods = []
            for m in check_models:
                o = comp[(comp["model"] == m) & (comp["cell_type"] == c["cell_type"]) & (comp["denominator"] == c["denominator"])]
                mods.append(bool(len(o)) and np.sign(np.log(o["PropRatio"].iloc[0])) == np.sign(np.log(c["PropRatio"]))
                            and o["FDR"].iloc[0] < alpha_c)
            models_ok = all(mods) if mods else None
            reasons = ["no check model run"] if models_ok is None else ([] if models_ok else ["check model differs"])
            o = comp[(comp["model"] == am) & (comp["cell_type"] == c["cell_type"]) & (comp["denominator"] == c["denominator"])]
            adj = kept(np.log(o["PropRatio"].iloc[0]), np.log(c["PropRatio"])) if len(o) and am != primary else np.nan
            av, ar = verdict(adj, True, np.nan)
            o = comp[(comp["model"] == im) & (comp["cell_type"] == c["cell_type"]) & (comp["denominator"] == c["denominator"])]
            irae = kept(np.log(o["PropRatio"].iloc[0]), np.log(c["PropRatio"])) if len(o) else np.nan
            rows.append({**key, "finding": "composition", "cell_type": c["cell_type"], "resource": f"L1b ({c['denominator']})",
                         "feature": "proportion", "direction": np.sign(np.log(c["PropRatio"])), "effect": c["PropRatio"],
                         "significance": c["FDR"], "significance_kind": "FDR (propeller)", "null_available": True,
                         "label": label(True, True, models_ok), "reason": "; ".join(reasons), "comment": "",
                         "systemic": False, "artefact_effect_kept": adj, "artefact_rho": np.nan,
                         "artefact_rho_within": np.nan, "artefact_verdict": av, "artefact_fails": ar,
                         "irae_effect_kept": irae, "_one": ("not checked", ""), "_comp": "not testable"})

    # 4. L1b ratio hits (D-054), only in the variants of the ratios' level; method 1 primary, beta-binomial as check
    rat = {}
    if level == b.get("composition_ratios", {}).get("level") and ratios_dir.exists():
        for m in dict.fromkeys([primary, *check_models, am, im]):
            f = ratios_dir / f"ratios_{contrast}_{m}.tsv"
            if f.exists():
                rat[m] = pd.read_csv(f, sep="\t").set_index("row")
    if primary in rat:
        rp_ = rat[primary]
        for row, r in rp_[rp_["tested"] & (rp_["FDR"] < alpha_c)].iterrows():
            def other(m):   # (logFC, FDR) of the row in another model, or None
                return (rat[m].at[row, "logFC"], rat[m].at[row, "FDR"]) if m in rat and row in rat[m].index else None
            mods = [o is not None and np.sign(o[0]) == np.sign(r["logFC"]) and o[1] < alpha_c for o in map(other, check_models)]
            models_ok = all(mods) if mods else None
            reasons = [] if bool(r["agree"]) else ["beta-binomial disagrees"]
            reasons += ["no check model run"] if models_ok is None else ([] if models_ok else ["check model differs"])
            o = other(am)
            adj = kept(o[0], r["logFC"]) if o is not None and am != primary else np.nan
            av, ar = verdict(adj, True, np.nan)
            o = other(im)
            irae = kept(o[0], r["logFC"]) if o is not None else np.nan
            notes = []
            if bool(r["small_count"]):
                notes.append(f"small counts: the beta-binomial check is the one to trust (FDR {r['m3_FDR']:.3g})")
            if r["block"] != row:
                notes.append(f"sister-group row of {r['block']}: shares of one parent, not independent of its other rows")
            rows.append({**key, "finding": "ratio", "cell_type": f"{r['num_group']} / {r['den_group']}",
                         "resource": "L1b ratio", "feature": row, "direction": np.sign(r["logFC"]),
                         "effect": r["ratio_fold"], "significance": r["FDR"],
                         "significance_kind": "FDR (limma on log ratio)", "null_available": True,
                         "label": label(True, bool(r["agree"]), models_ok), "reason": "; ".join(reasons),
                         "comment": "; ".join(notes), "systemic": False, "artefact_effect_kept": adj,
                         "artefact_rho": np.nan, "artefact_rho_within": np.nan, "artefact_verdict": av,
                         "artefact_fails": ar, "irae_effect_kept": irae, "_one": ("not checked", ""),
                         "_comp": "not testable"})

    syn = pd.DataFrame(rows)
    if syn.empty:
        log.info("%s_min%d: no findings", level, mc)
        continue
    # k of N: cell types where the set is reported in this direction, of the cell types where it was scored
    # (primary model); systemic = k >= systemic_min_types, at the coarse level only
    s_ = syn[syn["finding"] == "set"]
    k = s_.groupby(["resource", "feature", "direction"])["cell_type"].transform("nunique")
    syn.loc[s_.index, "types_same_direction"] = k.to_numpy()
    syn.loc[s_.index, "types_tested"] = [act[r_].loc[(act[r_]["model"] == primary) & (act[r_]["source"] == f_),
                                                     "cell_type"].nunique() for r_, f_ in zip(s_["resource"], s_["feature"])]
    # coarse types: at the coarse level the cell types themselves; at a fine level their coarse parents (hierarchy)
    kc = k if is_coarse else s_.assign(_p=s_["cell_type"].map(parent)).groupby(
        ["resource", "feature", "direction"])["_p"].transform("nunique")
    syn.loc[s_.index, "coarse_types_same_direction"] = kc.to_numpy()
    syn.loc[s_.index, "systemic"] = (kc >= l2["systemic_min_types"]).to_numpy()

    # themes: per cell type, reported sets (all resources) grouped by leading-gene overlap (l2.theme), strongest |effect| first
    syn["theme"] = ""
    members = {i: set(str(x).split(";")) - {"", "nan"} for i, x in syn.get("leading_genes", pd.Series(dtype=str)).items()}
    for ct, sub in syn[syn["finding"] == "set"].groupby("cell_type"):
        order = list(sub["effect"].abs().sort_values(ascending=False).index)
        th = l2["theme"]
        grp = group_by_overlap(order, members, th["min_overlap"], th["min_shared"], coefficient="overlap")
        syn.loc[list(grp), "theme"] = [f"{syn.at[lead, 'resource']}:{syn.at[lead, 'feature']}" for lead in grp.values()]
    sources(syn)
    syn.to_csv(out / "synthesis.tsv", sep="\t", index=False)

    # gene overlap: driver genes of the reported sets, per cell type, with their own L1d result (primary model)
    ov = syn[(syn["finding"] == "set") & (syn["drivers"].fillna("") != "")].assign(gene=lambda x: x["drivers"].str.split(";"))
    ov = ov.explode("gene")
    if len(ov):
        ov["set"] = ov["resource"] + ":" + ov["feature"]
        go = ov.groupby(["cell_type", "gene"]).agg(n_sets=("set", "nunique"), n_resources=("resource", "nunique"),
                                                   sets=("set", lambda x: "; ".join(sorted(set(x)))),
                                                   themes=("theme", lambda x: "; ".join(sorted(set(x))))).reset_index()
        de_p = inputs[(inputs["kind"] == "de") & (inputs["model"] == primary) & (inputs["level"] == level)
                      & (inputs["min_cells"] == mc)]
        stats_ = pd.concat([pd.read_csv(f, sep="\t", usecols=["gene", "log2FC", "padj"]).assign(cell_type=ct)
                            for ct, f in zip(de_p["cell_type"], de_p["path"])])
        go = go.merge(stats_, on=["cell_type", "gene"], how="left")
        go["L1d_hit"] = go["padj"] < alpha_g
        nuis = set(";".join(drv["nuisance_drivers"].fillna("").astype(str)).split(";")) - {""} if len(drv) else set()
        go["nuisance_gene"] = go["gene"].isin(nuis)
        go.sort_values(["cell_type", "n_sets", "n_resources"], ascending=[True, False, False]).to_csv(
            out / "gene_overlap.tsv", sep="\t", index=False)
        written.append(str(out / "gene_overlap.tsv"))
    lc = syn.groupby(["finding", "resource", "label"]).size().unstack(fill_value=0).reset_index()
    lc.to_csv(out / "label_counts.tsv", sep="\t", index=False)
    written += [str(out / "synthesis.tsv"), str(out / "label_counts.tsv")]

    # artefact plots: per cell type, the top sets and genes (|effect|), per-patient value vs artefact score by group
    psc = read(adir / "activity_patient_scores.tsv")
    top_n = l2["artefact_check"]["plot_top"]
    for ct, sub in syn.groupby("cell_type"):
        if ct not in prof or ascore not in prof[ct][1]:
            continue
        cnt, meta = prof[ct]
        picks = []
        for kind, n in (("set", top_n["sets"]), ("gene", top_n["genes"])):
            k_ = sub[sub["finding"] == kind]
            picks += list(k_.loc[k_["effect"].abs().sort_values(ascending=False).index[:n]].itertuples())
        if not picks:
            continue
        fig, axes = plt.subplots(1, len(picks), figsize=(3 * len(picks), 2.9), squeeze=False)
        for ax, f in zip(axes[0], picks):
            if f.finding == "gene":
                yv, ylab = np.log2(cpm(cnt)[f.feature] + 1), "log2 CPM"
            else:
                q = psc[(psc["cell_type"] == ct) & (psc["resource"] == f.resource) & (psc["source"] == f.feature)] if len(psc) else psc
                if q.empty:
                    ax.set_axis_off()
                    continue
                yv, ylab = q.set_index("patient")["patient_score"].reindex(meta.index), "per-patient activity"
            for grp_, col in ((den, "#4477AA"), (num, "#CC6677")):
                m_ = meta["group"] == grp_
                ax.scatter(meta.loc[m_, ascore], yv[m_], s=14, c=col, label=grp_)
            ax.set_title(f"{f.resource}: {str(f.feature)[:28]}\nρ {f.artefact_rho:.2f}, within {f.artefact_rho_within:.2f}, "
                         f"kept {f.artefact_effect_kept:.0%}" if pd.notna(f.artefact_effect_kept) else
                         f"{f.resource}: {str(f.feature)[:28]}\nρ {f.artefact_rho:.2f}, within {f.artefact_rho_within:.2f}", fontsize=7)
            ax.set_xlabel(ascore, fontsize=7)
            ax.set_ylabel(ylab, fontsize=7)
            ax.tick_params(labelsize=6)
        axes[0][0].legend(fontsize=6, frameon=False)
        fig.suptitle(f"{ct}: artefact check of the top findings (one point = one patient)", fontsize=8)
        fig.tight_layout()
        slug = slug_of.get((level, ct), "".join(ch if ch.isalnum() else "_" for ch in ct).lower())   # L0 slug
        written += save(fig, out / "figures" / f"artefact_{slug}")
        plt.close(fig)

    # heatmaps: cell type x set, primary model; z if a null exists, else ULM t; dot = reported
    for r, t in act.items():
        p_ = t[t["model"] == primary]
        val = "z" if "z" in p_ and p_["z"].notna().any() else "score"
        m = p_.pivot_table(index="source", columns="cell_type", values=val)
        rep = p_.pivot_table(index="source", columns="cell_type", values="reported", aggfunc="max").astype(float).reindex_like(m).fillna(0).astype(bool)
        keep = m.index[rep.any(axis=1)] if r not in l2["z_rank_resources"] else \
            m.abs().max(axis=1).nlargest(l2["heatmap_top"]).index
        if r not in l2["z_rank_resources"] and len(keep) == 0:
            keep = m.index
        m, rep = m.loc[keep], rep.loc[keep]
        lim = np.nanmax(np.abs(m.to_numpy())) if m.size else 1
        fig, ax = plt.subplots(figsize=(1.2 + 0.45 * m.shape[1], 1.5 + 0.22 * m.shape[0]))
        im = ax.imshow(m.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        yy, xx = np.nonzero(rep.to_numpy())
        ax.scatter(xx, yy, s=8, c="k")
        ax.set_xticks(range(m.shape[1]), m.columns, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(m.shape[0]), [s[:60] for s in m.index], fontsize=6)
        fig.colorbar(im, ax=ax, shrink=0.5, label=("z (null)" if val == "z" else "ULM t (no null)") + f"\n> 0 = higher in {b['contrasts'][contrast]['num']}")
        ax.set_title(f"{r} · {level}_min{mc} · {primary}; dot = reported", fontsize=8)
        fig.tight_layout()
        written += save(fig, out / "figures" / f"heatmap_{r}")
        plt.close(fig)
    log.info("%s_min%d: %d findings; labels %s", level, mc, len(syn), syn["label"].value_counts().to_dict())

write_session_info(path(args.out_dir) / contrast, __file__, {}, written)
