# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 06 L1a: nuisance variables by contrast group (confounding check)
# Do the nuisance variables of the L1 models differ between the two groups of the contrast? A nuisance variable that
# goes with the group is a confounder: a gene that responds to it looks like a group difference in the primary model,
# and adjusting for it also removes part of the true group contrast. One value per patient.
# - Artefact scores (config `artefact_columns`, from `patient_meta.tsv`): exact Wilcoxon rank-sum test (two-sided;
#   all assignments of the group labels to the patients), rank-biserial correlation r = P(num > den) - P(num < den)
#   over all num x den patient pairs (-1..1; > 0 = higher in the numerator group), bootstrap 95 % CI of r
#   (patients resampled within each group).
# - irAE (any vs none): Fisher exact test, odds ratio, Cramér's V.
# - Descriptive only: no correction across variables; the scores are computed before cleaning and over all cell types
#   (step 03, D-027), so they mix handling with cell state.
# Output: `<results_dir>/<contrast>/L1_nuisance/nuisance_by_group.tsv`, `figures/artefact_scores_by_group.png`.

# %%
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu

from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import save
from nsclc_pbmc.pseudobulk import add_irae_any
from nsclc_pbmc.utils import get_logger, load_config, path, write_session_info

cfg = load_config()
b = cfg["biology06"]
log = get_logger("06_L1a_nuisance_by_group")
ap = argparse.ArgumentParser()
ap.add_argument("--contrast", default=b["contrasts_run"][0])
ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for the CI of r")
args = ap.parse_args()
spec = b["contrasts"][args.contrast]
num, den = spec["num"], spec["den"]
meta_f = path(b["pseudobulk_dir"]) / "patient_meta.tsv"
out = path(b["results_dir"]) / args.contrast / "L1_nuisance"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(cfg["seed"])

# %% Patients of the contrast
m = add_irae_any(pd.read_csv(meta_f, sep="\t"))
to_group = {r: g for g, rs in spec["groups"].items() for r in rs}
m["group"] = m["response"].astype(str).map(to_group)
m = m[m["group"].notna()].copy()
n_num, n_den = int((m["group"] == num).sum()), int((m["group"] == den).sum())
log.info("%s: %d %s, %d %s patients", args.contrast, n_num, num, n_den, den)


def rank_biserial(x, y):
    """P(x > y) - P(x < y) over all pairs (ties count half)."""
    d = np.subtract.outer(np.asarray(x), np.asarray(y))
    return float(((d > 0).sum() - (d < 0).sum()) / d.size)


# %% Artefact scores
rows = []
scores = list(b["artefact_columns"].values())
in_models = {c for mm in b["models_run"] for c in b["models"][mm]["covariates"]}
for s in scores:
    x, y = m.loc[m["group"] == num, s].dropna(), m.loc[m["group"] == den, s].dropna()
    test = mannwhitneyu(x, y, alternative="two-sided", method="exact")
    r = rank_biserial(x, y)
    boot = [rank_biserial(rng.choice(x, len(x)), rng.choice(y, len(y))) for _ in range(args.n_boot)]
    rows.append({"variable": s, "used_in_models": s in in_models, "test": "Wilcoxon rank-sum, exact",
                 f"n_{num}": len(x), f"n_{den}": len(y),
                 f"{num}": f"median {x.median():.3f} (IQR {x.quantile(.25):.3f} to {x.quantile(.75):.3f})",
                 f"{den}": f"median {y.median():.3f} (IQR {y.quantile(.25):.3f} to {y.quantile(.75):.3f})",
                 "effect": "rank-biserial r", "estimate": r,
                 "ci_low": np.quantile(boot, .025), "ci_high": np.quantile(boot, .975), "p": test.pvalue})

# %% irAE (any vs none)
tab = pd.crosstab(m["group"], m["irae_any"]).reindex(index=[num, den], columns=["any", "none"], fill_value=0)
odds, p_f = fisher_exact(tab.values)
chi2 = ((tab.values - np.outer(tab.sum(1), tab.sum(0)) / tab.values.sum()) ** 2
        / (np.outer(tab.sum(1), tab.sum(0)) / tab.values.sum())).sum()
rows.append({"variable": "irae_any", "used_in_models": "irae_any" in in_models, "test": "Fisher exact",
             f"n_{num}": n_num, f"n_{den}": n_den,
             f"{num}": f"irAE any {tab.loc[num, 'any']} of {n_num}", f"{den}": f"irAE any {tab.loc[den, 'any']} of {n_den}",
             "effect": f"Cramér's V (odds ratio {odds:.2f})", "estimate": float(np.sqrt(chi2 / tab.values.sum())),
             "ci_low": np.nan, "ci_high": np.nan, "p": p_f})
res = pd.DataFrame(rows)
f_tab = out / "nuisance_by_group.tsv"
res.to_csv(f_tab, sep="\t", index=False)
for _, r in res.iterrows():
    log.info("%-18s %s %.3f [%s, %s] p=%.4f", r["variable"], r["effect"], r["estimate"],
             "" if pd.isna(r["ci_low"]) else f"{r['ci_low']:.2f}", "" if pd.isna(r["ci_high"]) else f"{r['ci_high']:.2f}", r["p"])

# %% Figure: per-patient scores by group, irAE marked
fig, axes = plt.subplots(1, len(scores), figsize=(2.6 * len(scores), 3.4), sharey=False)
for ax, s in zip(np.atleast_1d(axes), scores):
    for i, g in enumerate([den, num]):
        d = m[m["group"] == g]
        xj = i + rng.uniform(-0.12, 0.12, len(d))
        ax.scatter(xj, d[s], s=22, c=np.where(d["irae_any"] == "any", "#C44E52", "#4C72B0"), alpha=0.85, lw=0)
        ax.hlines(d[s].median(), i - 0.25, i + 0.25, color="black", lw=1.5)
    rr = res.set_index("variable").loc[s]
    ax.set_xticks([0, 1], [f"{den}\n(n={n_den})", f"{num}\n(n={n_num})"])
    ax.set_title(f"{s}\nr = {rr['estimate']:.2f}, p = {rr['p']:.3f}", fontsize=8, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
np.atleast_1d(axes)[0].set_ylabel("score (per patient)")
fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=l)
                    for c, l in [("#C44E52", "irAE any"), ("#4C72B0", "irAE none")]],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
figs = save(fig, out / "figures" / "artefact_scores_by_group")
write_session_info(out, __file__, {str(meta_f): md5sum(meta_f)}, [str(f_tab), *figs])
