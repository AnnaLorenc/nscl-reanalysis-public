# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.9 MALAT1 against the ex vivo activation score
# Does the per-sample MALAT1 fraction in T cells go with the ex vivo activation score (Marsh genes, D-040)?
# Both differ by response (I-007, I-008), so the correlation is given over all samples and within each response
# group (groups with at least `MIN_N` samples); the within-group values separate a direct link from a shared
# association with response. Spearman, descriptive, no correction.
# Input: `results/03_qc_batch/sample_qc_summary.tsv` (08_sample_qc_summary.py): `median_frac_malat1_T_cells`
# (per-sample median over the sample's T cells) and `artefact_ex_vivo_activation_marsh` (per-sample mean over
# all cells).
# Output: `results/03_qc_batch/malat1_vs_ex_vivo.tsv`, one row per group (all samples, then each response group):
# group, n_samples, spearman_rho, p_value.

# %%
import pandas as pd
from scipy.stats import spearmanr

from nsclc_pbmc.io import md5sum
from nsclc_pbmc.utils import get_logger, load_config, path, write_session_info

cfg = load_config()
log = get_logger("09_malat1_vs_ex_vivo")
R3 = path(cfg["outputs"]["results_03"])
src = R3 / "sample_qc_summary.tsv"
X, Y = "median_frac_malat1_T_cells", "artefact_ex_vivo_activation_marsh"
MIN_N = 5

# %%
s = pd.read_csv(src, sep="\t", index_col=0)
missing = [c for c in (X, Y, "response") if c not in s.columns]
if missing:
    raise ValueError(f"{src} has no column(s) {missing}")
s = s[[X, Y, "response"]].dropna(subset=[X, Y])


def corr(d, group):
    r, p = spearmanr(d[X], d[Y])
    return {"group": group, "n_samples": len(d), "spearman_rho": round(float(r), 3), "p_value": float(f"{p:.3g}")}


rows = [corr(s, "all samples")]
for g in cfg["vocab"]["response_levels"]:
    d = s[s["response"] == g]
    if len(d) >= MIN_N:
        rows.append(corr(d, g))
    else:
        log.info(f"{g}: {len(d)} samples, fewer than {MIN_N}, not tested")
out = pd.DataFrame(rows)
log.info("\n" + out.to_string(index=False))

# %%
dst = R3 / "malat1_vs_ex_vivo.tsv"
out.to_csv(dst, sep="\t", index=False)
write_session_info(R3, "09_malat1_vs_ex_vivo.py", inputs={str(src): md5sum(src)}, outputs=[str(dst)])
