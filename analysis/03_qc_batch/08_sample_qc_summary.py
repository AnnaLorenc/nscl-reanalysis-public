# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 03.8 Per-sample QC summary and DRAFT issue register
# Collects one row per sample from the 03 outputs
# (and the 02 composition outliers) into `sample_qc_summary.tsv`, and drafts `issue_register.tsv` entries by rule
# (agreed 2026-11-17):
# - ambient RNA, by marker lineage (`issues.ambient_signals`: haemoglobin, monocyte markers): a sample is raised on
#   a signal when any of its metrics has |robust z| > `issues.sample_z`. Raised on >= 2 signals: one "high ambient
#   RNA" entry; raised on one signal only: one "ambient RNA raised on one marker lineage" entry;
# - many RBCs: erythroid composition outliers from 02 with a positive robust z (erythroid share only:
#   haemoglobin-high over all cells also catches ambient haemoglobin, so it does not select samples here);
# - haemoglobin-high outliers (all cells) not covered by the ambient or RBC entries: their own entry;
# - other sample metrics with |robust z| > `issues.sample_z`, one entry per metric;
# - metric associated with outcome: Kruskal-Wallis p < `issues.outcome_p` (uncorrected; BH-adjusted p shown) by
#   response, by irAE, or by irAE within evaluable patients (NE excluded: all NE patients have severe irAE);
#   the MALAT1 medians (all cells and per cell type) form one entry, with the T-cell subset result;
# - metrics in `issues.exclude_metrics` (the paper's monocyte score) are not used by any register rule;
#   metrics in `issues.no_outcome_test` (sex discordance) are neither tested by outcome nor used by the outlier
#   rule: the mixture rule covers them;
# - sex-mixture flag, inconsistent labels, other composition outliers.
# Severity and action are left for review ("to assess"): the register is a draft for review.
# Outputs in `results/03_qc_batch/`: sample_qc_summary.tsv, issue_register.tsv, sample_metric_vs_outcome.tsv,
# sample_issue_matrix.tsv (samples x sample-level register entries, 0/1), figures/summary_heatmap and
# figures/strips_by_{response,irae_cat} (moved here from 01 so that they cover all 03 metrics).

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, kruskal

from nsclc_pbmc.plotting import GREY, clustered_z_heatmap, save, strips_by_group
from nsclc_pbmc.summary import robust_z
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info
from nsclc_pbmc.io import md5sum

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("08_sample_qc_summary")
R3 = path(cfg["outputs"]["results_03"])
src = {"cell_qc": R3 / "cell_qc" / "sample_metrics.tsv",
       "off_lineage": R3 / "lineage_markers" / "off_lineage_summary.tsv",
       "conflict": R3 / "lineage_markers" / "marker_conflict_by_sample.tsv",
       "artefact": R3 / "artefact" / "artefact_scores_by_sample.tsv",
       "mixture": R3 / "identity" / "sex_mixture.tsv",
       "labels": R3 / "identity" / "label_consistency.tsv",
       "composition": path(cfg["outputs"]["results_02"]) / "composition_outliers.tsv",
       "malat1_t": R3 / "cell_qc" / "malat1_t_subsets.tsv"}
written = []

# %% One row per sample
s = pd.read_csv(src["cell_qc"], sep="\t", index_col=0)
off = pd.read_csv(src["off_lineage"], sep="\t")
amb = off[off["own_lineage"].isin(["T", "NK", "B"]) & (off["marker_lineage"] == "monocyte")]
s["frac_lymphoid_with_monocyte_markers"] = amb.groupby("sample_id").apply(
    lambda d: np.average(d["frac_detected_only"], weights=d["n_cells"]), include_groups=False)
amb = off[(off["own_lineage"] != "RBC") & (off["marker_lineage"] == "RBC")]
s["frac_non_rbc_with_hb_detected"] = amb.groupby("sample_id").apply(
    lambda d: np.average(d["frac_detected_only"], weights=d["n_cells"]), include_groups=False)
s["frac_marker_conflict"] = pd.read_csv(src["conflict"], sep="\t", index_col=0)["frac_marker_conflict"]
art = pd.read_csv(src["artefact"], sep="\t", index_col=0)
art_cols = [c for c in ["storage_score", "ex_vivo_activation_marsh", "heat_shock", "hallmark_hypoxia", "hallmark_tnfa_nfkb",
                        "monocyte_inflammatory"] if c in art.columns]
s = s.join(art[art_cols].add_prefix("artefact_"))
mix = pd.read_csv(src["mixture"], sep="\t", index_col=0)
s = s.join(mix[["frac_discordant", "mixture_flag"]].rename(columns={"frac_discordant": "frac_sex_discordant_cells"}))
lab = pd.read_csv(src["labels"], sep="\t").set_index("sample_id")
s["labels_consistent"] = lab["consistent"]
comp = pd.read_csv(src["composition"], sep="\t")
s["composition_outlier"] = comp.groupby("sample_id").apply(
    lambda d: "; ".join(f"{c} {p:.1%}" for c, p in zip(d["celltype"], d["proportion"])), include_groups=False)
s["composition_outlier"] = s["composition_outlier"].fillna("")
s.round(4).to_csv(R3 / "sample_qc_summary.tsv", sep="\t")
written.append(str(R3 / "sample_qc_summary.tsv"))

# %% Summary heatmap and outcome strips (quality, contamination and artefact metrics; one row / point = one sample)
resp, irae = cfg["vocab"]["response_levels"], cfg["vocab"]["irae_levels"]
summ_cols = [c for c in ["median_n_umi", "median_n_genes", "median_frac_malat1", "median_frac_malat1_T_cells",
                         "frac_cells_mad_flag", "frac_cells_hb_high", "frac_non_rbc_with_hb_detected",
                         "frac_lymphoid_with_monocyte_markers", "frac_cells_platelet_high", "frac_marker_conflict",
                         "artefact_storage_score", "artefact_ex_vivo_activation_marsh", "artefact_heat_shock",
                         "artefact_hallmark_hypoxia", "artefact_hallmark_tnfa_nfkb"] if c in s.columns]
pal = {"response": cfg["colours"]["response"], "irae_cat": cfg["colours"]["irae"],
       "sex": {"male": "#4C72B0", "female": "#DD8452", "ambiguous": GREY}}
(R3 / "figures").mkdir(exist_ok=True)
fig = clustered_z_heatmap(s[summ_cols], s[["response", "irae_cat", "sex"]], pal,
                          row_colours=s["response"].map(cfg["colours"]["response"]),
                          title="Per-sample QC metrics, z-scored by column, rows clustered (names coloured by response)")
written += save(fig, R3 / "figures" / "summary_heatmap")
for col, lv, colours in [("response", resp, cfg["colours"]["response"]), ("irae_cat", irae, cfg["colours"]["irae"])]:
    fig = strips_by_group(s[summ_cols], s[col], lv, colours, ncols=5,
                          title=f"Per-sample QC metrics by {col} (one point = one patient; descriptive)")
    written += save(fig, R3 / "figures" / f"strips_by_{col}")

# %% Metrics vs outcome (descriptive): response, irAE, irAE within evaluable patients (NE excluded)
metrics = [c for c in s.columns if c not in ("n_cells", "response", "irae_cat", "sex", "mixture_flag",
                                             "labels_consistent", "composition_outlier",
                                             *cfg["issues"]["no_outcome_test"])]
tests = {"response": (s, "response"), "irae_cat": (s, "irae_cat"),
         "irae_cat_evaluable": (s[s["response"] != "NE"], "irae_cat")}
assoc = []
for m in metrics:
    for name, (d, o) in tests.items():
        groups = [g[m].dropna().to_numpy() for _, g in d.groupby(o)]
        p = kruskal(*groups).pvalue if all(len(g) > 1 for g in groups) and d[m].nunique() > 1 else np.nan
        assoc.append({"metric": m, "outcome": name, "n_patients": int(d[m].notna().sum()), "kruskal_p": p,
                      **{f"median_{k}": g[m].median() for k, g in d.groupby(o)}})
assoc = pd.DataFrame(assoc)
ok = assoc["kruskal_p"].notna()
assoc.loc[ok, "bh_p"] = false_discovery_control(assoc.loc[ok, "kruskal_p"].to_numpy(), method="bh")
assoc = assoc[["metric", "outcome", "n_patients", "kruskal_p", "bh_p"] +
              [c for c in assoc.columns if c.startswith("median_")]]
assoc.round(4).to_csv(R3 / "sample_metric_vs_outcome.tsv", sep="\t", index=False)
written.append(str(R3 / "sample_metric_vs_outcome.tsv"))
metrics = [m for m in metrics if m not in cfg["issues"]["exclude_metrics"]]   # register rules only
z = robust_z(s[metrics])
zc = cfg["issues"]["sample_z"]
hits = {m: list(z.index[z[m].abs() > zc]) for m in metrics}

# %% Draft issue register
iss = []
def add(desc, evidence, affected, assoc_txt="", sample_level=True):
    iss.append({"id": f"I-{len(iss) + 1:03d}", "description": desc, "evidence": evidence, "severity": "to assess",
                "affected": ", ".join(affected) if sample_level else affected, "outcome_association": assoc_txt,
                "proposed_action": "to assess (04)", "status": "draft", "sample_level": sample_level})

def kw(m):
    a = assoc[assoc["metric"] == m].set_index("outcome")["kruskal_p"]
    return "Kruskal-Wallis p: " + ", ".join(f"{o} {a.get(o, np.nan):.3f}" for o in tests)

def val(m, h):
    return f"{s.loc[h, m]:.4g} (robust z {z.loc[h, m]:.1f})"

SRC_S = " (results/03_qc_batch/sample_qc_summary.tsv)"

# ambient RNA by marker lineage: raised on a signal = |robust z| above the cut-off on any of its metrics
signals = {k: [m for m in v if m in metrics] for k, v in cfg["issues"]["ambient_signals"].items()}
amb_m = [m for v in signals.values() for m in v]
raised = {h: [k for k, ms in signals.items() if any(h in hits[m] for m in ms)] for h in s.index}
core = [h for h in s.index if len(raised[h]) >= 2]
one = [h for h in s.index if len(raised[h]) == 1]
med_txt = " (cohort medians: " + ", ".join(f"{m} {s[m].median():.4g}" for m in amb_m) + ")"
if core:
    ev = "; ".join(f"{h}: " + ", ".join(f"{m} {val(m, h)}" for m in amb_m) for h in core) + med_txt
    add(f"High ambient RNA in {len(core)} samples (raised on >= 2 marker lineages: {', '.join(signals)})",
        ev + SRC_S, core, "; ".join(f"{m}: {kw(m)}" for m in amb_m) + "; by response: " +
        ", ".join(f"{r} {sum(s.loc[core, 'response'] == r)} of {sum(s['response'] == r)}" for r in resp))
if one:
    ev = "; ".join(f"{h} ({raised[h][0]}): " + ", ".join(f"{m} {val(m, h)}" for m in signals[raised[h][0]])
                   for h in one) + med_txt
    add(f"Ambient RNA raised on one marker lineage in {len(one)} samples", ev + SRC_S, one,
        "; ".join(f"{m}: {kw(m)}" for m in amb_m))
handled = set(amb_m)

# many RBCs: erythroid composition outliers (02) with a positive robust z; haemoglobin-high shown as evidence
comp = pd.read_csv(src["composition"], sep="\t")
ery_rows = comp[(comp["celltype"] == cfg["issues"]["rbc_celltype"]) & (comp["robust_z"] > 0)]
ery = ery_rows.set_index("sample_id")["proportion"]
rbc = sorted(ery.index, key=list(s.index).index)
if rbc:
    ev = "; ".join(f"{h}: erythroid {ery[h]:.1%} of the sample's cells (02 composition outlier), haemoglobin-high "
                   f"{s.loc[h, 'frac_cells_hb_high']:.2%} of all its cells" for h in rbc)
    own = [h for h in rbc if h not in core and "haemoglobin" in raised[h]]
    if own:
        ev += ("; also haemoglobin in non-RBC cells above the cohort, outside the high-ambient group (likely ambient "
               "RNA from the sample's own RBCs): " + ", ".join(own))
    add(f"Samples with many RBCs ({len(rbc)})", ev + SRC_S + " (results/02_data_summary/composition_outliers.tsv)",
        rbc)

# haemoglobin-high (all cells): only outliers not explained by the ambient or RBC entries get an entry
handled.add("frac_cells_hb_high")
left = [h for h in hits.get("frac_cells_hb_high", []) if h not in set(rbc) | set(core) | set(one)]
if left:
    add("Sample outlier in frac_cells_hb_high (not explained by RBC share or ambient RNA)",
        "; ".join(f"{h}: {val('frac_cells_hb_high', h)}" for h in left) + SRC_S, left, kw("frac_cells_hb_high"))

# other single-sample outliers, one entry per metric
for m in metrics:
    if m not in handled and hits[m]:
        add(f"Sample outlier in {m}", "; ".join(f"{h}: {s.loc[h, m]:.4g} (cohort median {s[m].median():.4g}, "
                                                f"robust z {z.loc[h, m]:.1f})" for h in hits[m]) + SRC_S,
            hits[m], kw(m))

# metrics associated with outcome (descriptive)
pthr = cfg["issues"]["outcome_p"]


def assoc_text(ms):
    a = assoc[assoc["metric"].isin(ms) & (assoc["kruskal_p"] < pthr)]
    return "; ".join(f"{r['metric']} by {r['outcome']}: p {r['kruskal_p']:.2g} (BH {r['bh_p']:.2g}), medians "
                     + ", ".join(f"{c[7:]} {r[c]:.4g}" for c in a.columns if c.startswith("median_") and pd.notna(r[c]))
                     for _, r in a.iterrows())


SRC_A = " (results/03_qc_batch/sample_metric_vs_outcome.tsv)"
malat = [m for m in metrics if m.startswith("median_frac_malat1")]
if assoc_text(malat):
    tsub = pd.read_csv(src["malat1_t"], sep="\t")
    ev = assoc_text(malat) + SRC_A + ". Within Immune_All_Low T-cell subsets, by response: " + "; ".join(
        f"{r['t_subset']} p {r['kruskal_p_response']:.2g}" for _, r in tsub.iterrows()) + \
        " (results/03_qc_batch/cell_qc/malat1_t_subsets.tsv)"
    add(f"MALAT1 fraction associated with outcome (descriptive, p < {pthr} uncorrected)", ev,
        "all samples (group difference)", sample_level=False)
for m in metrics:
    if m not in malat and assoc_text([m]):
        add(f"{m} associated with outcome (descriptive, p < {pthr} uncorrected)", assoc_text([m]) + SRC_A,
            "all samples (group difference)", kw(m), sample_level=False)

if s["mixture_flag"].any():
    hit = list(s.index[s["mixture_flag"]])
    add("Possible cross-sample mixture (sex-discordant cells)",
        "; ".join(f"{h}: {s.loc[h, 'frac_sex_discordant_cells']:.1%} of non-myeloid cells discordant with the sex call"
                  for h in hit) + " (results/03_qc_batch/identity/sex_mixture.tsv)", hit)
if not s["labels_consistent"].all():
    hit = list(s.index[~s["labels_consistent"]])
    add("Patient-level labels differ within a sample", "results/03_qc_batch/identity/label_consistency.tsv", hit)
for h, d in comp.drop(index=ery_rows.index).groupby("sample_id", sort=False):
    add("Composition outlier (from 02)", f"{h}: " + "; ".join(f"{c} {p:.1%}" for c, p in zip(d["celltype"], d["proportion"]))
        + " of the sample's cells (results/02_data_summary/composition_outliers.tsv)", [h])
reg = pd.DataFrame(iss)
reg.drop(columns="sample_level").to_csv(R3 / "issue_register.tsv", sep="\t", index=False)
written.append(str(R3 / "issue_register.tsv"))
log.info("draft issues: %d\n%s", len(reg), reg[["id", "description", "affected"]].to_string())

# samples x sample-level entries (0/1)
sl = reg[reg["sample_level"]]
mat = pd.DataFrame({r["id"]: s.index.isin(r["affected"].split(", ")).astype(int) for _, r in sl.iterrows()},
                   index=s.index)
mat.insert(0, "response", s["response"])
mat["n_issues"] = mat[list(sl["id"])].sum(axis=1)
mat.to_csv(R3 / "sample_issue_matrix.tsv", sep="\t")
written.append(str(R3 / "sample_issue_matrix.tsv"))
ids = list(sl["id"])
short = {r["id"]: f"{r['id']} {r['description'].split(' (')[0][:50]}" for _, r in sl.iterrows()}
fig, ax = plt.subplots(figsize=(0.45 * len(ids) + 3, 0.22 * len(mat) + 2.5))
ax.imshow(mat[ids].to_numpy(), aspect="auto", cmap=matplotlib.colors.ListedColormap(["#F2F2F2", "#B2182B"]),
          vmin=0, vmax=1)
ax.set_xticks(range(len(ids)), [short[i] for i in ids], rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(mat)), mat.index, fontsize=7)
for tl, s_ in zip(ax.get_yticklabels(), mat.index):
    tl.set_color(cfg["colours"]["response"].get(s["response"].get(s_), "k"))
ax.set_xticks(np.arange(-0.5, len(ids)), minor=True), ax.set_yticks(np.arange(-0.5, len(mat)), minor=True)
ax.grid(which="minor", color="w", lw=0.8), ax.tick_params(which="minor", length=0)
ax.set_title("Samples x sample-level register entries (red = sample affected); names coloured by response",
             fontsize=8, loc="left")
fig.tight_layout()
written += save(fig, R3 / "figures" / "sample_issue_matrix")

write_session_info(R3, "08_sample_qc_summary.py", inputs={str(p): md5sum(p) for p in src.values()}, outputs=written)
