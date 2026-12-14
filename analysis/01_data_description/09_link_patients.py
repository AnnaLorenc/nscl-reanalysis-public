# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python (scpbmc)
#     name: scpbmc
# ---

# %% [markdown]
# # 01.9 Link data samples to paper patient IDs (sex + cell-type proportions)
# Candidates for each sample: same response, same irAE category (DR_KYG: both possible categories, D-003),
# same sex where the sex call is clear. Within these, a one-to-one assignment (Hungarian) minimises the total
# Aitchison distance between the paper's bars (Suppl. Fig. 1A, digitised in step 08) and the sample's CellTypist
# proportions, grouped by the mapping table in `config.link.mapping`.
# Inputs: `patients.tsv`, `patients_paper.tsv`, `sex_calls.tsv` (step 07), `suppfig1A_proportions.tsv` (step 08),
# `annotation/counts_sample_x_<model>.tsv` (step 04).
# Outputs: `data/metadata/patients_links.tsv` (constrained run) and in `results/01_data_description/patient_link/`:
# `constrained/` (`distance_matrices/`, `distance_matrix_all.tsv`, `link_comparison.{png,pdf}`, `distance_heatmap.{png,pdf}`),
# `proportions_only/` (same files plus `links_proportions_only.tsv`; no response / irAE / sex filter, those are
# reported afterwards) and `links_constrained_vs_proportions_only.tsv`.

# %%
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nsclc_pbmc.composition import aitchison_matrix, assign, assignment_margins, group_proportions, renormalise
from nsclc_pbmc.io import md5sum
from nsclc_pbmc.plotting import distance_heatmap, paired_stacked_bars, save
from nsclc_pbmc.utils import get_logger, load_config, path, set_seed, write_session_info

cfg = load_config()
set_seed(cfg["seed"])
log = get_logger("09_link_patients")
lk = cfg["link"]
R01 = path(cfg["outputs"]["results_01"])
out_dir = R01 / "patient_link"  # constrained/ and proportions_only/ below, plus the comparison table

p_samples = path(cfg["outputs"]["patients"])
p_paper = path(cfg["inputs"]["patients_paper"])
p_sex = path(cfg["outputs"]["sex_calls"])
p_bars = path(cfg["outputs"]["suppfig1A_proportions"])
p_counts = R01 / "annotation" / f"counts_sample_x_{lk['celltypist_model']}.tsv"
p_map = path(cfg["inputs"]["celltype_mapping"])
out_links = path(cfg["outputs"]["patients_links"])

samples = pd.read_csv(p_samples, sep="\t").set_index("sample_id")
paper = pd.read_csv(p_paper, sep="\t").set_index("paper_patient_id")
bars = pd.read_csv(p_bars, sep="\t").set_index("paper_patient_id")
counts = pd.read_csv(p_counts, sep="\t", index_col=0)
mapping = pd.read_csv(p_map, sep="\t")
sex = pd.read_csv(p_sex, sep="\t", index_col=0) if p_sex.exists() else None
if sex is None:
    log.warning("no sex calls (%s): linking without the sex filter", p_sex)

# %% Comparable groups on both sides
weights = mapping.set_index("group")["weight"].to_dict()
paper_props = pd.DataFrame({
    g: bars[[t.strip() for t in row.author_types.split(";")]].sum(axis=1)
    for g, row in mapping.drop_duplicates("group").set_index("group").iterrows()
})
paper_props = renormalise(paper_props)  # author types in no group (e.g. "low") are dropped here
sample_props = group_proportions(counts.loc[samples.index], mapping, lk["celltypist_model"])
sample_props = sample_props[paper_props.columns]
log.info("groups: %s", ", ".join(paper_props.columns))

# %% Distances (samples x paper patients)
dist = aitchison_matrix(sample_props, paper_props, pseudo=lk["pseudo"], weights=weights)

# %% Sex labels from both sources: paper (Fig. 1B) | data (XIST / chrY), "?" = not called
sex_data = (sex["sex_inferred"].map({"male": "M", "female": "F"}).reindex(samples.index).fillna("?")
            if sex is not None else pd.Series("?", index=samples.index))
sex_paper = paper["sex"].fillna("?")
# Group of each sample / paper patient (response/irAE category): colours the axis labels in the figures
group_s = samples["response"] + "/" + samples["irae_cat"]
group_p = paper["response"] + "/" + paper["irae_cat"]
group_names = sorted(set(group_s) | set(group_p))
_cmap = plt.get_cmap("tab10" if len(group_names) <= 10 else "tab20")  # dark enough to read as label colour
group_colours = {g: matplotlib.colors.to_hex(_cmap(i)) for i, g in enumerate(group_names)}
irae_alt = {"non": "none"}  # SampleID flag 'non' means no irAE (DR_KYG is the known case, D-003)
written = []


def link_variant(use_sex: bool, use_group: bool, out_dir, out_table):
    """Assignment with or without the response/irAE filter (use_group) and the sex filter (use_sex). With both
    off, the link rests on the cell proportions alone, and response, irAE and sex are only reported
    afterwards (columns `*_agree`). Writes the link table, distance matrices and figures into out_dir."""
    (out_dir / "distance_matrices").mkdir(parents=True, exist_ok=True)
    tag = ("proportions only (group and sex = annotations)" if not (use_sex or use_group)
           else "group + sex filter" if use_sex and use_group else "partial filter")
    # Which pairs are allowed: response, irAE category, (sex)
    allowed = pd.DataFrame(False, index=dist.index, columns=dist.columns)
    n_group, n_group_sex = {}, {}
    for s, row in samples.iterrows():
        irae = {row["irae_cat"]}
        if row.get("irae_flag_SampleID") in irae_alt:
            irae.add(irae_alt[row["irae_flag_SampleID"]])
        ok = (paper["response"] == row["response"]) & paper["irae_cat"].isin(irae)
        if not use_group:
            ok = pd.Series(True, index=paper.index)
        n_group[s] = int(ok.sum())
        if use_sex and sex_data[s] in ("M", "F"):
            ok = ok & (paper["sex"] == sex_data[s])
        n_group_sex[s] = int(ok.sum())
        allowed.loc[s, ok[ok].index] = True
    log.info("[%s] samples with exactly one candidate by group: %d; by group + sex: %d", tag,
             sum(v == 1 for v in n_group.values()), sum(v == 1 for v in n_group_sex.values()))

    # Assignment and margins
    chosen, total = assign(dist, allowed)
    res = assignment_margins(dist, allowed)
    log.info("[%s] total distance of the assignment: %.3f", tag, total)

    # Link table
    links = pd.DataFrame(index=samples.index)
    links["paper_patient_id"] = chosen
    links["assigned_irae_cat"] = paper.loc[chosen.values, "irae_cat"].values
    links["link_distance"] = res["distance"]
    links["link_margin"] = res["margin"]
    links["n_candidates_group"] = pd.Series(n_group)
    links["n_candidates_group_sex"] = pd.Series(n_group_sex)
    links["link_method"] = np.where(links["n_candidates_group"] == 1, "unique-by-group",
                                    np.where(links["n_candidates_group_sex"] == 1, "sex+group",
                                             np.where(links["link_margin"] >= lk["accept_min_margin"],
                                                      "proportions", "unresolved")))
    forced = use_sex or use_group
    if forced:  # links accepted by decision (config link.accept_by_decision), reason in link_note
        dec = pd.Series(lk.get("accept_by_decision") or {}, dtype=object)
        undecided = links.index.isin(dec.index) & (links["link_method"] == "unresolved")
        links["link_note"] = dec.reindex(links.index).where(undecided, "")
        links.loc[undecided, "link_method"] = "decision"
    links["accepted"] = links["link_method"] != "unresolved"
    if not forced:  # nothing forced and no threshold: judge each link by its margin and the agreement columns
        links["link_method"] = "proportions_only"
        links = links.drop(columns="accepted")
    acc = links["accepted"] if forced else pd.Series(True, index=links.index)  # for the figures only
    links["sex_paper_of_link"] = paper.loc[chosen.values, "sex"].values
    # Annotations: does the linked paper patient agree with the sample on what was not forced?
    links["response_agree"] = (samples["response"].values == paper.loc[chosen.values, "response"].values)
    links["irae_agree"] = [paper.loc[p, "irae_cat"] in ({samples.loc[s, "irae_cat"]}
                           | ({irae_alt[samples.loc[s, "irae_flag_SampleID"]]}
                              if samples.loc[s, "irae_flag_SampleID"] in irae_alt else set()))
                           for s, p in chosen.items()]
    links["sex_agree"] = ["not called" if sex_data[s] == "?" else
                          ("yes" if paper.loc[p, "sex"] == sex_data[s] else "NO") for s, p in chosen.items()]
    if sex is not None:
        links = links.join(sex[["sex_inferred", "sex_call_confidence"]])
    links.round(4).to_csv(out_table, sep="\t")
    log.info("[%s] link methods:\n%s", tag, links["link_method"].value_counts().to_string())
    if not forced:
        log.info("[%s] link margin: min %.3f, median %.3f", tag, links["link_margin"].min(), links["link_margin"].median())
    out = [str(out_table)]

    # Checks against known / by-eye links
    for sid, pid in lk["expected"].items():
        got = links.loc[sid, "paper_patient_id"]
        log.info("[%s] check %-12s expected %s got %s %s", tag, sid, pid, got, "OK" if got == pid else "DIFFERENT")
    for sid in samples.index[samples["irae_flag_SampleID"].eq("non") & samples["irae_cat"].ne("none")]:
        log.info("[%s] %s: data irAE %s, flag non; assigned %s (irAE %s)", tag, sid, samples.loc[sid, "irae_cat"],
                 links.loc[sid, "paper_patient_id"], links.loc[sid, "assigned_irae_cat"])

    # Distance matrices per block (response x irAE category of the sample), candidates only
    for (resp, irae), blk in samples.groupby(["response", "irae_cat"]):
        cols = allowed.loc[blk.index].any(axis=0)
        m = dist.loc[blk.index, cols[cols].index].where(allowed.loc[blk.index, cols[cols].index])
        f = out_dir / "distance_matrices" / f"block_{resp}_{irae}.tsv"
        m.round(4).to_csv(f, sep="\t")
        out.append(str(f))
    f = out_dir / "distance_matrix_all.tsv"
    dist.round(4).to_csv(f, sep="\t")
    out.append(str(f))

    # Comparison figure: paper bars next to the linked sample's bars. Forced groups: accepted links first,
    # dashed line before the unresolved ones. Not forced: ordered by the paper patient's group, dashed lines
    # between groups; `*` marks a link whose sample is in another response / irAE group than the paper patient.
    by_paper = links.reset_index().set_index("paper_patient_id")
    by_paper["accepted"] = acc.values
    if use_group:
        order = (list(by_paper.index[by_paper["accepted"]].sort_values())
                 + list(by_paper.index[~by_paper["accepted"]].sort_values()))
    else:
        order = sorted(by_paper.index, key=lambda p: (group_p[p], p))
    def tick_text(p):
        sid = by_paper.loc[p, "sample_id"]
        t = f"{p} {sex_paper[p]}|{sex_data[sid]}"
        if not use_group:  # nothing forced: flag a group disagreement and show the margin
            t += ("" if group_s[sid] == group_p[p] else "*") + f" m={by_paper.loc[p, 'link_margin']:.1f}"
        return t

    tick = pd.Series({p: tick_text(p) for p in order})
    fig = paired_stacked_bars(paper_props.loc[order], sample_props, by_paper["sample_id"],
                              accepted=by_paper["accepted"], tick_labels=tick,
                              n_first=int(by_paper["accepted"].sum()) if use_group else None,
                              patient_groups=group_p, group_colours=group_colours)
    fig.axes[0].set_xlabel("paper patient, sex paper|data" + ("" if use_group else "; * = sample in another response/irAE group"))
    fig.axes[0].set_title(f"{tag}. Left = paper Suppl. Fig. 1A, right = linked sample (CellTypist groups); "
                          + ("? = link not accepted" if use_group else "m = link margin"), fontsize=9, loc="left")
    out += save(fig, out_dir / "link_comparison")

    # Heatmap of the distances (samples x paper patients), chosen links outlined, labels coloured by group
    if use_group:
        row_labels = pd.Series({s: f"{s} {sex_data[s]}" for s in samples.index})
        col_labels = pd.Series({p: f"{p} {sex_paper[p]}" for p in dist.columns})
    else:  # nothing is forced, so show what the pair has to agree on
        row_labels = pd.Series({s: f"{s} {sex_data[s]} {group_s[s]} m={links.loc[s, 'link_margin']:.1f}"
                                for s in samples.index})
        col_labels = pd.Series({p: f"{p} {sex_paper[p]} {group_p[p]}" for p in dist.columns})
    fig = distance_heatmap(dist, allowed, links["paper_patient_id"], row_labels=row_labels, col_labels=col_labels,
                           accepted=acc, row_groups=group_s, col_groups=group_p,
                           group_colours=group_colours, by_group=not use_group,
                           title=("Grey = pair not allowed; black box = chosen link; dashed = accepted | not accepted"
                                  if use_group else
                                  "Proportions only. Black box = chosen link; dashed = group boundaries; m = link margin"))
    out += save(fig, out_dir / "distance_heatmap")
    return links, out


# %% Main variant: response, irAE category and sex are hard filters (written to data/metadata/patients_links.tsv)
links, w = link_variant(True, True, out_dir / "constrained", out_links)
written += w

# %% Sensitivity variant: cell proportions only. The paper table (response, irAE, sex; read from the figure and
# supplement) may contain errors, so these are not forced; agreement is reported afterwards.
links_f, w = link_variant(False, False, out_dir / "proportions_only", out_dir / "proportions_only" / "links_proportions_only.tsv")
written += w
cmp = pd.DataFrame({"constrained": links["paper_patient_id"], "proportions_only": links_f["paper_patient_id"],
                    "margin_constrained": links["link_margin"], "margin_proportions_only": links_f["link_margin"],
                    "response_agree": links_f["response_agree"], "irae_agree": links_f["irae_agree"],
                    "sex_from_metadata": links_f["sex_paper_of_link"], "sex_from_expr": sex_data,
                    "sex_agree": links_f["sex_agree"]})
cmp["same"] = cmp["constrained"] == cmp["proportions_only"]
f = out_dir / "links_constrained_vs_proportions_only.tsv"
cmp.round(4).to_csv(f, sep="\t")
written.append(str(f))
log.info("samples linked differently by proportions only: %d\n%s", int((~cmp["same"]).sum()),
         cmp.loc[~cmp["same"], ["constrained", "proportions_only", "response_agree", "irae_agree", "sex_agree"]].to_string())
log.info("proportions-only links that disagree on response / irAE / sex: %d / %d / %d",
         int((~links_f["response_agree"]).sum()), int((~links_f["irae_agree"]).sum()), int((links_f["sex_agree"] == "NO").sum()))

write_session_info(R01, "09_link_patients.py",
                   inputs={str(p): md5sum(p) for p in (p_samples, p_paper, p_bars, p_counts, p_map)},
                   outputs=written)
log.info("wrote %s", out_links)
