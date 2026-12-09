"""Standard plots: UMAP scatter by category, per-group highlight panels, feature plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

GREY = "#D9D9D9"
EXPR_CMAP = LinearSegmentedColormap.from_list("grey_red", [GREY, "#F4A582", "#D6181E"])


def distinct_colours(n: int) -> list[str]:
    """Up to 102 visually distinct colours (scanpy's godsnot_102 palette)."""
    from scanpy.plotting.palettes import godsnot_102

    return list(godsnot_102[:n])


def save(fig: plt.Figure, out: str | Path, pdf: bool = True) -> list[str]:
    """Save as PNG (and PDF, points rasterised). Returns the written paths."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [out.with_suffix(".png")]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    if pdf:
        paths.append(out.with_suffix(".pdf"))
        fig.savefig(paths[1], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [str(p) for p in paths]


def _clean(ax: plt.Axes, title: str | None = None) -> None:
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel("UMAP1"), ax.set_ylabel("UMAP2")
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)


def umap_categorical(ax, xy: np.ndarray, labels: pd.Series, colours: dict[str, str], *,
                     title: str | None = None, size: float = 0.5, seed: int = 0,
                     legend_counts: bool = True, legend_cols: int = 1, legend_fontsize: float = 7) -> None:
    """Scatter of all cells coloured by a category. Cells are drawn in random order so that
    no group hides another."""
    labels = labels.astype(str).to_numpy()
    order = np.random.default_rng(seed).permutation(len(labels))
    cols = np.array([colours.get(lab, GREY) for lab in labels])
    ax.scatter(xy[order, 0], xy[order, 1], c=cols[order], s=size, linewidths=0, rasterized=True)
    counts = pd.Series(labels).value_counts()
    handles = [plt.Line2D([], [], marker="o", ls="", color=colours[k],
                          label=f"{k} (n={counts.get(k, 0):,})" if legend_counts else k)
               for k in colours if counts.get(k, 0) > 0]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
              fontsize=legend_fontsize, ncol=legend_cols, markerscale=1.2, handletextpad=0.2)
    _clean(ax, title)


def umap_highlight_grid(xy: np.ndarray, groups: pd.Series, *, order: list[str] | None = None,
                        colours: dict[str, str] | None = None, ncols: int = 7, size: float = 0.5,
                        n_background: int = 60000, seed: int = 0) -> plt.Figure:
    """One small UMAP per group: that group's cells in colour on a grey background."""
    groups = groups.astype(str).to_numpy()
    order = order or sorted(pd.unique(groups))
    rng = np.random.default_rng(seed)
    bg = rng.choice(len(groups), size=min(n_background, len(groups)), replace=False)
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.2 * nrows))
    for ax, g in zip(axes.ravel(), order):
        idx = np.where(groups == g)[0]
        ax.scatter(xy[bg, 0], xy[bg, 1], c=GREY, s=size * 0.5, linewidths=0, rasterized=True)
        ax.scatter(xy[idx, 0], xy[idx, 1], c=(colours or {}).get(g, "#D6181E"), s=size,
                   linewidths=0, rasterized=True)
        ax.set_title(f"{g}\n(n={len(idx):,})", fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes.ravel()[len(order):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def umap_feature(ax, xy: np.ndarray, values: np.ndarray, *, title: str, size: float = 0.5,
                 robust: bool = False, cbar_label: str | None = None) -> None:
    """Feature plot: grey (low) to red (high); highest-expressing cells drawn on top.
    Default scale 0 to the 99th percentile of non-zero values. `robust`: 1st to 99th percentile of all values
    (for metrics far from zero, such as log nUMI). `cbar_label`: draw a colour bar with this label."""
    order = np.argsort(values, kind="stable")
    if robust:
        vmin, vmax = np.quantile(values, [0.01, 0.99])
    else:
        vmin, vmax = 0, (np.quantile(values[values > 0], 0.99) if (values > 0).any() else 1.0)
    sc_ = ax.scatter(xy[order, 0], xy[order, 1], c=values[order], cmap=EXPR_CMAP, vmin=vmin, vmax=vmax,
                     s=size, linewidths=0, rasterized=True)
    if cbar_label:
        ax.figure.colorbar(sc_, ax=ax, shrink=0.7, label=cbar_label)
    _clean(ax)
    ax.set_xlabel(""), ax.set_ylabel("")
    ax.set_title(title, fontstyle="italic", fontweight="bold")


def paired_stacked_bars(paper: pd.DataFrame, samples: pd.DataFrame, links: pd.Series, *,
                        accepted: pd.Series | None = None, colours: dict[str, str] | None = None,
                        tick_labels: pd.Series | None = None, n_first: int | None = None,
                        patient_groups: pd.Series | None = None, group_colours: dict[str, str] | None = None) -> plt.Figure:
    """Paper bars (digitised Suppl. Fig. 1A) next to the bars of the sample linked to each paper patient.

    `paper`: paper patient x groups (rows sum to 1). `samples`: sample x the same groups. `links`:
    paper patient -> sample_id (patients without a link are skipped on the right). `accepted`:
    paper patient -> bool; unaccepted links are labelled with a trailing '?'.
    The bars are drawn in the row order of `paper`. `tick_labels`: paper patient -> axis label (default: the ID).
    `n_first`: a dashed line is drawn after this many bars (accepted | not accepted).
    `patient_groups`: paper patient -> group name (e.g. 'CR/mild_mod'), rows of `paper` ordered by it. Tick labels are
    coloured by group (`group_colours`) and dashed lines mark the group boundaries instead of `n_first`."""
    groups = list(paper.columns)
    colours = colours or dict(zip(groups, distinct_colours(len(groups))))
    fig, ax = plt.subplots(figsize=(max(8, 0.5 * len(paper) * 2), 4.5))
    for k, pid in enumerate(paper.index):
        for off, vals in [(-0.2, paper.loc[pid]), (0.2, samples.loc[links[pid]] if pid in links.index and pd.notna(links[pid]) else None)]:
            if vals is None:
                continue
            bottom = 0.0
            for g in groups:
                ax.bar(k + off, vals[g], 0.38, bottom=bottom, color=colours[g], linewidth=0,
                       label=g if k == 0 and off < 0 else None)
                bottom += vals[g]
    ticks = [f"{pid if tick_labels is None else tick_labels[pid]}{'' if accepted is None or accepted.get(pid, True) else '?'}"
             for pid in paper.index]
    if patient_groups is not None:
        gl = [patient_groups[p] for p in paper.index]
        for k in range(1, len(gl)):
            if gl[k] != gl[k - 1]:
                ax.axvline(k - 0.5, color="k", ls="--", lw=1)
    elif n_first is not None and 0 < n_first < len(paper):
        ax.axvline(n_first - 0.5, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(paper)), ticks, rotation=90)
    if patient_groups is not None:
        for lab, p in zip(ax.get_xticklabels(), paper.index):
            lab.set_color(group_colours[patient_groups[p]])
    ax.set_ylabel("proportion")
    ax.set_title("Per paper patient: left = paper Suppl. Fig. 1A, right = linked sample (CellTypist groups); ? = link not accepted", fontsize=9, loc="left")
    leg = ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    if patient_groups is not None:
        ax.add_artist(leg)
        ax.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=group_colours[g], label=g)
                           for g in dict.fromkeys(patient_groups[p] for p in paper.index)],
                  title="paper patient group\n(label colour)", bbox_to_anchor=(1.01, 0.45), loc="upper left",
                  frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig


def distance_heatmap(dist: pd.DataFrame, allowed: pd.DataFrame, links: pd.Series, *, row_labels: pd.Series,
                     col_labels: pd.Series, accepted: pd.Series, title: str = "",
                     row_groups: pd.Series | None = None, col_groups: pd.Series | None = None,
                     group_colours: dict[str, str] | None = None, by_group: bool = False) -> plt.Figure:
    """Samples x paper patients distance matrix. Forbidden pairs (response, irAE or sex mismatch) are grey;
    the chosen link of each sample is outlined. Accepted links come first, in paper-patient order, so the
    chosen pairs lie on the diagonal; a dashed line separates them from the not accepted ones.
    `links`: sample -> paper patient. `accepted`: sample -> bool. Labels: sample -> text, patient -> text.
    `row_groups` / `col_groups` (sample / patient -> group name) colour the axis labels with `group_colours`.
    `by_group`: order the samples by group (then by linked patient) and draw dashed lines at the group
    boundaries of the rows and the columns, instead of the accepted | not accepted split."""
    samples = sorted(dist.index, key=(lambda s: (row_groups[s], links[s])) if by_group
                     else (lambda s: (not accepted[s], links[s])))
    patients = [links[s] for s in samples]
    patients += [p for p in dist.columns if p not in patients]
    d = dist.loc[samples, patients].where(allowed.loc[samples, patients])
    fig, ax = plt.subplots(figsize=(0.32 * len(patients) + 3, 0.3 * len(samples) + 2))
    cmap = plt.get_cmap("viridis_r").copy()
    cmap.set_bad("#DDDDDD")
    im = ax.imshow(np.ma.masked_invalid(d.to_numpy(dtype=float)), cmap=cmap, aspect="auto")
    for i, s in enumerate(samples):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec="k", lw=1.5))
    if by_group:
        for k in range(1, len(samples)):
            if row_groups[samples[k]] != row_groups[samples[k - 1]]:
                ax.axhline(k - 0.5, color="k", ls="--", lw=1)
                ax.axvline(k - 0.5, color="k", ls="--", lw=1)
    else:
        n_acc = int(sum(bool(accepted[s]) for s in samples))
        if 0 < n_acc < len(samples):
            ax.axhline(n_acc - 0.5, color="k", ls="--", lw=1)
            ax.axvline(n_acc - 0.5, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(patients)), [col_labels[p] for p in patients], rotation=90, fontsize=7)
    ax.set_yticks(range(len(samples)), [row_labels[s] for s in samples], fontsize=7)
    ax.set_xlabel("paper patient (sex from the paper)")
    ax.set_ylabel("data sample (sex inferred from expression)")
    if row_groups is not None:
        for lab, sname in zip(ax.get_yticklabels(), samples):
            lab.set_color(group_colours[row_groups[sname]])
        for lab, pname in zip(ax.get_xticklabels(), patients):
            lab.set_color(group_colours[col_groups[pname]])
        fig.legend(handles=[plt.Line2D([], [], marker="s", ls="", color=c, label=g) for g, c in group_colours.items()],
                   title="response / irAE group\n(label colour)", loc="center left", bbox_to_anchor=(1.0, 0.5),
                   frameon=False, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.7, label="Aitchison distance (low = similar)")
    ax.set_title(title or ("Black box = chosen link; dashed = group boundaries" if by_group else
                           "Grey = pair not allowed; black box = chosen link; dashed = accepted | not accepted"),
                 fontsize=9, loc="left")
    return fig


def design_matrix(d: pd.DataFrame, rows: list[str], palettes: dict[str, dict[str, str]], *,
                  sample_col: str = "sample_id") -> plt.Figure:
    """Tile plot: one column per patient (in the order of `d`), one row per variable. Missing values
    (e.g. covariates of unlinked samples) are white with a cross."""
    fig, ax = plt.subplots(figsize=(0.28 * len(d) + 3, 0.38 * len(rows) + 1.5))
    offset = 0  # rows without a palette take consecutive colours, so no two rows share colours
    for i, var in enumerate(rows):
        pal = palettes.get(var, {})
        levels = [lv for lv in d[var].dropna().unique()]
        auto = {} if pal else dict(zip(levels, distinct_colours(offset + len(levels))[offset:]))
        offset += 0 if pal else len(levels)
        for j, val in enumerate(d[var]):
            if pd.isna(val):
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fc="white", ec=GREY, lw=0.5))
                ax.plot([j + 0.2, j + 0.8], [i + 0.2, i + 0.8], c=GREY, lw=0.6)
            else:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, fc=pal.get(val, auto.get(val, GREY)), ec="white", lw=0.8))
        # key to the right of the row: coloured square + level name
        x = len(d) + 0.5
        for lv in (list(pal) if pal else levels):
            if lv not in set(levels):
                continue
            ax.add_patch(plt.Rectangle((x, i + 0.25), 0.5, 0.5, fc=pal.get(lv, auto.get(lv, GREY)), clip_on=False))
            ax.text(x + 0.7, i + 0.5, str(lv), va="center", fontsize=6, clip_on=False)
            x += 0.7 + 0.32 * len(str(lv)) + 0.6
    ax.set_xlim(0, len(d)), ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(d)) + 0.5, d[sample_col], rotation=90, fontsize=7)
    ax.set_yticks(np.arange(len(rows)) + 0.5, rows, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    return fig


def count_heatmap(counts: pd.DataFrame, *, title: str, row_colours: pd.Series | None = None) -> plt.Figure:
    """Heatmap of cells per sample (rows) x cell type (columns), log10(n + 1), counts written in cells
    when the table is small enough to read."""
    v = np.log10(counts.to_numpy(dtype=float) + 1)
    fig, ax = plt.subplots(figsize=(max(6, 0.32 * counts.shape[1] + 3), max(4, 0.26 * counts.shape[0] + 1.5)))
    im = ax.imshow(v, aspect="auto", cmap="viridis")
    ax.set_xticks(range(counts.shape[1]), counts.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(counts.shape[0]), counts.index, fontsize=7)
    if row_colours is not None:
        for t, s in zip(ax.get_yticklabels(), counts.index):
            t.set_color(row_colours.get(s, "k"))
    if counts.shape[1] <= 30:
        for i in range(counts.shape[0]):
            for j in range(counts.shape[1]):
                ax.text(j, i, f"{int(counts.iat[i, j])}", ha="center", va="center", fontsize=4.5,
                        color="w" if v[i, j] < v.max() * 0.6 else "k")
    fig.colorbar(im, ax=ax, shrink=0.6, label="log10(cells + 1)")
    ax.set_title(title, fontsize=9, loc="left")
    return fig


def composition_strips(panels: list[tuple[str, pd.DataFrame, pd.Series]], groups: list[str],
                       colours: dict[str, str], *, seed: int = 0) -> plt.Figure:
    """Box + strip plots of per-patient proportions by group, one row per data source.

    `panels`: (title, proportions [patients x cell types], group per patient). Every panel uses the
    cell-type columns of the first panel, in that order. One point = one patient."""
    rng = np.random.default_rng(seed)
    cts = list(panels[0][1].columns)
    fig, axes = plt.subplots(len(panels), 1, figsize=(max(7, 0.9 * len(cts) * len(groups) / 3 + 2), 3.2 * len(panels)),
                             squeeze=False, sharey=True)
    w = 0.8 / len(groups)
    for ax, (title, props, grp) in zip(axes[:, 0], panels):
        for k, g in enumerate(groups):
            sel = (grp.reindex(props.index) == g).to_numpy()
            for c_i, ct in enumerate(cts):
                if ct not in props.columns or not sel.any():
                    continue
                x0 = c_i - 0.4 + w * (k + 0.5)
                vals = props.loc[sel, ct].to_numpy()
                ax.boxplot(vals, positions=[x0], widths=w * 0.8, showfliers=False, patch_artist=True,
                           boxprops=dict(facecolor=colours.get(g, GREY), alpha=0.45, lw=0.6),
                           medianprops=dict(color="k", lw=0.8), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
                ax.scatter(x0 + rng.uniform(-w * 0.25, w * 0.25, len(vals)), vals, s=6, c="k", zorder=3, linewidths=0)
        ax.set_xticks(range(len(cts)), cts, fontsize=8)
        ax.set_ylabel("proportion")
        ax.set_title(title, fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], marker="s", ls="", color=colours.get(g, GREY), label=g) for g in groups]
    axes[0, 0].legend(handles=handles, loc="upper right", frameon=False, fontsize=7)
    return fig


def cells_per_patient_bars(n_cells: pd.Series, groups: pd.Series, colours: dict[str, str], *,
                           min_cells: float, max_cells: float) -> plt.Figure:
    """Bar per patient (in the given order), coloured by group, with the flag limits as dashed lines."""
    fig, ax = plt.subplots(figsize=(0.28 * len(n_cells) + 2, 3.2))
    ax.bar(range(len(n_cells)), n_cells.to_numpy(), color=[colours.get(g, GREY) for g in groups.reindex(n_cells.index)])
    for y, lab in [(min_cells, f"min {min_cells:,.0f}"), (max_cells, f"{max_cells:,.0f}")]:
        ax.axhline(y, ls="--", lw=0.8, c="k")
        ax.text(len(n_cells) - 0.4, y, lab, ha="right", va="bottom", fontsize=7)
    ax.axhline(n_cells.median(), ls=":", lw=0.8, c="grey")
    ax.set_xticks(range(len(n_cells)), n_cells.index, rotation=90, fontsize=7)
    ax.set_ylabel("cells per patient")
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Line2D([], [], marker="s", ls="", color=c, label=g) for g, c in colours.items() if g in set(groups)]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=7)
    return fig


# --- step 03 QC plots -------------------------------------------------------------------------------------------
def per_sample_boxes(values: pd.Series, sample: pd.Series, order: list[str], colours: pd.Series, *, ylabel: str,
                     log: bool = False, title: str | None = None) -> plt.Figure:
    """One box per sample (cells as observations, no fliers), samples in `order`, boxes coloured per sample."""
    v = pd.Series(np.asarray(values), index=np.asarray(sample))
    data = [v.loc[[s]].to_numpy() if s in v.index else np.array([]) for s in order]
    fig, ax = plt.subplots(figsize=(0.28 * len(order) + 2, 3.2))
    bp = ax.boxplot(data, positions=range(len(order)), widths=0.7, showfliers=False, patch_artist=True,
                    medianprops=dict(color="k", lw=0.8))
    for patch, s in zip(bp["boxes"], order):
        patch.set_facecolor(colours.get(s, GREY)), patch.set_alpha(0.7)
    if log:
        ax.set_yscale("log")
    ax.set_xticks(range(len(order)), order, rotation=90, fontsize=7)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=9, loc="left")
    return fig


def sample_bars(table: pd.DataFrame, colours: pd.Series, *, ylabels: dict[str, str], title: str) -> plt.Figure:
    """One bar panel per column of a samples x metrics table (rows in plotting order), bars coloured per sample."""
    fig, axes = plt.subplots(len(table.columns), 1, figsize=(0.28 * len(table) + 2, 2.2 * len(table.columns)),
                             sharex=True, squeeze=False)
    for ax, c in zip(axes[:, 0], table.columns):
        ax.bar(range(len(table)), table[c].to_numpy(), color=[colours.get(s, GREY) for s in table.index])
        ax.set_ylabel(ylabels.get(c, c), fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xticks(range(len(table)), table.index, rotation=90, fontsize=7)
    axes[0, 0].set_title(title, fontsize=9, loc="left")
    return fig


def value_heatmap(values: pd.DataFrame, *, title: str, cbar_label: str, mask: pd.DataFrame | None = None,
                  row_colours: pd.Series | None = None, fmt: str = "{:.0f}", cmap: str = "viridis") -> plt.Figure:
    """Heatmap of a samples x columns table with values written in the cells; masked cells grey."""
    v = values.to_numpy(dtype=float)
    shown = np.ma.masked_where(mask.to_numpy() if mask is not None else np.isnan(v), v)
    fig, ax = plt.subplots(figsize=(max(5, 0.55 * values.shape[1] + 3), max(4, 0.26 * values.shape[0] + 1.5)))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(GREY)
    im = ax.imshow(shown, aspect="auto", cmap=cm)
    ax.set_xticks(range(values.shape[1]), values.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(values.shape[0]), values.index, fontsize=7)
    if row_colours is not None:
        for t, s in zip(ax.get_yticklabels(), values.index):
            t.set_color(row_colours.get(s, "k"))
    lo, hi = np.nanmin(v), np.nanmax(v)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.ma.is_masked(shown[i, j]) and np.isfinite(v[i, j]):
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=4.5,
                        color="w" if (v[i, j] - lo) < 0.6 * (hi - lo) else "k")
    fig.colorbar(im, ax=ax, shrink=0.6, label=cbar_label)
    ax.set_title(title, fontsize=9, loc="left")
    return fig


def hexbin_panels(panels: list[dict], *, ncols: int = 3, gridsize: int = 80) -> plt.Figure:
    """Hexbin density plots (log colour scale). Each panel: dict(x, y, title, xlabel, ylabel[, xlog, ylog])."""
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows), squeeze=False)
    for ax, p in zip(axes.ravel(), panels):
        hb = ax.hexbin(p["x"], p["y"], gridsize=gridsize, bins="log", mincnt=1, cmap="viridis",
                       xscale="log" if p.get("xlog") else "linear", yscale="log" if p.get("ylog") else "linear")
        fig.colorbar(hb, ax=ax, label="cells (log)")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(p["xlabel"], fontsize=8), ax.set_ylabel(p["ylabel"], fontsize=8)
        ax.set_title(p["title"], fontsize=8, loc="left")
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def clustered_z_heatmap(table: pd.DataFrame, annotations: pd.DataFrame, palettes: dict[str, dict[str, str]], *,
                        title: str, row_colours: pd.Series | None = None) -> plt.Figure:
    """Samples x metrics, z-scored by column, rows ordered by hierarchical clustering (average linkage,
    Euclidean); annotation columns drawn as colour strips on the left; sample names coloured by `row_colours`."""
    from scipy.cluster.hierarchy import leaves_list, linkage

    z = (table - table.mean()) / table.std(ddof=0).replace(0, np.nan)
    z = z.fillna(0)
    order = z.index[leaves_list(linkage(z.to_numpy(), "average"))] if len(z) > 2 else z.index
    z, ann = z.loc[order], annotations.reindex(order)
    na = ann.shape[1]
    fig, axes = plt.subplots(1, 2, figsize=(0.6 * table.shape[1] + 0.35 * na + 3, 0.26 * len(z) + 2),
                             gridspec_kw={"width_ratios": [0.35 * na, 0.6 * table.shape[1]]})
    rgb = np.array([[matplotlib.colors.to_rgb(palettes[c].get(str(v), GREY)) for c, v in row.items()]
                    for _, row in ann.iterrows()])
    axes[0].imshow(rgb, aspect="auto")
    axes[0].set_xticks(range(na), ann.columns, rotation=90, fontsize=7)
    axes[0].set_yticks(range(len(z)), z.index, fontsize=7)
    if row_colours is not None:
        for t, s in zip(axes[0].get_yticklabels(), z.index):
            t.set_color(row_colours.get(s, "k"))
    vmax = max(2.0, float(np.abs(z.to_numpy()).max()))
    im = axes[1].imshow(z.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1].set_xticks(range(z.shape[1]), z.columns, rotation=90, fontsize=7)
    axes[1].set_yticks([])
    fig.colorbar(im, ax=axes[1], shrink=0.6, label="z (by column)")
    handles = [plt.Line2D([], [], marker="s", ls="", color=col, label=f"{c}: {lv}")
               for c in ann.columns for lv, col in palettes[c].items() if lv in set(ann[c].astype(str))]
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.25, 1.0), frameon=False, fontsize=6)
    axes[0].set_title(title, fontsize=9, loc="left")
    return fig


def strips_by_group(table: pd.DataFrame, group: pd.Series, levels: list[str], colours: dict[str, str], *,
                    title: str, seed: int = 0, ncols: int | None = None) -> plt.Figure:
    """One panel per column of a samples x metrics table: box + points by group (one point = one patient).
    Panels in one row, or in rows of `ncols`."""
    rng = np.random.default_rng(seed)
    n = len(table.columns)
    nc = min(ncols or n, n)
    nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.2 * nc + 1, 3 * nr), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    g = group.reindex(table.index)
    for ax, c in zip(axes.ravel(), table.columns):
        for k, lv in enumerate(levels):
            vals = table.loc[g == lv, c].dropna().to_numpy()
            if not len(vals):
                continue
            ax.boxplot(vals, positions=[k], widths=0.6, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=colours.get(lv, GREY), alpha=0.45, lw=0.6),
                       medianprops=dict(color="k", lw=0.8))
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(vals)), vals, s=8, c="k", zorder=3, linewidths=0)
        ax.set_xticks(range(len(levels)), levels, rotation=45, fontsize=7)
        ax.set_title(c, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def sample_panels_vertical(panels: list[dict], order: list[str], colours: pd.Series, *, title: str,
                           max_cells: int = 3000, seed: int = 0) -> plt.Figure:
    """Panels side by side with samples on a shared y axis (in `order`, top to bottom), sample names coloured.
    Each panel: dict(kind="violin", values=Series of per-cell values, sample=Series of sample ids, xlabel[, log])
    or dict(kind="bar", values=Series indexed by sample, xlabel). Violins use at most `max_cells` random cells
    per sample (shape only; the median tick uses all cells). Samples with fewer than 2 distinct values get no
    violin; with `log`, non-positive values are left out."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels) + 1.5, 0.22 * len(order) + 1.5),
                             sharey=True, squeeze=False)
    pos = np.arange(len(order))[::-1]
    for ax, p in zip(axes[0], panels):
        if p["kind"] == "violin":
            by = pd.Series(np.asarray(p["values"], dtype=float)).groupby(np.asarray(p["sample"])).apply(np.asarray)
            vals = {s: by[s] if s in by.index else np.array([]) for s in order}
            if p.get("log"):   # log10; non-positive values cannot be shown on a log axis and are left out
                vals = {s: np.log10(x[x > 0]) for s, x in vals.items()}
            # a violin needs >= 2 distinct values; samples with fewer get only the median tick (or nothing)
            ok = [s for s in order if len(vals[s]) >= 2 and np.ptp(vals[s]) > 0]
            if ok:
                shown = [vals[s] if len(vals[s]) <= max_cells else rng.choice(vals[s], max_cells, replace=False)
                         for s in ok]
                parts = ax.violinplot(shown, positions=[pos[order.index(s)] for s in ok], vert=False, widths=0.8,
                                      showextrema=False)
                for b, s in zip(parts["bodies"], ok):
                    b.set_facecolor(colours.get(s, GREY)), b.set_alpha(0.75), b.set_edgecolor("none")
            med = [(np.median(vals[s]), pos[i]) for i, s in enumerate(order) if len(vals[s])]
            if med:
                ax.scatter(*zip(*med), marker="|", c="k", s=40, zorder=3)
            allv = np.concatenate([x for x in vals.values() if len(x)]) if med else np.array([0.0])
            if p.get("log"):
                ticks = np.arange(np.floor(allv.min()), np.ceil(allv.max()) + 1)
                ax.set_xticks(ticks, [f"{10 ** k:g}" for k in ticks])
        else:
            ax.barh(pos, p["values"].reindex(order).to_numpy(), color=[colours.get(s, GREY) for s in order])
        ax.set_xlabel(p["xlabel"], fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_yticks(pos, order, fontsize=7)
    for t, s in zip(axes[0, 0].get_yticklabels(), order):
        t.set_color(colours.get(s, "k"))
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    return fig
