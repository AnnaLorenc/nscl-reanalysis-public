"""Helpers for the Quarto step reports: show tables, figures and plots from `results/`, or a visible
'Not included in this version' box when the output has not been produced yet (so a report can be rendered before the real run).

Paths are relative to the report's folder (`reports/`). Nothing here computes results: plots are drawn
from the tables written by the analysis scripts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:  # inside Quarto/Jupyter
    from IPython.display import Markdown, display
except ImportError:  # plain Python (tests, scripts): print the markdown instead
    def Markdown(text):  # noqa: N802
        return text

    def display(obj):
        print(obj)


def placeholder(what: str, by: str) -> None:
    """Visible box in the rendered report."""
    display(Markdown(f'::: {{.callout-warning title="Not included in this version"}}\n{what}. '
                     f'Produced by `{by}`.\n:::'))


def _have(path, what: str, by: str) -> bool:
    if Path(path).exists():
        return True
    placeholder(what, by)
    return False


COLLAPSE_OVER = 10   # tables with more rows than this are shown in a closed box the reader can open

_TABLES = {"prefix": "", "n": 0}


def set_table_prefix(prefix: str) -> None:
    """Number the captions written by `table()` as 'Table <prefix><n>.' (e.g. '2.' gives Table 2.1, 2.2, ...)."""
    _TABLES.update(prefix=prefix, n=0)


def collapse_md(md: str, n_rows: int, collapse_over: int | None = COLLAPSE_OVER) -> str:
    """Wrap a markdown table in a closed Quarto callout when it has more than `collapse_over` rows."""
    if collapse_over is None or n_rows <= collapse_over:
        return md
    return f'\n::: {{.callout-note collapse="true" title="Table: {n_rows} rows (click to open)"}}\n\n{md}\n\n:::\n'


def table(path, *, what: str, by: str, columns: list[str] | None = None, head: int | None = None,
          sep: str = "\t", collapse_over: int | None = COLLAPSE_OVER) -> pd.DataFrame | None:
    """Show a TSV as a numbered markdown table (or a placeholder); long tables are collapsed.
    The caption is 'Table <prefix><n>. <what>' (prefix from `set_table_prefix`). Returns the DataFrame (None if missing)."""
    if not _have(path, what, by):
        return None
    df = pd.read_csv(path, sep=sep)
    shown = df[columns] if columns else df
    shown = shown.head(head) if head else shown
    _TABLES["n"] += 1
    display(Markdown(f"**Table {_TABLES['prefix']}{_TABLES['n']}.** {what}\n\n"
                     + collapse_md(shown.fillna("").to_markdown(index=False), len(shown), collapse_over)))
    return df


def figure(path, caption: str, *, by: str) -> None:
    """Show a saved figure (or a placeholder). Blank lines around the image keep it a captioned figure when
    several outputs of one cell are joined into one markdown block."""
    if _have(path, caption, by):
        display(Markdown(f"\n\n![{caption}]({path})\n\n"))


def _show(fig) -> None:
    display(fig)
    plt.close(fig)


def plot_top_genes(path, *, by: str, n: int = 25) -> None:
    """Bar plot of the most expressed genes (share of all counts)."""
    if not _have(path, "Bar plot of the most expressed genes", by):
        return
    d = pd.read_csv(path, sep="\t").head(n)
    fig, ax = plt.subplots(figsize=(7, 0.22 * n + 1))
    ax.barh(d["gene"][::-1], d["share_of_all_counts_pct"][::-1], color="#4C72B0")
    ax.set_xlabel("share of all counts (%)")
    ax.set_title(f"{n} most expressed genes")
    _show(fig)


def plot_expected_ranks(path, *, by: str) -> None:
    """Rank of genes normally near the top in PBMC data; missing genes are listed on the right."""
    if not _have(path, "Rank of genes normally near the top in PBMC data", by):
        return
    d = pd.read_csv(path, sep="\t")
    pres, miss = d[d["present"]], d[~d["present"]]
    fig, ax = plt.subplots(figsize=(7, 0.22 * max(len(pres), 1) + 1.5))
    ax.barh(pres["gene"][::-1], pres["rank"][::-1], color="#55A868")
    ax.set_xscale("log")
    ax.set_xlabel("rank by total counts (1 = most expressed; log scale)")
    ax.set_title("Expected top PBMC genes" + (f"; missing: {', '.join(miss['gene'])}" if len(miss) else ""),
                 fontsize=9, loc="left")
    _show(fig)


def plot_sex(path, *, by: str, margin: float | None = None) -> None:
    """XIST against chrY expression per sample, coloured by the sex call."""
    if not _have(path, "XIST against chrY expression per sample", by):
        return
    d = pd.read_csv(path, sep="\t")
    cols = {"female": "#C44E52", "male": "#4C72B0", "ambiguous": "#999999"}
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for call, g in d.groupby("sex_inferred"):
        ax.scatter(np.log10(g["chrY_cpm"] + 1), np.log10(g["xist_cpm"] + 1), label=f"{call} ({len(g)})",
                   color=cols.get(call, "#999999"))
    ax.set_xlabel("log10(chrY genes, cpm + 1)")
    ax.set_ylabel("log10(XIST, cpm + 1)")
    if margin is not None:
        ax.set_title(f"call: |log2 ratio| >= {margin}", fontsize=9, loc="left")
    ax.legend(frameon=False)
    _show(fig)


def plot_stacked_bars(path, columns: list[str], palette: dict[str, str], *, title: str, by: str) -> None:
    """Stacked bars of the columns of a proportions table (one bar per row)."""
    if not _have(path, title, by):
        return
    d = pd.read_csv(path, sep="\t")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    bottom = np.zeros(len(d))
    for c in columns:
        ax.bar(range(len(d)), d[c], bottom=bottom, color=palette[c], label=c, width=0.85, linewidth=0)
        bottom += d[c].to_numpy()
    ax.set_xticks(range(len(d)), d.iloc[:, 0], rotation=90, fontsize=7)
    ax.set_title(title, fontsize=9, loc="left")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False, fontsize=7)
    _show(fig)


def plot_link_margins(path, threshold: float, *, by: str) -> None:
    """Margin of every link (sorted), with the acceptance threshold."""
    if not _have(path, "Margin of each link", by):
        return
    d = pd.read_csv(path, sep="\t").sort_values("link_margin")
    m = d["link_margin"].replace(np.inf, np.nan)
    colours = d["link_method"].map({"unique-by-group": "#8172B2", "sex+group": "#CCB974",
                                    "proportions": "#55A868", "decision": "#4C72B0", "unresolved": "#C44E52"})
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(range(len(d)), m.fillna(m.max() if m.notna().any() else 0), color=colours)
    ax.axhline(threshold, color="k", ls="--", lw=1)
    ax.set_xticks(range(len(d)), d.iloc[:, 0], rotation=90, fontsize=7)
    ax.set_ylabel("link margin")
    present = [k for k in ["unique-by-group", "sex+group", "proportions", "decision", "unresolved"] if k in set(d["link_method"])]
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colours[d["link_method"] == k].iloc[0], label=k) for k in present],
              frameon=False, fontsize=7, loc="upper left")
    ax.set_title("bars with no alternative (forced by group or sex) are drawn at the maximum; dashed = acceptance threshold",
                 fontsize=8, loc="left")
    _show(fig)


def plot_matrix_heatmap(path, *, title: str, by: str, index_col: int = 0, fmt: str = "{:.2f}",
                        annotate: bool = False) -> None:
    """Heatmap of a TSV matrix (rows x columns)."""
    if not _have(path, title, by):
        return
    d = pd.read_csv(path, sep="\t", index_col=index_col)
    fig, ax = plt.subplots(figsize=(max(5, 0.35 * d.shape[1] + 2), max(3, 0.25 * d.shape[0] + 1.5)))
    im = ax.imshow(d.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    ax.set_xticks(range(d.shape[1]), d.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(d.shape[0]), d.index, fontsize=7)
    if annotate:
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                if pd.notna(d.iat[i, j]):
                    ax.text(j, i, fmt.format(d.iat[i, j]), ha="center", va="center", fontsize=6, color="w")
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(title, fontsize=9, loc="left")
    _show(fig)


def link_checks(path, expected: dict[str, str], *, by: str) -> None:
    """Table: known or by-eye links against the assignment."""
    if not _have(path, "Check of known and by-eye links", by):
        return
    links = pd.read_csv(path, sep="\t", index_col=0)
    rows = [{"sample": s, "expected": p, "assigned": links.loc[s, "paper_patient_id"],
             "agree": "yes" if links.loc[s, "paper_patient_id"] == p else "NO",
             "link_method": links.loc[s, "link_method"]} for s, p in expected.items()]
    display(Markdown(pd.DataFrame(rows).to_markdown(index=False)))


def link_run_differences(path, *, by: str) -> None:
    """Summary of the proportions-only run against the constrained run, then the samples linked differently."""
    if not _have(path, "Comparison of the two linking runs", by):
        return
    d = pd.read_csv(path, sep="\t")
    diff = d[~d["same"]]
    lines = [f"- Same paper patient in both runs: **{int(d['same'].sum())} of {len(d)}** samples.",
             f"- Proportions-only links that disagree with the paper table: response "
             f"**{int((~d['response_agree']).sum())}**, irAE **{int((~d['irae_agree']).sum())}**, "
             f"sex **{int((d['sex_agree'] == 'NO').sum())}**."]
    display(Markdown("\n".join(lines)))
    if len(diff):
        display(Markdown(diff.to_markdown(index=False)))


def session_table(logdir) -> None:
    """Script, date, git commit and number of inputs from the `*.session.json` files."""
    files = sorted(Path(logdir).glob("*.session.json"))
    if not files:
        placeholder("Session logs of the scripts", "each analysis script (written at the end of a run)")
        return
    rows = []
    for f in files:
        r = json.loads(f.read_text())
        rows.append({"script": r["script"], "date_utc": r["date_utc"], "git_commit": r["git_commit"],
                     "inputs": len(r["inputs"]), "outputs": len(r["outputs"])})
    display(Markdown(pd.DataFrame(rows).to_markdown(index=False)))
