"""Report helpers: a placeholder when an output is missing, the content when it exists."""

import numpy as np
import pandas as pd

from nsclc_pbmc import report as rp


def _capture(monkeypatch):
    shown = []
    # str without IPython; IPython's Markdown object (text in .data) when IPython is installed
    monkeypatch.setattr(rp, "display", lambda obj: shown.append(
        obj if isinstance(obj, str) else obj.data if isinstance(getattr(obj, "data", None), str) else "FIGURE"))
    return shown


def test_missing_outputs_give_placeholders(monkeypatch, tmp_path):
    shown = _capture(monkeypatch)
    assert rp.table(tmp_path / "nope.tsv", what="A table", by="script.py") is None
    rp.figure(tmp_path / "nope.png", "A figure", by="script.py")
    rp.plot_sex(tmp_path / "nope.tsv", by="script.py")
    rp.session_table(tmp_path)
    assert len(shown) == 4 and all("Not included in this version" in s for s in shown)
    assert "script.py" in shown[0]


def test_existing_table_and_figure_are_shown(monkeypatch, tmp_path):
    shown = _capture(monkeypatch)
    f = tmp_path / "t.tsv"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_csv(f, sep="\t", index=False)
    rp.set_table_prefix("")
    df = rp.table(f, what="T", by="s.py", columns=["a"], head=1)
    assert len(df) == 2 and "Not included in this version" not in shown[0]
    assert shown[0].startswith("**Table 1.** T")
    body = shown[0].split("\n", 1)[1]
    assert "x" not in body and "2" not in body  # only column a, only the first row
    png = tmp_path / "f.png"
    png.write_bytes(b"x")
    rp.figure(png, "cap", by="s.py")
    assert shown[-1].strip().startswith("![cap](")


def test_tables_are_numbered_and_long_ones_collapsed(monkeypatch, tmp_path):
    shown = _capture(monkeypatch)
    small, big = tmp_path / "s.tsv", tmp_path / "b.tsv"
    pd.DataFrame({"a": range(3)}).to_csv(small, sep="\t", index=False)
    pd.DataFrame({"a": range(25)}).to_csv(big, sep="\t", index=False)
    rp.set_table_prefix("2.")
    rp.table(small, what="Small", by="s.py")
    rp.table(big, what="Big", by="s.py")
    assert shown[0].startswith("**Table 2.1.** Small") and "collapse" not in shown[0]
    assert shown[1].startswith("**Table 2.2.** Big")
    assert 'collapse="true"' in shown[1] and "25 rows" in shown[1]
    assert rp.collapse_md("x", 25, None) == "x"   # collapsing can be switched off


def test_plots_draw_from_small_tables(monkeypatch, tmp_path):
    shown = _capture(monkeypatch)
    pd.DataFrame({"gene": ["A", "B"], "share_of_all_counts_pct": [2.0, 1.0], "rank": [1, 2],
                  "present": [True, False]}).to_csv(tmp_path / "g.tsv", sep="\t", index=False)
    rp.plot_top_genes(tmp_path / "g.tsv", by="s.py")
    rp.plot_expected_ranks(tmp_path / "g.tsv", by="s.py")
    pd.DataFrame({"sample_id": ["a", "b", "c"], "xist_cpm": [900.0, 0, 5], "chrY_cpm": [0, 300.0, 5],
                  "sex_inferred": ["female", "male", "ambiguous"]}).to_csv(tmp_path / "s.tsv", sep="\t", index=False)
    rp.plot_sex(tmp_path / "s.tsv", by="s.py", margin=2)
    pd.DataFrame({"id": ["a", "b"], "link_margin": [np.inf, 1.5],
                  "link_method": ["unique-by-group", "proportions"]}).to_csv(tmp_path / "l.tsv", sep="\t", index=False)
    rp.plot_link_margins(tmp_path / "l.tsv", 1.0, by="s.py")
    pd.DataFrame({"s": ["a", "b"], "x": [0.1, 0.9], "y": [0.9, 0.1]}).to_csv(tmp_path / "p.tsv", sep="\t", index=False)
    rp.plot_stacked_bars(tmp_path / "p.tsv", ["x", "y"], {"x": "#aaaaaa", "y": "#333333"}, title="t", by="s.py")
    rp.plot_matrix_heatmap(tmp_path / "p.tsv", title="h", by="s.py")
    assert shown == ["FIGURE"] * 6


def test_link_checks(monkeypatch, tmp_path):
    shown = _capture(monkeypatch)
    pd.DataFrame({"sample_id": ["a", "b"], "paper_patient_id": ["P01", "P03"],
                  "link_method": ["unique-by-group", "proportions"]}).to_csv(tmp_path / "l.tsv", sep="\t", index=False)
    rp.link_checks(tmp_path / "l.tsv", {"a": "P01", "b": "P02"}, by="s.py")
    assert "yes" in shown[0] and "NO" in shown[0]


def test_link_run_differences_counts_and_lists_changed(monkeypatch, tmp_path):
    shown = _capture(monkeypatch)
    f = tmp_path / "cmp.tsv"
    pd.DataFrame({"sample_id": ["a", "b", "c"], "constrained": ["P1", "P2", "P3"],
                  "proportions_only": ["P1", "P3", "P2"], "response_agree": [True, True, False],
                  "irae_agree": [True, True, True], "sex_agree": ["yes", "NO", "yes"],
                  "same": [True, False, False]}).to_csv(f, sep="\t", index=False)
    rp.link_run_differences(f, by="s.py")
    assert "**1 of 3**" in shown[0] and "response **1**" in shown[0] and "sex **1**" in shown[0]
    assert "b" in shown[1] and "| a " not in shown[1]  # only the changed samples are listed
