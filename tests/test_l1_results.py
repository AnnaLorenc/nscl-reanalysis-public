"""Tests for l1_results.py on small fake L1 layouts (no real data)."""

import pandas as pd
import pytest

from nsclc_pbmc.l1_results import discover, find_variants, infer_contrast

LAYERS = {"L1d": "de_layer", "L1b": "comp_layer"}


def make_layout(tmp_path, contrast="x_vs_y", models=("m_a", "m_b"), slugs=None, files=True, contrast_col=True):
    """l1/<lev>_min50/de_layer/{summary, <lev>/de_pydeseq2_*}, pb/<lev>/index.tsv; names deliberately not real."""
    slugs = slugs or {"Type One": "t1", "Type One Sub": "t1_sub"}
    lev = "LevelA"
    de = tmp_path / "l1" / f"{lev}_min50" / LAYERS["L1d"] / lev
    de.mkdir(parents=True)
    (tmp_path / "pb" / lev).mkdir(parents=True)
    pd.DataFrame({"cell_type": list(slugs), "slug": list(slugs.values())}).to_csv(
        tmp_path / "pb" / lev / "index.tsv", sep="\t", index=False)
    rows = [{"level": lev, "cell_type": ct, "n_y": 5, "n_x": 4, "model": m, "n_genes": 10, "status": "ok",
             "n_padj_lt_alpha": 0, "n_up": 0, "n_down": 0} for ct in slugs for m in models]
    summ = pd.DataFrame(rows)
    if contrast_col:
        summ.insert(0, "contrast", contrast)
    summ.to_csv(de.parent / "de_summary_pydeseq2.tsv", sep="\t", index=False)
    if files:
        for s in slugs.values():
            for m in models:
                (de / f"de_pydeseq2_{s}_{contrast}_{m}.tsv").write_text("gene\tstat\nG1\t1.0\n")
    return tmp_path / "l1", tmp_path / "pb", de


def test_discover_names_from_files(tmp_path):
    l1, pb, de = make_layout(tmp_path)
    (de / "de_permutation_stats_t1_m_a.parquet").write_bytes(b"x")
    out = discover(l1, pb, LAYERS)
    de_rows = out[out["kind"] == "de"]
    assert set(de_rows["contrast"]) == {"x_vs_y"} and set(de_rows["model"]) == {"m_a", "m_b"}
    assert set(de_rows["slug"]) == {"t1", "t1_sub"} and de_rows["present"].all()
    assert de_rows["min_cells"].eq(50).all() and {"n_x", "n_y"} <= set(out.columns)
    perm = out[out["kind"] == "perm_stats"].set_index(["slug", "model"])["present"]
    assert perm[("t1", "m_a")] and not perm[("t1", "m_b")]          # optional input: reported, not required
    assert not out.loc[out["kind"] == "L1b", "present"].iloc[0]


def test_slug_prefix_does_not_confuse_contrast(tmp_path):
    # slug t1 is a prefix of t1_sub: de_pydeseq2_t1_sub_x_vs_y_m_a.tsv must not give contrast "sub_x_vs_y"
    l1, pb, _ = make_layout(tmp_path, contrast_col=False)
    out = discover(l1, pb, LAYERS, with_md5=False)
    assert set(out["contrast"]) == {"x_vs_y"}


def test_missing_de_file_is_an_error(tmp_path):
    l1, pb, de = make_layout(tmp_path)
    (de / "de_pydeseq2_t1_x_vs_y_m_b.tsv").unlink()
    with pytest.raises(ValueError, match="contrast not identifiable"):
        discover(l1, pb, LAYERS)


def test_two_contrast_candidates_is_an_error():
    rows = pd.DataFrame({"slug": ["t1"], "model": ["m_a"]})
    files = ["de_pydeseq2_t1_c1_m_a.tsv", "de_pydeseq2_t1_c2_m_a.tsv"]
    with pytest.raises(ValueError, match="candidates"):
        infer_contrast(rows, files)


def test_contrast_column_must_match_files(tmp_path):
    l1, pb, _ = make_layout(tmp_path)
    s = l1 / "LevelA_min50" / LAYERS["L1d"] / "de_summary_pydeseq2.tsv"
    pd.read_csv(s, sep="\t").assign(contrast="other").to_csv(s, sep="\t", index=False)
    with pytest.raises(ValueError, match="contrast column"):
        discover(l1, pb, LAYERS)


def test_find_variants_needs_variant_folders(tmp_path):
    (tmp_path / "not_a_variant").mkdir()
    with pytest.raises(FileNotFoundError):
        find_variants(tmp_path)
