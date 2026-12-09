"""Config loading: files are merged, a top-level key may live in one file only."""

import pytest

from nsclc_pbmc import utils


def _repo(tmp_path, files):
    (tmp_path / "config").mkdir()
    for name, text in files.items():
        (tmp_path / "config" / name).write_text(text)
    return tmp_path


def test_load_config_merges_common_and_step_files(monkeypatch, tmp_path):
    root = _repo(tmp_path, {"common.yaml": "seed: 0\n", "01_a.yaml": "a: 1\n", "02_b.yaml": "b: 2\n"})
    monkeypatch.setattr(utils, "repo_root", lambda: root)
    assert utils.load_config() == {"seed": 0, "a": 1, "b": 2}
    assert [f.name for f in utils.config_files()] == ["common.yaml", "01_a.yaml", "02_b.yaml"]


def test_load_config_refuses_duplicate_keys(monkeypatch, tmp_path):
    root = _repo(tmp_path, {"common.yaml": "seed: 0\n", "01_a.yaml": "seed: 1\n"})
    monkeypatch.setattr(utils, "repo_root", lambda: root)
    with pytest.raises(ValueError, match="seed"):
        utils.load_config()
