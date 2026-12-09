"""Repo paths, config, seeds, logging and session info."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml


def repo_root() -> Path:
    """Repo root = first parent folder that contains config/common.yaml."""
    here = Path(__file__).resolve()
    for p in [Path.cwd(), *Path.cwd().parents, *here.parents]:
        if (p / "config" / "common.yaml").exists():
            return p
    raise FileNotFoundError("config/common.yaml not found above the current folder")


def config_files() -> list[Path]:
    """config/common.yaml first, then the step files (config/NN_*.yaml, any config/NNN_*.yaml) in step order."""
    d = repo_root() / "config"
    return [d / "common.yaml", *sorted(d.glob("[0-9][0-9]*_*.yaml"))]


def load_config() -> dict:
    """Merge all config files. A top-level key may be defined in one file only (no silent overrides)."""
    cfg: dict = {}
    seen: dict[str, str] = {}
    for f in config_files():
        part = yaml.safe_load(f.read_text()) or {}
        for k, v in part.items():
            if k in seen:
                raise ValueError(f"config key {k!r} defined in both {seen[k]} and {f.name}")
            seen[k] = f.name
            cfg[k] = v
    return cfg


def path(rel: str) -> Path:
    """Absolute path for a repo-relative path from the config."""
    return repo_root() / rel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return logging.getLogger(name)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo_root(),
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root(),
                               capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def write_session_info(outdir: Path, script: str, inputs: dict[str, str], outputs: list[str]) -> Path:
    """Write a JSON record of script, commit, inputs (path -> md5), outputs and package versions."""
    from importlib.metadata import version

    logdir = Path(outdir) / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    rec = {
        "script": script,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("scanpy", "anndata", "pandas", "numpy", "matplotlib")},
        "config": {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in config_files()},
        "inputs": inputs,
        "outputs": outputs,
    }
    out = logdir / f"{Path(script).stem}.session.json"
    out.write_text(json.dumps(rec, indent=2))
    return out
