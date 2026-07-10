"""Path discovery: works locally (repo checkout next to dataset/) and on Colab."""

import os
from pathlib import Path


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: cwd) until a folder containing src/ is found."""
    p = (start or Path.cwd()).resolve()
    for base in [p, *p.parents]:
        if (base / "src" / "recsys").is_dir():
            return base
    raise FileNotFoundError("repo root (containing src/recsys) not found")


def find_data_dir(start: Path | None = None) -> Path:
    """Locate the dataset/ folder: STEAM_DATA_DIR env var first, then walk up."""
    env = os.environ.get("STEAM_DATA_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    p = (start or Path.cwd()).resolve()
    for base in [p, *p.parents]:
        cand = base / "dataset"
        if cand.is_dir():
            return cand
    raise FileNotFoundError("dataset/ folder not found — set STEAM_DATA_DIR")


def artifacts_dir() -> Path:
    d = find_repo_root() / "artifacts"
    d.mkdir(parents=True, exist_ok=True)
    return d
