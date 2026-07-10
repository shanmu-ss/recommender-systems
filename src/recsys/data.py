"""Raw Steam file parsing.

All dumps are *Python literals* (one dict per line, u'' prefixes in V2),
not strict JSON -> parsed with ast.literal_eval.
"""

import ast
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

# The V2 review file circulates under several names.
V2_REVIEW_CANDIDATES = ["steam_reviews.json.gz", "steam_new.json.gz", "steam_new.json", "steam_reviews.json"]


def find_v2_reviews(data_dir: Path) -> Path:
    for name in V2_REVIEW_CANDIDATES:
        p = data_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"V2 review file not found in {data_dir} (tried {V2_REVIEW_CANDIDATES})")


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def parse_v2_reviews(path: Path, progress_every: int = 1_000_000):
    """Stream-parse the V2 review dump into a compact DataFrame.

    Kept fields: username (user key — `user_id` covers only ~40% of rows),
    product_id, date, hours, products. `text` is dropped (memory).
    Returns (df, n_bad) where n_bad counts unparseable/incomplete lines.
    """
    users, items, dates, hours, prods = [], [], [], [], []
    n_bad = 0
    with _open_text(path) as f:
        for i, line in enumerate(f):
            if progress_every and i and i % progress_every == 0:
                print(f"  ... {i:,} lines", flush=True)
            try:
                r = ast.literal_eval(line)
                u, it, d = r["username"], r["product_id"], r["date"]
            except Exception:
                n_bad += 1
                continue
            if not u or not it or not d:
                n_bad += 1
                continue
            users.append(u)
            items.append(it)
            dates.append(d)
            hours.append(r.get("hours"))
            prods.append(r.get("products"))
    df = pd.DataFrame({
        "username": users,
        "item_id": pd.to_numeric(pd.Series(items), errors="coerce").astype("Int64"),
        "date": pd.to_datetime(pd.Series(dates), format="%Y-%m-%d", errors="coerce"),
        "hours": pd.to_numeric(pd.Series(hours), errors="coerce").astype("float32"),
        "products": pd.to_numeric(pd.Series(prods), errors="coerce").astype("float32"),
    })
    return df, n_bad


def load_steam_games(data_dir: Path) -> pd.DataFrame:
    """Item metadata (V2 steam_games): genres, tags, price, release date, developer."""
    extracted = data_dir / "steam_games.json" / "steam_games.json"
    gz = data_dir / "steam_games.json.gz"
    path = extracted if extracted.exists() else gz
    rows = []
    with _open_text(path) as f:
        for line in f:
            rows.append(ast.literal_eval(line))
    g = pd.DataFrame(rows)
    g["id"] = pd.to_numeric(g["id"], errors="coerce").astype("Int64")
    g = g.dropna(subset=["id"]).drop_duplicates("id", keep="first")
    g["price_num"] = pd.to_numeric(g["price"], errors="coerce")
    g["is_free"] = g["price"].astype(str).str.contains("free", case=False) | (g["price_num"] == 0)
    g["release_year"] = pd.to_datetime(g["release_date"], errors="coerce").dt.year
    return g
