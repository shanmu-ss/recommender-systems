"""Loading and cleaning for the Steam reviews (interactions) and games (item metadata) files.

Source files are gzipped, newline-delimited Python dict literals (Python 2 `repr`
output, e.g. `u'key'`), not strict JSON -- `ast.literal_eval` is used instead of
`json.loads`.
"""
import ast
import gzip

import numpy as np
import pandas as pd


def _parse_jsonl_gz(path):
    """Yield one parsed dict per line, skipping lines that fail to parse."""
    n_failed = 0
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield ast.literal_eval(line)
            except (ValueError, SyntaxError):
                n_failed += 1
    if n_failed:
        print(f"[_parse_jsonl_gz] {path}: skipped {n_failed} unparseable lines")


def load_reviews(path):
    """Load raw reviews into a DataFrame with the columns needed for modeling.

    `text` is dropped -- it's the largest field by far and none of the
    required models (MF-BPR, two-tower, LightGBM) use review text.
    """
    records = []
    for r in _parse_jsonl_gz(path):
        records.append(
            {
                "user_id": r.get("username"),
                "item_id": r.get("product_id"),
                "hours": r.get("hours"),
                "date": r.get("date"),
                "early_access": r.get("early_access"),
            }
        )
    df = pd.DataFrame.from_records(records)
    return df


def load_games(path):
    """Load raw item metadata into a DataFrame."""
    records = []
    for r in _parse_jsonl_gz(path):
        records.append(
            {
                "item_id": r.get("id"),
                "title": r.get("title", r.get("app_name")),
                "genres": r.get("genres"),
                "tags": r.get("tags"),
                "developer": r.get("developer"),
                "publisher": r.get("publisher"),
                "price": r.get("price"),
                "release_date": r.get("release_date"),
                "sentiment": r.get("sentiment"),
            }
        )
    df = pd.DataFrame.from_records(records)
    return df


def _coerce_price(value):
    """Games' `price` field mixes floats and strings like 'Free to Play'."""
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        if value.strip().lower() in {"free to play", "free", "free demo", "play for free!"}:
            return 0.0
        cleaned = value.replace("$", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def clean_games(df):
    """Dedupe by item_id and coerce dtypes."""
    df = df.dropna(subset=["item_id", "title"]).copy()
    df["price"] = df["price"].apply(_coerce_price)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    df = df.drop_duplicates(subset="item_id", keep="first")
    return df.reset_index(drop=True)


def clean_reviews(df, valid_item_ids=None):
    """Clean raw reviews into one row per (user_id, item_id) interaction.

    Steps:
    - drop rows missing user_id/item_id/hours/date, or with non-positive hours
    - parse date, drop rows where it fails to parse
    - optionally drop reviews for items with no metadata match
    - collapse duplicate reviews for the same (user_id, item_id) pair (a user
      can review the same game more than once, e.g. after more playtime) by
      keeping the maximum hours seen (playtime is cumulative) and the latest
      review date
    """
    before = len(df)
    df = df.dropna(subset=["user_id", "item_id", "hours", "date"]).copy()
    df["hours"] = pd.to_numeric(df["hours"], errors="coerce")
    df = df.dropna(subset=["hours"])
    df = df[df["hours"] > 0]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    if valid_item_ids is not None:
        df = df[df["item_id"].isin(valid_item_ids)]

    after_filters = len(df)

    df = (
        df.groupby(["user_id", "item_id"], as_index=False)
        .agg(hours=("hours", "max"), date=("date", "max"), early_access=("early_access", "first"))
    )
    after_dedup = len(df)

    print(
        f"[clean_reviews] raw={before:,} -> after filtering={after_filters:,} "
        f"-> after dedup (user,item)={after_dedup:,}"
    )
    return df.reset_index(drop=True)


def apply_positive_threshold(df, min_hours=1.0):
    """Decide what counts as a genuine positive interaction.

    A review with `hours` just barely above 0 (e.g. 0.1h) is more likely a
    bounce/refund than a real preference signal. Rows below `min_hours` are
    dropped; everything else is kept as a positive interaction, plus a
    continuous `confidence = log1p(hours)` weight for models that want to
    downweight/upweight by engagement strength (e.g. weighted BPR sampling)
    without discarding the raw hours signal.
    """
    before = len(df)
    df = df[df["hours"] >= min_hours].copy()
    df["confidence"] = np.log1p(df["hours"])
    print(
        f"[apply_positive_threshold] min_hours={min_hours}: {before:,} -> {len(df):,} rows "
        f"({before - len(df):,} dropped, {(before - len(df)) / before:.1%})"
    )
    return df.reset_index(drop=True)


def subsample_most_recent(df, n=5_000_000, date_col="date"):
    """Keep the most recent `n` rows by `date_col`, re-sorted ascending.

    Uses a stable sort so ties on `date_col` (this dataset only has day-level
    granularity, so ties are common) break deterministically rather than
    randomly -- re-running this produces the exact same 5M rows.
    No-op if the dataframe already has <= n rows.
    """
    if len(df) <= n:
        return df.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    kept = (
        df.sort_values(date_col, ascending=False, kind="mergesort")
        .head(n)
        .sort_values(date_col, kind="mergesort")
        .reset_index(drop=True)
    )
    print(
        f"[subsample_most_recent] {len(df):,} -> {len(kept):,} rows "
        f"(cutoff date = {kept[date_col].min().date()})"
    )
    return kept


def user_item_sets(df, user_col="user_id", item_col="item_id"):
    """{user_id: set(item_ids)} -- used both as eval ground truth (on test)
    and as the "already seen" exclusion set (on train)."""
    return df.groupby(user_col)[item_col].apply(set).to_dict()
