"""Bridge Person A's (Yomi) canonical data_processed/*.parquet into the
artifact layout Person B/C's (shanmu) notebooks 03/04 expect:

    artifacts/dataset_meta.json
    artifacts/splits/{train,val,test}.parquet   (uidx, iidx int columns)
    artifacts/items.parquet                     (iidx-indexed item metadata)

Why this exists: shanmu's notebooks were built against a separate, parallel
data pipeline (own EDA/split notebook, own src/recsys/data.py) with its own
integer user/item vocabulary. The team is standardizing on Yomi's pipeline
(src/data.py, data_processed/*.parquet) as the single source of truth, so
shanmu's model code (MFBPR, TwoTower -- unchanged) needs Yomi's interactions
re-expressed in the uidx/iidx scheme it was written against. This script is
that translation layer; it does not change any modeling logic.

Item vocabulary = items seen in train (consistent with "a collaborative
model can only embed what it saw in training"). val/test rows referencing
users/items outside the train vocabulary are dropped from the bridged
splits -- they're cold-start by construction and unscoreable by an
ID-embedding model; that rate is reported below for the record.

User vocabulary = k-core filtered: only users with >= MIN_USER_INTERACTIONS
interactions in the train period survive. Most Steam reviewers write a
single review (median = 1), which isn't enough signal for an ID-embedding
model (MF-BPR/two-tower) to learn anything about that user -- keeping them
in the retrieval vocabulary mostly adds noise, not signal. This mirrors
shanmu's B/C data prep (their k-core threshold was also 5) and is standard
practice for collaborative-filtering retrieval; it does NOT change Person
A's canonical data_processed/*.parquet or Person D's FeatureStore, which
still see every user -- only the retrieval models' embedding tables are
restricted to a learnable population. Set MIN_USER_INTERACTIONS = 1 to
disable and keep every user (the original, uncored bridge).
"""
import ast
import gzip
import json

import numpy as np
import pandas as pd

MIN_USER_INTERACTIONS = 5

train = pd.read_parquet("data_processed/train.parquet")
val = pd.read_parquet("data_processed/val.parquet")
test = pd.read_parquet("data_processed/test.parquet")
games = pd.read_parquet("data_processed/games_clean.parquet")

user_train_counts = train.groupby("user_id").size()
core_users = user_train_counts[user_train_counts >= MIN_USER_INTERACTIONS].index
train_core = train[train["user_id"].isin(core_users)]
print(
    f"k-core (>= {MIN_USER_INTERACTIONS} train interactions): "
    f"{len(core_users):,} / {train['user_id'].nunique():,} users kept "
    f"({len(core_users) / train['user_id'].nunique():.1%})"
)

user_vocab = pd.Index(core_users)
item_vocab = pd.Index(train_core["item_id"].unique())
n_users, n_items = len(user_vocab), len(item_vocab)

user_to_idx = pd.Series(np.arange(n_users), index=user_vocab)
item_to_idx = pd.Series(np.arange(n_items), index=item_vocab)


def bridge_split(df):
    out = df[df["user_id"].isin(user_vocab) & df["item_id"].isin(item_vocab)].copy()
    out["uidx"] = user_to_idx.loc[out["user_id"]].values
    out["iidx"] = item_to_idx.loc[out["item_id"]].values
    return out


train_b = bridge_split(train)
val_b = bridge_split(val)
test_b = bridge_split(test)

val_cold_rate = 1 - len(val_b) / len(val)
test_cold_rate = 1 - len(test_b) / len(test)
print(f"val cold (user/item unseen in train) rate: {val_cold_rate:.2%}")
print(f"test cold (user/item unseen in train) rate: {test_cold_rate:.2%}")

import os

os.makedirs("artifacts/splits", exist_ok=True)

train_b.sort_values(["uidx", "date"], kind="stable").reset_index(drop=True).to_parquet(
    "artifacts/splits/train.parquet"
)
val_b[["uidx", "iidx"]].reset_index(drop=True).to_parquet("artifacts/splits/val.parquet")
test_b[["uidx", "iidx"]].reset_index(drop=True).to_parquet("artifacts/splits/test.parquet")

# uidx -> user_id lookup (no dedicated "users" metadata exists, unlike items --
# this is purely the vocabulary, needed to map uidx back to raw IDs for
# src/features.py's FeatureStore, which operates on raw user_id/item_id).
pd.DataFrame({"uidx": np.arange(n_users), "user_id": user_vocab}).to_parquet("artifacts/users.parquet")

# --- items.parquet: iidx-indexed metadata, columns shanmu's 04 expects ---
# early_access lives only in the raw games dump (Yomi's clean_games() drops it) -- reparse it.
early_access = {}
with gzip.open("dataset/steam_games.json.gz", "rt", encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            r = ast.literal_eval(line)
        except (ValueError, SyntaxError):
            continue
        if r.get("id") is not None:
            early_access[r["id"]] = r.get("early_access", False)

items = games[games["item_id"].isin(item_vocab)].copy()
items["iidx"] = item_to_idx.loc[items["item_id"]].values
items["app_name"] = items["title"]
items["price_num"] = items["price"]
# Yomi's clean_games() already coerces "Free to Play"-style strings to 0.0
# (see src/data.py _coerce_price), so price == 0 alone is sufficient here --
# no separate "contains 'free'" text check needed.
items["is_free"] = items["price"] == 0
items["release_year"] = items["release_date"].dt.year
items["early_access"] = items["item_id"].map(early_access).fillna(False)
items = items.sort_values("iidx").reset_index(drop=True)
items.to_parquet("artifacts/items.parquet")

meta = {
    "seed": 42,
    "cap": 5_000_000,
    "min_user_interactions": MIN_USER_INTERACTIONS,
    "n_users_before_k_core": int(train["user_id"].nunique()),
    "cutoff_train_end": str(train["date"].max().date()),
    "cutoff_val_end": str(val["date"].max().date()),
    "n_users": n_users,
    "n_items": n_items,
    "n_train": len(train_b),
    "n_val": len(val_b),
    "n_test": len(test_b),
    "val_cold_rate": round(val_cold_rate, 4),
    "test_cold_rate": round(test_cold_rate, 4),
}
with open("artifacts/dataset_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\ndataset_meta.json:")
print(json.dumps(meta, indent=2))
print(f"\nitems.parquet: {len(items):,} rows, metadata coverage: {items['app_name'].notna().mean():.1%}")
