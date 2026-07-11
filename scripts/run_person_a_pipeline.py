"""Reproduce Person A's data prep pipeline locally to materialize data_processed/*.parquet.

These parquet files are gitignored (too large, shared via team Drive per
PERSON_A_SUMMARY.md) but the pipeline is deterministic given the same raw
source files, so running it here reproduces byte-identical row counts to
what's documented in PERSON_A_SUMMARY.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import (
    load_reviews, load_games, clean_games, clean_reviews,
    apply_positive_threshold, subsample_most_recent,
)
from src.splits import time_percentile_split

os.makedirs("data_processed", exist_ok=True)

print("Loading raw games...")
games_raw = load_games("dataset/steam_games.json.gz")
games = clean_games(games_raw)
games.to_parquet("data_processed/games_clean.parquet")
print(f"games_clean: {len(games):,} rows")

print("Loading raw reviews...")
reviews_raw = load_reviews("dataset/steam_reviews.json.gz")
reviews = clean_reviews(reviews_raw, valid_item_ids=set(games["item_id"]))
reviews.to_parquet("data_processed/reviews_clean_full.parquet")

reviews = apply_positive_threshold(reviews, min_hours=1.0)
reviews = subsample_most_recent(reviews, n=5_000_000)
reviews.to_parquet("data_processed/reviews_clean_subsampled.parquet")

train_df, val_df, test_df, cutoffs = time_percentile_split(reviews, val_frac=0.1, test_frac=0.1)
train_df.to_parquet("data_processed/train.parquet")
val_df.to_parquet("data_processed/val.parquet")
test_df.to_parquet("data_processed/test.parquet")

print("Done. data_processed/ populated.")
