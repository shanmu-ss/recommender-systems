import time

import pandas as pd

from src.features import ALL_FEATURE_COLS, FeatureStore

train = pd.read_parquet("data_processed/train.parquet")
val = pd.read_parquet("data_processed/val.parquet")
games = pd.read_parquet("data_processed/games_clean.parquet")

t0 = time.time()
store = FeatureStore(halflife_days=30).fit(train, games)
print(f"fit: {time.time() - t0:.1f}s")

# sample of val (user_id, item_id, date) pairs -- includes users/items unseen in train
sample = val.sample(20000, random_state=0)[["user_id", "item_id", "date"]]

t0 = time.time()
feats = store.transform(sample)
print(f"transform ({len(sample):,} pairs): {time.time() - t0:.1f}s")

print("\ncolumns:", list(feats.columns))
print("\nany NaN?", feats.isna().any().any())
print("\ndescribe:")
print(feats.describe().T)

cold_users = (~sample["user_id"].isin(train["user_id"])).sum()
cold_items = (~sample["item_id"].isin(train["item_id"])).sum()
print(f"\ncold-start users in sample: {cold_users:,} / {len(sample):,}")
print(f"cold-start items in sample: {cold_items:,} / {len(sample):,}")
