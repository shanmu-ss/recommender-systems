"""Regenerate artifacts/metrics/baselines.json using Person A's own shared
code (src/baselines.py + src/eval.py, unmodified) against the canonical
train/val/test split -- so the final comparison table in notebook 05 has a
same-methodology Random/Popularity row instead of shanmu's stale numbers
from the old (pre-bridge) vocabulary.
"""
import json

import pandas as pd

from src.baselines import PopularityRecommender, RandomRecommender
from src.data import user_item_sets
from src.eval import catalog_coverage, evaluate_recommender

train = pd.read_parquet("data_processed/train.parquet")
val = pd.read_parquet("data_processed/val.parquet")
test = pd.read_parquet("data_processed/test.parquet")
games = pd.read_parquet("data_processed/games_clean.parquet")

catalog = set(games["item_id"])
train_seen = user_item_sets(train)
val_gt = user_item_sets(val)
test_gt = user_item_sets(test)

random_rec = RandomRecommender(catalog)
pop_rec = PopularityRecommender(train)

results = {}
for name, rec in [("random", random_rec), ("popularity", pop_rec)]:
    for split_name, gt in [("val", val_gt), ("test", test_gt)]:
        recommend_fn = lambda uid, rec=rec: rec.recommend(uid, k=50, exclude=train_seen.get(uid))
        m = evaluate_recommender(recommend_fn, gt, len(catalog), k_recall=(10, 20, 50), k_ndcg=10)
        # evaluate_recommender's CatalogCoverage is over the full k=50 lists;
        # recompute at k=20 specifically to match the Coverage@20 convention
        # used elsewhere in artifacts/ (shanmu's eval protocol).
        top20_lists = [recommend_fn(uid)[:20] for uid in gt]
        results[f"{name}_{split_name}"] = {
            "Recall@10": m["Recall@10"],
            "Recall@20": m["Recall@20"],
            "Recall@50": m["Recall@50"],
            "NDCG@10": m["NDCG@10"],
            "Coverage@20": catalog_coverage(top20_lists, len(catalog)),
            "n_eval_users": m["n_users_scored"],
        }

with open("artifacts/metrics/baselines.json", "w") as f:
    json.dump(results, f, indent=2)

print(json.dumps(results, indent=2))
