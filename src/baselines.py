"""Random and Popularity baselines.

Both expose the same interface -- `.recommend(user_id, k, exclude=None)` --
so they can be evaluated through `src.eval.evaluate_recommender` without any
special-casing, and later retrievers (MF-BPR, two-tower) should match this
shape too.
"""
import random


class RandomRecommender:
    def __init__(self, catalog_items, seed=42):
        self.catalog_items = list(catalog_items)
        self.rng = random.Random(seed)

    def recommend(self, user_id, k=50, exclude=None):
        pool = self.catalog_items
        if exclude:
            pool = [i for i in pool if i not in exclude]
        if len(pool) <= k:
            return pool
        return self.rng.sample(pool, k)


class PopularityRecommender:
    def __init__(self, train_df, item_col="item_id"):
        self.ranked_items = train_df[item_col].value_counts().index.tolist()

    def recommend(self, user_id, k=50, exclude=None):
        if not exclude:
            return self.ranked_items[:k]
        out = []
        for item in self.ranked_items:
            if item not in exclude:
                out.append(item)
                if len(out) == k:
                    break
        return out
