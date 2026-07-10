"""Shared evaluation pipeline: Recall@K, NDCG@K, Catalog Coverage.

This module is the single source of truth for these metrics -- every
retriever/ranker in the project (baselines, MF-BPR, two-tower, +LightGBM)
should call `evaluate_recommender` rather than reimplementing metrics, so
results are directly comparable and there's no risk of drift between each
person's notebook.
"""
import math


def recall_at_k(recommended, relevant, k):
    """recommended: ranked list of item_ids. relevant: set of item_ids (ground truth)."""
    if not relevant:
        return None
    top_k = recommended[:k]
    hits = len(set(top_k) & relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended, relevant, k):
    """Binary-relevance NDCG@k."""
    if not relevant:
        return None
    top_k = recommended[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(top_k) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    if idcg == 0:
        return None
    return dcg / idcg


def catalog_coverage(recommended_lists, catalog_size):
    """recommended_lists: iterable of ranked item_id lists, one per user."""
    recommended_items = set()
    for lst in recommended_lists:
        recommended_items.update(lst)
    return len(recommended_items) / catalog_size


def evaluate_recommender(recommend_fn, test_by_user, catalog_size, k_recall=(20, 50), k_ndcg=10):
    """Evaluate a recommender against held-out test interactions.

    recommend_fn(user_id) -> ranked list of item_ids (should return at least
    max(k_recall) items; users with no ranked list, e.g. unknown at train
    time, are skipped from the metric average but not from coverage).

    test_by_user: {user_id: set(item_ids)} ground-truth positive items per
    user in the test split.

    Returns a dict of macro-averaged metrics plus the number of users scored.
    """
    recall_scores = {k: [] for k in k_recall}
    ndcg_scores = []
    all_recommended = []

    for user_id, relevant in test_by_user.items():
        recommended = recommend_fn(user_id)
        if recommended is None:
            continue
        all_recommended.append(recommended)

        for k in k_recall:
            score = recall_at_k(recommended, relevant, k)
            if score is not None:
                recall_scores[k].append(score)

        ndcg_score = ndcg_at_k(recommended, relevant, k_ndcg)
        if ndcg_score is not None:
            ndcg_scores.append(ndcg_score)

    results = {f"Recall@{k}": sum(v) / len(v) if v else None for k, v in recall_scores.items()}
    results[f"NDCG@{k_ndcg}"] = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else None
    results["CatalogCoverage"] = catalog_coverage(all_recommended, catalog_size)
    results["n_users_scored"] = len(ndcg_scores)
    return results
