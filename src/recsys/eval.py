"""Frozen evaluation protocol — shared by every model notebook (02-05).

Protocol (agreed at S1, per PLAN.md section 7):
  * For each test-period user, rank the full training catalog EXCLUDING the
    user's own training items.
  * Ground truth = the user's test-period items (restricted to the training
    catalog; interactions on items never seen in training are unrecoverable
    by any collaborative model and are analyzed separately as item cold start).
  * Metrics: Recall@K (K=20,50), NDCG@10 (binary relevance, log2 discount),
    Catalog Coverage (% of catalog items recommended at least once, at K=20).

Models plug in as `score_fn(user_idx_chunk) -> np.ndarray [len(chunk), n_items]`.
Everything else (masking seen items, top-K selection, metric math) lives here,
so all models are measured identically.
"""

import numpy as np
from scipy.sparse import csr_matrix

DEFAULT_KS = (10, 20, 50)


def build_user_item_csr(uidx: np.ndarray, iidx: np.ndarray, n_users: int, n_items: int) -> csr_matrix:
    data = np.ones(len(uidx), dtype=np.int8)
    return csr_matrix((data, (uidx, iidx)), shape=(n_users, n_items))


def dcg_positions(hit_mask: np.ndarray) -> np.ndarray:
    """DCG of a binary hit mask [n_users, K]: sum(1 / log2(pos+1))."""
    K = hit_mask.shape[1]
    discounts = 1.0 / np.log2(np.arange(2, K + 2))
    return (hit_mask * discounts).sum(axis=1)


def idcg(n_rel: np.ndarray, k: int) -> np.ndarray:
    """Ideal DCG for users with n_rel relevant items at cutoff k."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    cum = np.concatenate([[0.0], np.cumsum(discounts)])
    return cum[np.minimum(n_rel, k)]


def evaluate(score_fn, eval_users: np.ndarray, gt_csr: csr_matrix, train_csr: csr_matrix,
             ks=DEFAULT_KS, coverage_k: int = 20, chunk: int = 2048, verbose: bool = True):
    """Evaluate a scoring function under the frozen protocol.

    score_fn(users) -> dense scores [len(users), n_items]
    eval_users      -> user indices with >=1 ground-truth item
    gt_csr          -> test/val ground truth (users x items)
    train_csr       -> training interactions (users x items), masked out
    Returns dict: Recall@K for K in ks, NDCG@10, Coverage@coverage_k.
    """
    n_items = train_csr.shape[1]
    max_k = max(max(ks), coverage_k)
    sum_recall = {k: 0.0 for k in ks}
    sum_ndcg10 = 0.0
    recommended = np.zeros(n_items, dtype=bool)
    n_eval = 0

    for start in range(0, len(eval_users), chunk):
        users = eval_users[start:start + chunk]
        scores = np.asarray(score_fn(users), dtype=np.float32)

        # mask items already interacted with in training (never re-recommend)
        tr = train_csr[users]
        rows = np.repeat(np.arange(len(users)), np.diff(tr.indptr))
        scores[rows, tr.indices] = -np.inf

        # top-max_k per user (argpartition then sort the head)
        part = np.argpartition(-scores, max_k - 1, axis=1)[:, :max_k]
        row_idx = np.arange(len(users))[:, None]
        order = np.argsort(-scores[row_idx, part], axis=1)
        topk = part[row_idx, order]                     # [n_users_chunk, max_k]

        gt = gt_csr[users]
        n_rel = np.diff(gt.indptr)
        gt_rows = np.repeat(np.arange(len(users)), n_rel)
        hit_lookup = csr_matrix(
            (np.ones(len(gt.indices), dtype=np.int8), (gt_rows, gt.indices)),
            shape=(len(users), n_items))
        hits = np.asarray(hit_lookup[np.repeat(np.arange(len(users)), max_k),
                                     topk.ravel()]).reshape(len(users), max_k)

        for k in ks:
            sum_recall[k] += (hits[:, :k].sum(axis=1) / np.maximum(n_rel, 1)).sum()
        sum_ndcg10 += np.divide(dcg_positions(hits[:, :10]), idcg(n_rel, 10),
                                out=np.zeros(len(users)), where=n_rel > 0).sum()
        recommended[np.unique(topk[:, :coverage_k])] = True
        n_eval += len(users)
        if verbose and (start // chunk) % 20 == 0:
            print(f"  eval {start + len(users):,}/{len(eval_users):,}", flush=True)

    out = {f"Recall@{k}": sum_recall[k] / n_eval for k in ks}
    out["NDCG@10"] = sum_ndcg10 / n_eval
    out[f"Coverage@{coverage_k}"] = recommended.mean()
    out["n_eval_users"] = n_eval
    return out
