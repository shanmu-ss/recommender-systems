"""Latency benchmark for three of the four ANALYSIS.md components (DB query
needs Person E's PostgreSQL setup, not available yet). Measures per-request
time for a single user, matching the online-serving path: user tower forward
pass -> FAISS top-100 search -> LightGBM re-rank.

Timing methodology: 200 requests for randomly sampled users, after a short
warmup (first few calls pay one-time costs -- model load, CUDA/BLAS init,
first FAISS query -- that a warm server wouldn't repeat). Reports mean,
median (p50), and p95 in milliseconds.
"""
import json
import pickle
import sys
import time

sys.path.insert(0, "src")  # feature_store.pkl was created inside notebooks/05 with
# `from features import FeatureStore` (sys.path had src/ inserted directly, not
# src.features) -- unpickling needs the same top-level module path.

import faiss
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ART = "artifacts"
N_REQUESTS = 20
N_WARMUP = 5
K_CANDIDATES = 100
SEED = 42

rng = np.random.default_rng(SEED)


def percentiles(times_ms):
    arr = np.array(times_ms)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "n_requests": len(arr),
    }


# ---------------------------------------------------------------------------
# Load real artifacts
# ---------------------------------------------------------------------------
meta = json.loads(open(f"{ART}/dataset_meta.json").read())
n_users, n_items = meta["n_users"], meta["n_items"]

users = pd.read_parquet(f"{ART}/users.parquet")
items = pd.read_parquet(f"{ART}/items.parquet").sort_values("iidx").reset_index(drop=True)
train = pd.read_parquet(f"{ART}/splits/train.parquet")

tt_cfg = json.loads(open(f"{ART}/two_tower/config.json").read())
genre_mh = np.load(f"{ART}/two_tower/genre_multihot.npy")
G = genre_mh.shape[1]


class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, G, n_num, k=64, d_user_id=32, hidden=128):
        super().__init__()
        self.user_id_emb = nn.Embedding(n_users, d_user_id)
        self.item_id_emb = nn.Embedding(n_items + 1, k, padding_idx=n_items)
        self.user_mlp = nn.Sequential(nn.Linear(d_user_id + k, hidden), nn.ReLU(), nn.Linear(hidden, k))
        self.item_mlp = nn.Sequential(nn.Linear(k + G + n_num, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def user_forward(self, u, hist):
        h = self.item_id_emb(hist)
        n_real = (hist != self.item_id_emb.padding_idx).sum(1, keepdim=True).clamp(min=1)
        h_mean = h.sum(1) / n_real
        z = self.user_mlp(torch.cat([self.user_id_emb(u), h_mean], dim=1))
        return nn.functional.normalize(z, dim=1)


price = items["price_num"].fillna(items["price_num"].median()).values.astype(np.float32)
year = items["release_year"].fillna(items["release_year"].median()).values.astype(np.float32)
pop = np.bincount(train["iidx"].values, minlength=n_items).astype(np.float32)
num_feats = np.stack(
    [
        items["is_free"].fillna(False).astype(np.float32).values,
        items["early_access"].fillna(False).astype(np.float32).values,
        np.log1p(np.clip(price, 0, None)),
        np.clip((year - 2000.0) / 20.0, -1, 1),
        np.log1p(pop) / np.log1p(pop).max(),
    ],
    axis=1,
)

model = TwoTower(n_users, n_items, G, num_feats.shape[1], k=tt_cfg["k"])
state = torch.load(f"{ART}/two_tower/two_tower.pt", map_location="cpu")
model.load_state_dict(state)
model.eval()

N_HIST = tt_cfg["n_hist"]
su, si = train["uidx"].values, train["iidx"].values
last_hist = np.full((n_users, N_HIST), n_items, dtype=np.int64)  # PAD = n_items
order = np.argsort(su, kind="stable")
su_sorted, si_sorted = su[order], si[order]
user_start = np.searchsorted(su_sorted, np.arange(n_users), side="left")
user_end = np.searchsorted(su_sorted, np.arange(n_users), side="right")
for u in range(n_users):
    h = si_sorted[max(user_start[u], user_end[u] - N_HIST) : user_end[u]]
    if len(h):
        last_hist[u, -len(h) :] = h

item_emb = np.load(f"{ART}/two_tower/item_emb.npy").astype(np.float32)
index = faiss.read_index(f"{ART}/two_tower/faiss.index")

booster = lgb.Booster(model_file=f"{ART}/ranker/lgbm.txt")
with open(f"{ART}/ranker/feature_store.pkl", "rb") as f:
    feature_store = pickle.load(f)
feature_spec = json.loads(open(f"{ART}/ranker/feature_spec.json").read())
FEATURES = feature_spec["features"]

user_vocab = users.sort_values("uidx")["user_id"].values
item_vocab = items.sort_values("iidx")["item_id"].values

sample_users = rng.choice(n_users, size=N_WARMUP + N_REQUESTS, replace=False)

# ---------------------------------------------------------------------------
# Benchmark each leg separately, then the full pipeline
# ---------------------------------------------------------------------------
t_tower, t_faiss, t_rank, t_total = [], [], [], []

for i, u in enumerate(sample_users):
    is_warmup = i < N_WARMUP

    t0 = time.perf_counter()
    with torch.no_grad():
        hist = torch.as_tensor(last_hist[u : u + 1], dtype=torch.long)
        u_t = torch.as_tensor([u], dtype=torch.long)
        user_vec = model.user_forward(u_t, hist).numpy().astype(np.float32)
    t1 = time.perf_counter()

    scores, idx = index.search(user_vec, K_CANDIDATES)
    t2 = time.perf_counter()

    cand_items = idx[0]
    cand_scores = scores[0]
    pairs = pd.DataFrame(
        {
            "user_id": user_vocab[u],
            "item_id": item_vocab[cand_items],
            "retrieval_score": cand_scores,
        }
    )
    X = feature_store.transform(pairs)[FEATURES].values.astype(np.float32)
    _ = booster.predict(X)
    t3 = time.perf_counter()

    if not is_warmup:
        t_tower.append((t1 - t0) * 1000)
        t_faiss.append((t2 - t1) * 1000)
        t_rank.append((t3 - t2) * 1000)
        t_total.append((t3 - t0) * 1000)

results = {
    "user_tower_forward": percentiles(t_tower),
    "faiss_search_top100": percentiles(t_faiss),
    "lightgbm_rerank": percentiles(t_rank),
    "total_excl_db_query": percentiles(t_total),
    "note": "DB query leg (fetch user history from PostgreSQL) not measured here -- needs Person E's webapp/DB, not yet available.",
}
print(json.dumps(results, indent=2))

with open(f"{ART}/metrics/latency_benchmark.json", "w") as f:
    json.dump(results, f, indent=2)
