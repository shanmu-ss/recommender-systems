"""SteamRec serving core.

Loads every offline artifact once at startup and answers scoring requests:
    user vector (trained tower forward | onboarded pick-mean)
      -> FAISS top-K  -> mask seen  -> LightGBM features + re-rank
      -> temperature-sampled top-N, each stage timed.

Torch is optional at import time (sandbox tests run numpy-only); inside the
Docker image it is installed and the trained path does a real user-tower
forward pass per request — the required online inference step.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
import lightgbm as lgb

ART = Path(os.environ.get("ARTIFACTS_DIR", "/artifacts"))

try:
    import torch
    import torch.nn as nn
    TORCH = True
except Exception:  # pragma: no cover - sandbox fallback
    TORCH = False


class UserTower(nn.Module if TORCH else object):
    """Minimal replica of NB04's user tower (loads two_tower.pt, strict=False)."""

    def __init__(self, n_users, n_items, k=64, d_user_id=32, hidden=128):
        super().__init__()
        self.user_id_emb = nn.Embedding(n_users, d_user_id)
        self.item_id_emb = nn.Embedding(n_items + 1, k, padding_idx=n_items)
        self.user_mlp = nn.Sequential(nn.Linear(d_user_id + k, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def forward(self, u, hist):
        h = self.item_id_emb(hist)
        n_real = (hist != self.item_id_emb.padding_idx).sum(1, keepdim=True).clamp(min=1)
        z = self.user_mlp(torch.cat([self.user_id_emb(u), h.sum(1) / n_real], dim=1))
        return nn.functional.normalize(z, dim=1)


class RecEngine:
    FEATURES = ["user_cnt", "user_recency_d", "user_mean_hours", "genre_affinity", "f2p_match",
                "item_pop", "item_pop_30d", "item_age_y", "item_mean_hours", "price_log",
                "retrieval_score", "genre_overlap"]

    def __init__(self):
        t0 = time.perf_counter()
        self.item_emb = np.load(ART / "two_tower/item_emb.npy")
        self.n_items, self.dim = self.item_emb.shape
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(self.item_emb)
        self.item_item = np.load(ART / "two_tower/item_item_top50.npy")
        self.booster = lgb.Booster(model_file=str(ART / "ranker/lgbm.txt"))
        self.spec = json.loads((ART / "ranker/feature_spec.json").read_text())

        f = np.load(ART / "serving/features.npz")
        self.f = {k: f[k] for k in f.files}
        self.user_prof = np.load(ART / "serving/user_prof.npy")
        self.last_hist = np.load(ART / "serving/last_hist.npy")
        self.n_users = self.last_hist.shape[0]
        self.genre_mh = np.load(ART / "two_tower/genre_multihot.npy")
        self.genre_bin = (self.genre_mh > 0).astype(np.float32)
        self.genre_vocab = json.loads((ART / "two_tower/genre_vocab.json").read_text()) + ["Other"]
        self.personas = json.loads((ART / "serving/personas.json").read_text())

        items = pd.read_csv(ART / "serving/items.csv")
        items["genres"] = items["genres"].apply(json.loads)
        self.items = items.set_index("iidx", drop=False).sort_index()
        self.pop_order = np.argsort(-self.f["item_pop"])
        self.trend_order = np.argsort(-self.f["item_pop30"])
        self.hours_med = float(np.median(self.f["user_hours"]))

        self.tower = None
        if TORCH and (ART / "two_tower/two_tower.pt").exists():
            self.tower = UserTower(self.n_users, self.n_items)
            state = torch.load(ART / "two_tower/two_tower.pt", map_location="cpu")
            self.tower.load_state_dict(state, strict=False)
            self.tower.eval()
        self.user_emb_pre = np.load(ART / "two_tower/user_emb.npy")  # fallback + speed
        self.startup_s = time.perf_counter() - t0

    # ---------- user vectors ----------
    def vec_trained(self, uidx: int, extra_hist: list[int]):
        """Real-time tower forward on base history + in-app events (last 20)."""
        hist = [h for h in self.last_hist[uidx].tolist() if h != self.n_items] + list(extra_hist)
        hist = hist[-20:]
        if self.tower is not None:
            hist_t = torch.full((1, 20), self.n_items, dtype=torch.long)
            if hist:
                hist_t[0, -len(hist):] = torch.tensor(hist, dtype=torch.long)
            with torch.no_grad():
                return self.tower(torch.tensor([uidx]), hist_t).numpy()[0]
        if not extra_hist:
            return self.user_emb_pre[uidx]
        return self.vec_from_items(hist)  # numpy fallback when torch missing

    def vec_from_items(self, iidxs: list[int]):
        """Onboarded / session path: L2-normalized mean of picked item embeddings."""
        if not iidxs:
            return None
        v = self.item_emb[np.asarray(iidxs, dtype=int)].mean(axis=0)
        return (v / max(np.linalg.norm(v), 1e-9)).astype(np.float32)

    # ---------- features + ranking ----------
    def _features(self, cand, score, uf, prof):
        aff = (prof * self.genre_mh[cand]).sum(1)
        overlap = ((prof > 0) * self.genre_bin[cand]).sum(1)
        return np.column_stack([
            np.full(len(cand), np.log1p(uf["cnt"]), np.float32),
            np.full(len(cand), uf["recency"], np.float32),
            np.full(len(cand), np.log1p(uf["hours"]), np.float32),
            aff, uf["f2p"] * self.f["is_free"][cand],
            np.log1p(self.f["item_pop"][cand]), np.log1p(self.f["item_pop30"][cand]),
            self.f["item_age"][cand], np.log1p(self.f["item_hours"][cand]),
            self.f["price_log"][cand], score, overlap,
        ]).astype(np.float32)

    def recommend(self, user_vec, seen: set[int], uf: dict, prof, n=10, pool=30, tau=0.8, rng=None):
        """Full pipeline with per-stage timings (ms)."""
        lat = {}
        t = time.perf_counter()
        scores, cand = self.index.search(user_vec.reshape(1, -1).astype(np.float32), 140)
        lat["faiss"] = (time.perf_counter() - t) * 1000
        keep = [(c, s) for c, s in zip(cand[0], scores[0]) if int(c) not in seen][:100]
        if not keep:
            return [], lat
        cidx = np.array([c for c, _ in keep]); csc = np.array([s for _, s in keep], np.float32)

        t = time.perf_counter()
        X = self._features(cidx, csc, uf, prof)
        pred = self.booster.predict(X, num_iteration=self.spec.get("best_iteration"))
        lat["rank"] = (time.perf_counter() - t) * 1000

        order = np.argsort(-pred)
        top_pool = order[:pool]
        rng = rng or np.random.default_rng()
        p = np.exp((pred[top_pool] - pred[top_pool].max()) / max(tau, 1e-6))
        p /= p.sum()
        chosen = rng.choice(top_pool, size=min(n, len(top_pool)), replace=False, p=p)
        chosen = chosen[np.argsort(-pred[chosen])]
        return [(int(cidx[i]), float(pred[i]), float(csc[i])) for i in chosen], lat

    # ---------- simple lists ----------
    def popular(self, seen: set[int], n=12, source="all"):
        order = self.pop_order if source == "all" else self.trend_order
        out = [int(i) for i in order if int(i) not in seen][:n]
        return out

    def similar(self, iidx: int, n=12):
        return [int(i) for i in self.item_item[iidx][:n]]

    def genre_top(self, genre: str, n=30, by="played"):
        gi = self.genre_vocab.index(genre) if genre in self.genre_vocab else None
        if gi is None:
            return []
        mask = self.genre_mh[:, gi] > 0
        score = (np.log1p(self.f["item_hours"]) * np.log1p(self.f["item_pop"])) if by == "played" else self.f["item_pop"]
        idx = np.where(mask)[0]
        return [int(i) for i in idx[np.argsort(-score[idx])][:n]]

    def default_uf(self, n_events=0):
        return {"cnt": max(n_events, 1), "recency": 0.0, "hours": self.hours_med, "f2p": 0.0}

    def uf_for(self, uidx: int, n_events=0):
        return {"cnt": float(self.f["user_cnt"][uidx]) + n_events,
                "recency": 0.0 if n_events else float(self.f["user_recency"][uidx]),
                "hours": float(self.f["user_hours"][uidx]),
                "f2p": float(self.f["user_f2p"][uidx])}

    def prof_for(self, uidx=None, iidxs=None):
        if uidx is not None:
            return self.user_prof[uidx]
        prof = self.genre_mh[np.asarray(iidxs, dtype=int)].sum(0) if iidxs else np.zeros(self.genre_mh.shape[1], np.float32)
        s = prof.sum()
        return (prof / s).astype(np.float32) if s > 0 else prof.astype(np.float32)

    def item_payload(self, iidx: int, model: str, extra=None):
        r = self.items.loc[iidx]
        price = None if pd.isna(r["price_num"]) else round(float(r["price_num"]), 2)
        return {"iidx": int(iidx), "item_id": int(r["item_id"]), "name": str(r["name"]),
                "genres": list(r["genres"])[:3], "price": price, "is_free": bool(r["is_free"]),
                "year": None if pd.isna(r["release_year"]) else int(r["release_year"]),
                "developer": None if pd.isna(r["developer"]) else str(r["developer"]),
                "image": f"https://cdn.akamai.steamstatic.com/steam/apps/{int(r['item_id'])}/header.jpg",
                "model": model, **(extra or {})}
