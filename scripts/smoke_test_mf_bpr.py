"""Smoke test: does shanmu's MFBPR model + training loop (notebooks/03_mf_bpr.ipynb
logic, copied verbatim) run correctly against the bridged artifacts/? Reduced
epochs only -- this validates wiring, not final model quality.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, "src")
from recsys.eval import evaluate, build_user_item_csr

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = "cpu"
ART = Path("artifacts")

meta = json.loads((ART / "dataset_meta.json").read_text())
n_users, n_items = meta["n_users"], meta["n_items"]
train = pd.read_parquet(ART / "splits" / "train.parquet", columns=["uidx", "iidx"])
val = pd.read_parquet(ART / "splits" / "val.parquet", columns=["uidx", "iidx"])

train_u, train_i = train["uidx"].values, train["iidx"].values
train_csr = build_user_item_csr(train_u, train_i, n_users, n_items)
gt_val = build_user_item_csr(val["uidx"].values, val["iidx"].values, n_users, n_items)
users_val = np.unique(val["uidx"].values)
print(f"n_users={n_users:,} n_items={n_items:,} train_rows={len(train):,} val_users={len(users_val):,}")

pop = np.bincount(train_i, minlength=n_items).astype(np.float64)
neg_dist = pop**0.75
neg_dist /= neg_dist.sum()
rng = np.random.default_rng(SEED)


def sample_negatives(u_batch):
    j = rng.choice(n_items, size=len(u_batch), p=neg_dist)
    collide = np.asarray(train_csr[u_batch, j]).ravel() > 0
    if collide.any():
        j[collide] = rng.choice(n_items, size=int(collide.sum()), p=neg_dist)
    return j


class MFBPR(nn.Module):
    def __init__(self, n_users, n_items, k, l2=1e-5):
        super().__init__()
        self.P = nn.Embedding(n_users, k)
        self.Q = nn.Embedding(n_items, k)
        self.b = nn.Embedding(n_items, 1)
        nn.init.normal_(self.P.weight, std=0.01)
        nn.init.normal_(self.Q.weight, std=0.01)
        nn.init.zeros_(self.b.weight)
        self.l2 = l2

    def loss(self, u, i, j):
        pu, qi, qj = self.P(u), self.Q(i), self.Q(j)
        bi, bj = self.b(i).squeeze(-1), self.b(j).squeeze(-1)
        x_ui = (pu * qi).sum(-1) + bi
        x_uj = (pu * qj).sum(-1) + bj
        bpr = torch.nn.functional.softplus(-(x_ui - x_uj)).mean()
        reg = self.l2 * (pu.pow(2).sum(-1) + qi.pow(2).sum(-1) + qj.pow(2).sum(-1) + bi.pow(2) + bj.pow(2)).mean()
        return bpr + reg

    @torch.no_grad()
    def score_users(self, users_np, chunk_items=None):
        u = torch.as_tensor(users_np, dtype=torch.long, device=self.P.weight.device)
        return (self.P(u) @ self.Q.weight.T + self.b.weight.squeeze(-1)).cpu().numpy()


model = MFBPR(n_users, n_items, k=64, l2=1e-5).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=3e-3)

EPOCHS = 2
BATCH = 8192
for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    perm = rng.permutation(len(train_u))
    losses = []
    model.train()
    for s in range(0, len(perm), BATCH):
        idx = perm[s : s + BATCH]
        u_np, i_np = train_u[idx], train_i[idx]
        j_np = sample_negatives(u_np)
        u = torch.as_tensor(u_np, dtype=torch.long, device=DEVICE)
        i = torch.as_tensor(i_np, dtype=torch.long, device=DEVICE)
        j = torch.as_tensor(j_np, dtype=torch.long, device=DEVICE)
        loss = model.loss(u, i, j)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    model.eval()
    m = evaluate(model.score_users, users_val, gt_val, train_csr, verbose=False)
    print(f"ep {ep} loss={np.mean(losses):.4f} time={time.time()-t0:.1f}s metrics={m}")

print("\nSMOKE TEST PASSED: bridged artifacts are wire-compatible with shanmu's MFBPR code.")
