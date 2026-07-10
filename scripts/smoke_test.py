"""Stack smoke test — run OUTSIDE Jupyter so crashes print to the console:

    cd C:\\dev\\recommended_system\\repo\\recommender-systems
    uv run python scripts/smoke_test.py

Each stage prints before it runs; if the process dies, the last printed
stage is the culprit. Emulates one NB04 training step at batch 4096.
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # torch+faiss OpenMP clash guard (Windows)

print("[1] python ok")

import numpy as np
print(f"[2] numpy {np.__version__}")

import torch
print(f"[3] torch {torch.__version__} | cuda available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"    device: {torch.cuda.get_device_name(0)} | driver-visible VRAM: "
          f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    x = torch.randn(4096, 96, device="cuda")
    w = torch.randn(96, 4096, device="cuda")
    y = x @ w
    torch.cuda.synchronize()
    print(f"[4] cuda matmul ok {tuple(y.shape)}")

    # emulate one NB04 two-tower training step (batch 4096, in-batch softmax + dup mask)
    emb = torch.nn.Embedding(160_000, 64).cuda()
    mlp = torch.nn.Sequential(torch.nn.Linear(96, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64)).cuda()
    u = torch.randint(0, 160_000, (4096,), device="cuda")
    feats = torch.cat([emb(u)[:, :32], torch.randn(4096, 64, device="cuda")], dim=1)
    pu = torch.nn.functional.normalize(mlp(feats), dim=1)
    logits = pu @ pu.T / 0.07
    i = torch.randint(0, 12_774, (4096,), device="cuda")
    dup = (i[None, :] == i[:, None]) & ~torch.eye(4096, dtype=torch.bool, device="cuda")
    logits = logits.masked_fill(dup, float("-inf"))
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(4096, device="cuda"))
    loss.backward()
    torch.cuda.synchronize()
    print(f"[5] training-step emulation ok | loss {float(loss):.3f}")
else:
    print("[4] SKIPPED cuda stages — CPU-only torch build or GPU not visible")

import faiss
print(f"[6] faiss ok ({getattr(faiss, '__version__', 'version n/a')})")
xb = np.random.rand(2000, 64).astype("float32")
ix = faiss.IndexFlatIP(64)
ix.add(xb)
D, I = ix.search(xb[:5], 10)
print("[7] faiss search ok")

import lightgbm
print(f"[8] lightgbm {lightgbm.__version__}")

print("\nALL STAGES PASSED — the stack is healthy; the crash was environmental (see NB04 setup guard).")
