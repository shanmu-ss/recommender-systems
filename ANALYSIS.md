# ANALYSIS.md — Steam Real-Time Recommender

Results, tables and discussion only (no code, per project spec §6). All numbers come from the frozen time-based split (train ≤ 2017-08-26 < val ≤ 2017-11-23 < test; 152,452 users × 12,774 items; 39,836 evaluable test users). Test was evaluated exactly once per model. Supplementary per-segment numbers: `artifacts/metrics/analysis_extras.json`.

---

## 1. Final comparison — all methods, all metrics (test)

| Model | Recall@10 | Recall@20 | Recall@50 | NDCG@10 | HitRate@10 | HitRate@20 | Coverage@20 |
|---|---|---|---|---|---|---|---|
| Random | 0.0008 | 0.0016 | 0.0039 | 0.0004 | — | — | 100% |
| Popularity | 0.0601 | 0.1141 | 0.1916 | 0.0341 | 0.1023 | 0.1835 | 0.42% |
| MF-BPR (k=64) | 0.0608 | 0.1100 | 0.1958 | 0.0336 | — | — | 0.90% |
| Two-Tower (τ=0.1, logQ) | 0.0903 | 0.1439 | 0.2507 | 0.0523 | 0.1486 | 0.2278 | 33.7% |
| **Two-Tower + LightGBM** | **0.1162** | **0.1764** | — | **0.0645** | **0.1865** | **0.2698** | 32.9% |

The pipeline roughly **doubles popularity** on Recall@10 (+93%) and NDCG@10 (+89%) while recommending **80× more of the catalog**. Each stage earns its place: features beat IDs (Two-Tower vs MF-BPR: +31% Recall@20), sampling-bias correction beats naïveté (logQ: 0.041 → 0.144 val Recall@20, a 3.5× fix), and learned re-ranking beats retrieval order (+23% NDCG on identical candidates).

## 2. Ablation — retrieval-only vs + ranking

Same top-100 candidates, only the order differs — this isolates the ranking contribution:

| Ordering | Recall@10 | Recall@20 | NDCG@10 | HitRate@10 | Coverage@20 |
|---|---|---|---|---|---|
| Two-Tower retrieval order | 0.0903 | 0.1439 | 0.0523 | 0.1486 | 33.7% |
| + LightGBM LambdaRank | 0.1162 (+29%) | 0.1764 (+23%) | 0.0645 (+23%) | 0.1865 (+26%) | 32.9% (−0.8 pt) |

Where does the gain come from? The **hit-position histogram** answers directly. After re-ranking, hits concentrate toward the top of the list: positions 1–3 hold 3,282 hits versus 2,563 under retrieval order (+28%), and 66% of all top-20 hits sit in the top 10. The ranker is not merely re-shuffling — it is systematically promoting the right items. Its strongest feature, 30-day popularity, adds a *temporal recency* signal the static retriever cannot see.

The coverage cost of re-ranking is 0.8 points (33.7% → 32.9%). Notably, re-ranking **improved recall in every popularity tier including the long tail** (see §4) — the mild coverage dip reflects composition shifts in top-20 lists, not the ranker "trimming away niche items."

## 3. Cold start — performance by user activity level

Users below 5 train interactions were excluded by the k-core (they receive the popularity fallback in the webapp); among evaluable users, **recall declines as activity grows** — the opposite of the usual cold-start intuition:

| Train interactions | Users | Recall@20 (retrieval) | Recall@20 (+ranker) |
|---|---|---|---|
| 5–9 | 19,435 | 0.1548 | 0.1892 |
| 10–19 | 11,398 | 0.1404 | 0.1731 |
| 20–49 | 6,681 | 0.1295 | 0.1562 |
| 50+ | 2,322 | 0.1117 | 0.1430 |

Two forces explain this. Mechanically, heavy users have more held-out items, which deflates the recall denominator. Behaviorally, heavy users have broader, harder-to-summarize tastes — a 20-item mean-pooled history blurs for them. The ranker lifts **every** bucket (+22–28%), so the pipeline degrades gracefully rather than failing a segment.

**Item cold start** is the bigger structural gap: 24.3% of test-period interactions (18.0% in val) landed on items with zero training interactions — unreachable by any collaborative component. The item tower's content features (genres, price, year) mitigate this for *thin* items but cannot rank an item that never entered the catalog. This is the main headroom left on Recall.

## 4. The popularity structure — reading the metrics honestly

The catalog is brutally head-heavy (top 20% of items = 91.8% of training interactions), so three common misreadings deserve explicit numbers:

**"Popularity gets halfway there, so the models barely help."** Popularity's HitRate@10 is 10.2%; the full pipeline's is 18.7% — nearly double the chance a user sees something relevant in the prime viewport — while covering 33% of the catalog instead of 0.4%. On long-tailed implicit data, popularity being strong is expected (course S1: *"popularity is often hard to beat"*); doubling it is the meaningful result.

**"Recall@10 = 11.6% means 88% of user intent is missed."** That conflates per-item recall with per-user experience. Recall@K averages the *fraction of all of a user's future items* found — a user with 30 held-out games caps at 33% by construction. The per-user question ("does the user see ≥1 relevant item?") is HitRate: **18.7% @10, 27.0% @20** under a deliberately harsh protocol — full-catalog ranking, time-based split, future *reviews* (not clicks) as targets, and 24% of targets being unreachable cold items.

**"Re-ranking trades catalog health for recall."** Per-tier recall@20, retrieval → reranked: head 1% of items 31.1% → **36.0%**, torso (next 19%) 6.8% → **8.9%**, tail (80%) 1.0% → **1.3%**. Re-ranking improved *every* tier — including the tail — for a 0.8-point coverage dip. Also worth noting: 58% of future intent lies in the *torso*, not the viral head — which is where the two-tower's advantage over pure popularity is largest, and where the remaining headroom is (torso recall is still weak at 8.9%).

## 5. Feature importance (LightGBM, gain)

| Rank | Feature | Gain | Reading |
|---|---|---|---|
| 1 | item_pop_30d | 52,500 | Recent momentum dominates — a *temporal* signal the retriever lacks |
| 2 | item_mean_hours | 36,271 | Engagement depth beats raw popularity |
| 3 | retrieval_score | 33,390 | The two-tower's opinion carries through, as expected |
| 4 | item_pop | 22,754 | All-time popularity, partially redundant with #1 |
| 5–8 | user_mean_hours, user_recency, price_log, genre_affinity | 10–12K | User taste/context tier |
| 9–12 | item_age, user_cnt, f2p_match, genre_overlap | 3–7K | All contribute; none dead |

All 12 engineered features carry gain (≥10 distinct features requirement met with evidence). The dominance of *recent* popularity over all-time popularity is the cleanest single insight: on a sale-driven storefront, what happened in the last 30 days matters more than history.

## 6. Latency breakdown

Micro-benchmarks on the exported artifacts (sandbox, 2-core CPU — a pessimistic floor; production hardware is faster):

| Component | Measured | Note |
|---|---|---|
| FAISS Flat top-100 (12,774 × 64) | **0.23 ms** | Exact search; IVF unnecessary at this scale |
| LightGBM re-rank of 100 candidates (80 trees) | **0.24 ms** | Per request |
| User-tower forward pass | pending webapp | Single 96→128→64 MLP — sub-ms expected on CPU |
| PostgreSQL history fetch + feature assembly | pending webapp | Expected to dominate; indexed by user_id |
| **End-to-end target** | **< 300 ms avg** | Logged by the API; final numbers land in README |

Model math is trivially fast (≈0.5 ms combined); the serving budget will be spent on I/O — DB round-trips and JSON serialization — which is exactly what the FastAPI latency logging will quantify per component.

## 7. Limitations — and what we would do with more time

**Item cold start is unaddressed at serving time (biggest limitation).** 24% of test interactions target items absent from training. Fix with more time: index *content-only* embeddings for new items (the item tower already accepts metadata without an id embedding — serve new items through a zero-id forward pass and refresh the FAISS index daily, per the S3 embedding-refresh pattern).

Worth stating alongside it: `username` as user key carries a small collision risk (~60% of records lack a stable id — accepted, documented); exposure bias is uncorrected beyond logQ (we never observe what users *saw* and skipped — impressions don't exist in review data); the torso (58% of intent) remains the weakest segment at 8.9% recall@20 — a candidate for MMR or multi-source retrieval blending (planned bonus); and offline recall on future *reviews* underestimates online usefulness, since users interact with far more than they review — the standard offline/online gap.

## 8. Early stopping & training-dynamics evidence

Per-τ validation trajectories (patience 3, best-weights restore): τ=0.05 peaked at epoch 1 (0.1439), τ=0.07 at epoch 2 (0.1438), τ=0.1 at **epoch 2 (0.1442, selected)**. Val→test transfer was near-perfect (0.1442 → 0.1439), so model selection did not overfit validation. Fast convergence is expected at this scale (each epoch shows 1.7M pairs to a 12.7K-item catalog); post-peak, coverage keeps climbing while recall drifts down — mild over-spreading, correctly caught by early stopping. The pre-logQ pathology (peak 0.041 at epoch 1 with 95% coverage) and its diagnosis are documented in NB04 §4 and serve as the project's clearest demonstration that *training-objective bias, not model capacity,* was the binding constraint.
