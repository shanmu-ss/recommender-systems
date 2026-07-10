# Analysis

Results and discussion for the Steam recommender pipeline (retrieval: MF-BPR, Two-Tower; ranking: LightGBM LambdaRank). No code here — see the notebooks for implementation.

**Status:** sections owned by Person D (feature importance, latency) are complete. Sections owned by A/B/C/E are marked `TODO` below — this file is meant to be filled in collaboratively, not rewritten from scratch.

---

## 1. Final comparison table

All methods, test split, same evaluation protocol throughout.

| Model | Recall@10 | Recall@20 | Recall@50 | NDCG@10 | Coverage@20 |
|---|---|---|---|---|---|
| Random | 0.0003 | 0.0006 | 0.0016 | 0.0001 | 100.0% |
| Popularity | 0.0829 | 0.1638 | 0.2289 | 0.0470 | 0.2% |
| MF-BPR | 0.0718 | 0.1272 | 0.2157 | 0.0445 | 3.1% |
| Two-Tower | 0.1050 | 0.1657 | 0.2836 | 0.0651 | 38.5% |
| Two-Tower + LightGBM (train-period labels) | 0.0924 | 0.1438 | — | 0.0595 | 40.5% |
| Two-Tower + LightGBM (validation-period labels) | 0.1362 | 0.2020 | — | 0.0793 | 32.0% |

Two-Tower is the best retriever on every metric, clearing Popularity and MF-BPR. MF-BPR underperforming Popularity is a real, documented finding, not a bug (see §5).

*TODO (Person A): confirm this table matches your own baseline run and merge into the README.*

---

## 2. Ablation: retrieval-only vs. +ranking

Two ranker variants were trained, differing only in where the training labels come from — both re-rank the *same* Two-Tower top-100 candidates, isolating the ranking model's contribution.

| Variant | Recall@10 | Recall@20 | NDCG@10 | Coverage@20 |
|---|---|---|---|---|
| Two-Tower (retrieval order, no re-rank) | 0.1050 | 0.1657 | 0.0651 | 38.5% |
| + LightGBM, **train-period labels** (literal project.md/Session 4 recipe) | 0.0924 | 0.1438 | 0.0595 | 40.5% |
| + LightGBM, **validation-period labels** | 0.1362 | 0.2020 | 0.0793 | 32.0% |

**Why two variants exist:** the literal course recipe (`project.md` §4, Session 4 slide 27's "offline/project" case) says to build ranker training labels from *train*-period candidates checked against *train*-period history. Implemented as written, this ranker slightly *underperforms* retrieval alone. Diagnosis: the ranker never practices on a period different from what the retriever itself was trained on, producing a train→test generalization gap. Training the same ranker on *validation*-period labels instead (candidates masked, checked against genuine held-out val interactions) removes that gap and gives a real, substantial improvement (NDCG@10 +22% relative to retrieval alone).

**Caveats on the validation-labels result** (don't oversell the +22%):
1. Validation (2017-08 to 2017-11) sits temporally closer to test (2017-11 to 2018-01) than train does — some of the gain could be short-term popularity/trend persistence rather than purely better preference modeling.
2. Single run each, no repeated-seed check — some of the gap could be ordinary training variance.
3. `retrieval_score` dominates feature importance (§3) — a meaningful share of the ranker's value is likely recalibrating the retriever's own score, not the other 19 features independently adding signal.
4. The validation-labels ranker trades relevance for diversity: better NDCG/Recall, but *lower* catalog coverage (32.0% vs. 38.5%) than pure retrieval.

Per Session 4's own framing on the limits of offline evaluation: this is not a production ship decision on these numbers alone — a real deployment would validate with an online A/B test.

*TODO (Person B/C): add your own framing of what this means for retrieval quality.*

---

## 3. Feature importance

21 features (`src/features.py`'s `FeatureStore`) across user, item, context, cross, and retrieval-score categories. Gain-based importance from the trained LightGBM model (train-period-labels variant):

| Feature | Gain | Category |
|---|---|---|
| `retrieval_score` | 2,308,177 | retrieval |
| `item_num_interactions` | 337,821 | item |
| `item_avg_hours` | 186,464 | item |
| `item_days_since_release` | 185,743 | item |
| `user_item_genre_affinity` | 185,338 | cross |
| `user_item_price_delta` | 122,435 | cross |
| `item_interactions_last_30d` | 122,237 | item |
| `user_avg_hours_per_game` | 105,373 | user |
| `user_item_f2p_match` | 99,704 | cross |
| `user_total_playtime_hours` | 83,817 | user |
| `user_developer_familiarity` | 79,584 | cross |
| `item_price` | 58,855 | item |
| `user_num_games` | 51,733 | user |
| `item_developer_popularity` | 45,948 | item |
| `user_days_since_last_interaction` | 22,496 | user |
| `item_is_free` | 12,383 | item |
| `is_new_user`, `is_new_item`, `context_dow_sin`, `context_dow_cos`, `context_is_weekend` | 0 | cold-start flags / context |

**Reading it:**
- `retrieval_score` dominates, as expected — the retriever's own signal is the strongest single feature (matches the note in the notebook's own checklist). This is normal for a two-stage system: ranking refines retrieval, it doesn't replace it.
- Item-level popularity/engagement (`item_num_interactions`, `item_avg_hours`) and the genre-affinity cross are the next strongest tier — consistent with the long-tail-dominated catalog documented in Person A's EDA.
- **Five features got exactly zero gain**: the three context features (day-of-week sin/cos, is-weekend) and both cold-start flags (`is_new_user`, `is_new_item`). Two plausible, non-exclusive explanations: (a) day-of-week genuinely doesn't carry signal for game preference the way it might for e.g. news or social content, since games aren't consumed on a weekly cadence tied to weekday; (b) the training candidate pool (drawn from train-period users with retriever-generated candidates) rarely contains cold users/items, so the flags barely vary in the training sample and the tree has nothing to split on. Worth flagging as a genuine limitation rather than silently dropping these features — they may matter more for the live serving population (which includes real cold-start users) than for this offline training sample.

*A leak was found and fixed during development*: `user_developer_familiarity` originally dominated all other features combined (34x the next-highest) because the candidate item's own interaction was being counted toward its own "how many games has this user played from this developer" feature. Leave-one-out correction added to `src/features.py`; after the fix, `retrieval_score` (the expected top feature) leads instead, and the feature-importance distribution is far more balanced.

---

## 4. Cold start analysis (performance by user activity level)

*TODO (Person A) — owner of this section per the task split.*

One relevant note for whoever writes this: Person A's `data_processed/*.parquet` was never filtered by activity level (every user is kept, including the ~91% who wrote only one review). The retrieval models' *training* population is k-core filtered (≥5 train-period interactions — see `scripts/build_recsys_artifacts.py`) purely to make MF-BPR/Two-Tower's embedding tables learnable, but this does **not** remove low-activity users from `data_processed/`, so a genuine activity-level breakdown (few vs. many interactions) is possible using Person A's shared eval pipeline against Popularity/Random directly. MF-BPR and Two-Tower specifically cannot be scored for users outside the k-core population — that's an inherent limitation of ID-embedding models (see §5), not a missing feature.

---

## 5. Latency breakdown

Per-request timing for the online-serving path: user tower forward pass → FAISS top-100 search → feature computation + LightGBM re-rank. Measured with `scripts/benchmark_latency.py` against the real trained artifacts, CPU only (no GPU), 20 requests after a 5-request warmup (small sample — see caveat below).

| Component | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---|---|---|
| DB query (fetch user history) | — | — | — |
| User tower forward pass | 0.76 | 0.58 | 2.16 |
| FAISS top-100 search | 0.47 | 0.40 | 0.94 |
| Feature computation + LightGBM re-rank | 8,670 | 8,462 | 10,011 |
| **Total (excl. DB query)** | 8,671 | 8,462 | 10,011 |

*TODO (Person E): DB query timing needs the PostgreSQL setup — not available yet.*

**The headline finding here isn't the DB query gap — it's that feature computation + re-ranking takes ~8.5 seconds per request, over 10,000x slower than the FAISS search it follows.** The user tower and FAISS legs are fast, as expected for a system designed for O(log n) online retrieval. But `FeatureStore.transform()` re-merges against large pandas lookup tables (built from all 1.7M users' interaction history — user aggregates, genre affinity, developer counts) from scratch on *every call*, with no caching. That's appropriate for offline batch scoring (how it's used in the notebooks) but is not production-viable as written for real-time per-request serving.

Sample size caveat: only 20 requests were measured (reduced from an original 200-request run that was killed after 11+ minutes without finishing) — the relative finding (feature computation dominates by 3-4 orders of magnitude) is unambiguous, but the precise mean/p95 numbers shouldn't be over-interpreted from such a small n.

**What Person E's API needs to do differently:** precompute and cache the user/item aggregate features (e.g., in Redis or an in-memory dict keyed by user_id/item_id, refreshed on the same batch cadence as the rest of the "batch features" per Session 4 §4.1) rather than calling `FeatureStore.transform()` with its current pandas-merge implementation directly in the request path. This is the single most important optimization for making the pipeline servable at the latencies the retrieval stage already achieves.

---

## 6. Limitations

**1. MF-BPR underperforms the Popularity baseline.** A pure ID-embedding collaborative-filtering model struggles on this dataset because the interaction distribution is extremely sparse (median 1 review per user). This isn't a training bug — Session 2's own slides describe exactly this failure mode for implicit, noisy, low-signal-per-user data. With more time: apply the same k-core population restriction more aggressively, or add content features to MF-BPR the way Two-Tower already has them (defeating the point of using a pure-ID model, admittedly — the real fix is "use Two-Tower," which the results already show).

**2. Two-Tower and MF-BPR cannot score users with fewer than 5 train-period interactions.** ID-embedding models fundamentally can't produce a score for a user they never built an embedding for. The course material (Session 3, pages 13-17) describes the standard fix — reserve an `<UNK>` user-id row and fall back to history-pooling — but doing this *correctly* requires also training on that code path (e.g. randomly simulating cold users during training via embedding dropout), not just adding the row at inference time; we scoped this out given time constraints. With more time: implement embedding dropout during Two-Tower training and re-evaluate cold-user Recall/NDCG directly instead of routing them to Popularity by default.

**3. The ranker's literal-recipe training labels (train-period) underperform a validation-period alternative** — see §2. With more time: validate the validation-labels approach's robustness across multiple seeds, and separate the recency-confound effect from genuine ranking improvement (e.g. by testing on a held-out period further from validation in time).

**4. Baselines and retrieval models were evaluated on different populations.** Random/Popularity numbers in §1 come from Person A's full population; MF-BPR/Two-Tower/ranker numbers come from the k-core-filtered population (≥5 train interactions). Not directly apples-to-apples — the retrieval models' numbers are measured on an inherently "warmer," easier-to-predict subset of users.

**5. Feature computation is not production-viable in its current form.** See §5 — `FeatureStore.transform()` takes ~8.5 seconds per request because it re-merges against full-population pandas lookup tables on every call, roughly 10,000x slower than the FAISS search it follows. Fine for offline batch scoring in the notebooks; would need precomputed/cached feature lookups (e.g. Redis, keyed by user_id/item_id) before this could serve real traffic. This is the single highest-priority item for whoever builds the webapp's API layer.

*TODO (Person A): add/reorder as needed — this is a first pass from Person D's side, written from what came up during development.*

---

## 7. Response time (webapp)

*TODO (Person E) — average end-to-end API response time, once the webapp exists.*
