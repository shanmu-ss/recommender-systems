# Key Approaches per Notebook — validated results

Revalidated 2026-07-10 against the artifacts each notebook wrote (`artifacts/`). All numbers below are from your GPU runs on the frozen split (seed 42, cutoffs 2017-08-26 / 2017-11-23, 152,452 users × 12,774 items, 1,745,230 / 125,150 / 81,879 rows — parquet counts match `dataset_meta.json` exactly).

---

## NB00 — Dataset Assessment

| Key approach | Why it matters |
|---|---|
| Reference-count validation | All 5 files checked against published UCSD stats; V2 matches **exactly** (7,793,069 / 2,567,538 / 15,474) — proves nothing was truncated in download |
| Python-literal parsing (`ast.literal_eval`) | The dumps are Py2 repr lines, not JSON — `json.loads` fails on them |
| Role assignment per file | V2 reviews = interactions + time axis; steam_games = item features; V1 reviews = sentiment side-signal; V1 items = playtime features (no timestamps → excluded from split duty); bundles = optional |
| Quirk inventory | 10.7% exact scrape dupes, `username` as user key (user_id only ~40% coverage), mixed-type prices, no image field (Steam CDN by app id), median 15.3h played at review time |

## NB01 — Data Prep, EDA, Time-Based Split

| Key approach | Why it matters |
|---|---|
| Parse-once parquet cache | 4.3 GB raw → seconds on re-run |
| Ordered cleaning with row accounting | nulls → exact dupes (−833K) → first-interaction per (user, item): 7.79M → 6.89M, every drop printed |
| **Positive = a review** | Median 15h in-game at review time = real engagement; sentiment deliberately not filtered (retrieval predicts interaction, not praise) |
| **Most-recent-5M subsample** | Project cap + contiguous timeline + matches deployment recency (window 2015-04 → 2018-01) |
| **Time-based 80/10/10 split with assertion** | `max(train) < min(val) ≤ max(val) < min(test)` enforced in code; random split = leakage = 0 points |
| k-core ≥5 **after** the cutoff, train-period counts only | Filtering before the cutoff would peek at the future |
| Catalog = train items; cold rates reported | 18.0% val / 24.3% test interactions on cold items — quantified for ANALYSIS.md, excluded from GT (unrecoverable by CF) |

## NB02 — Frozen Evaluation + Baselines

| Key approach | Why it matters |
|---|---|
| One shared `evaluate()` code path | Model differences can never hide in metric implementation differences |
| Train-item masking per user | Re-recommending consumed items is trivially right and practically useless |
| Recall@K ÷ \|relevant\| (not min(K,·)), NDCG@10 binary + log₂ discount, Coverage@20 | Exact S1 formulas; coverage separates "accurate" from "same head for everyone" |
| **Results:** Popularity test R@20 **0.1141**, NDCG **0.0341**, coverage **0.42%**; Random 0.0016 / 100% | The floor every model must clear; random sanity-checks the pipeline for leaks |

## NB03 — MF-BPR from scratch

| Key approach | Why it matters |
|---|---|
| BPR pairwise loss, `softplus(-x)` stable form, from-scratch loop | Optimizes ranking directly on implicit data (S2 §2.4); constraint: no rec-libraries |
| Item bias term `b_i` | Absorbs popularity so embeddings encode taste |
| **Popularity^0.75 negative sampling** + one collision re-draw | S2 §2.5 recommended middle ground: informative negatives without head fixation |
| Batch-local L2 regularization | Correct SGD translation of λ‖Θ‖²; no over-decay of rarely seen users |
| Grid on validation only (k, lr) → best k=64, lr=1e-3 | val R@20 0.1155 (beats popularity val 0.1122) |
| **Results (test, once):** R@20 **0.1100** ≈ popularity 0.1141, NDCG 0.0336, coverage 0.90% (2.1×) | Honest near-tie: with 1-item median histories, ID-only MF ≈ counting. That *finding* feeds ANALYSIS.md |

## NB04 — Two-Tower + FAISS

| Key approach | Why it matters |
|---|---|
| Independent towers, dot-product scoring, L2-normalized outputs | Enables offline item embeddings + ANN serving (S3 §3.2-3.3) |
| Item tower content features (genres, price, year, EA, popularity) | Cold-item rescue — 24% of test interactions are on cold/thin items |
| History mean-pooling (last 20), **strictly-before-t training windows** | YouTube-style user signal without within-train leakage |
| In-batch negatives + softmax CE | Free negatives, no extra forward passes |
| **logQ sampling-bias correction** (+ duplicate masking) | The decisive fix: uncorrected run peaked at R@20 **0.041** (below popularity!) with 95% coverage — the classic popularity-penalty pathology. With logQ: **0.144**. 3.5× improvement, and it doubles as the project bonus item |
| τ grid {0.05, 0.07, 0.1} on val → **τ=0.1** | val 0.1442 → test 0.1439 — near-perfect generalization of the selection |
| Per-τ disk checkpoints + restart-safe Section 5 | Kernel death costs nothing (learned the hard way) |
| FAISS `IndexFlatIP` (exact), equality assert vs matmul | Flat is right at 12.7K items; IVF documented as unnecessary |
| **Results (test):** R@20 **0.1439** (+26% vs pop), R@50 0.2507, NDCG **0.0523** (+54%), coverage **33.7%** (80×) | Clear Gate-4 win |

**Early stopping — validated healthy.** τ=0.05 peaked ep1 (0.1439), stopped ep4; τ=0.07 peaked **ep2** (0.1438), stopped ep5; τ=0.1 peaked **ep2** (0.1442), stopped ep5 — patience 3 consumed correctly, best weights restored each time. Two epochs to peak is *fast convergence*, not failure: one epoch already shows the model 1.7M pairs against a 12.7K catalog. The post-peak pattern (coverage keeps climbing while recall drifts down) is mild over-spreading — a good ANALYSIS.md observation. Contrast with the pre-logQ run, where "peak at epoch 1" was a symptom of a broken objective.

## NB05 — Feature Engineering + LightGBM LambdaRank

| Key approach | Why it matters |
|---|---|
| Retriever chosen on **validation** (two_tower 0.1442 > MF 0.1155) | Test never influences design |
| Leakage geometry: features from train period, labels from val period, test once | The defense-critical property of ranker training |
| 12 features across all four required types | user (cnt, recency, hours, F2P), item (pop, pop-30d, age, hours, price), cross (genre affinity, F2P match, overlap), retrieval score |
| LambdaRank grouped by user, group-aware 15% early-stop split | best_iteration = 80 of 400 (early stopping worked) |
| Ablation on identical candidates | Isolates ranking contribution from retrieval quality |
| **Results (test):** rerank lifts R@10 0.0903→**0.1162** (+29%), R@20 0.1439→**0.1764** (+23%), NDCG@10 0.0523→**0.0645** (+23%), coverage ~unchanged (0.329) | Clear Gate-5 uplift |
| Feature importance (gain): **item_pop_30d** ≫ item_mean_hours > retrieval_score > item_pop … | Temporal popularity dominates — the ranker adds recency the static retriever can't see; all 12 features contribute |

---

## Final comparison (test set, evaluated once)

| Model | R@10 | R@20 | R@50 | NDCG@10 | Coverage@20 |
|---|---|---|---|---|---|
| Random | 0.0008 | 0.0016 | 0.0039 | 0.0004 | 100% |
| Popularity | 0.0601 | 0.1141 | 0.1916 | 0.0341 | 0.42% |
| MF-BPR | 0.0608 | 0.1100 | 0.1958 | 0.0336 | 0.90% |
| Two-Tower (τ=0.1, logQ) | 0.0903 | 0.1439 | 0.2507 | 0.0523 | 33.7% |
| **Two-Tower + LightGBM** | **0.1162** | **0.1764** | — | **0.0645** | 32.9% |

*Every stage of the pipeline earns its place: features beat IDs (two-tower vs MF), correction beats naïveté (logQ), and re-ranking beats retrieval order (+23% NDCG on the same candidates).*

**Open niceties (non-blocking):** rerank Recall@50 not computed in the ablation (candidates allow it — one-line change); MF coverage identical on val/test (weak personalization concentrates on the same ~115 items — itself an ANALYSIS.md observation).
