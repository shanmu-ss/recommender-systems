# Person A — Data & Evaluation: Summary

## What was done

- Loaded and cleaned the raw Steam data (`steam_reviews.json.gz` + `steam_games.json.gz`): parsed the Python-dict-literal format, dropped invalid/unmatched rows, collapsed duplicate reviews per (user, item) pair.
- Defined a positive interaction as `hours >= 1.0` (filters accidental launches/bounces), plus a `confidence = log1p(hours)` weight column for models that want engagement strength rather than a binary label.
- Subsampled to the assignment's 5M interaction cap — most recent 5M, applied **after** cleaning/thresholding so the cap reflects genuine interactions, not noise.
- Ran EDA: sparsity, hours distribution, long-tail concentration, temporal volume.
- Built the **mandatory time-based split** using a percentile cutoff (80/10/10 train/val/test) instead of a fixed calendar date, since interaction volume is heavily skewed toward the recent end of the timeline.
- Built the **shared evaluation pipeline** (`src/eval.py`): Recall@20, Recall@50, NDCG@10, Catalog Coverage — one implementation everyone imports, so all models are scored identically.
- Ran Random + Popularity baselines through that pipeline.
- Everything is narrated end-to-end in [`notebooks/01_data_preparation_person_a.ipynb`](notebooks/01_data_preparation_person_a.ipynb), executed with real output (no placeholder numbers).

## Key results

| Stage | Rows |
|---|---|
| Raw reviews | 7,793,069 |
| After cleaning | 6,859,848 |
| After positive threshold (hours ≥ 1.0) | 6,155,573 |
| After 5M subsample cap | 5,000,000 |
| Train (80.0%) | 4,000,452 — 2014-10-25 → 2017-08-05 |
| Val (10.6%) | 532,417 — 2017-08-05 → 2017-11-22 |
| Test (9.3%) | 467,131 — 2017-11-22 → 2018-01-05 |

| Baseline | Recall@20 | Recall@50 | NDCG@10 | Catalog Coverage |
|---|---|---|---|---|
| Random | 0.06% | 0.10% | 0.009% | 99.97% |
| Popularity | 16.43% | 22.88% | 4.45% | 0.25% |

## What each person uses

| Person | Takes from here | For |
|---|---|---|
| **B — MF-BPR** | `data_processed/train.parquet`, `val.parquet` (never `test.parquet` until final eval); `src/eval.py` | Training + hyperparameter tuning; final eval must call `evaluate_recommender` for comparability |
| **C — Two-tower** | Same as B, plus `data_processed/games_clean.parquet` if feeding genre/tag metadata into the item tower | Training, FAISS indexing, retrieval eval |
| **D — Ranking** | `train.parquet`/`val.parquet`/`test.parquet` + `games_clean.parquet` (genres, price, developer, release date for features); candidates from whichever retriever (B or C) performs best | Feature engineering + LightGBM; must reuse `src/eval.py` for the ablation table |
| **E — Webapp** | `games_clean.parquet` (title, genre, price for the DB); `reviews_clean_subsampled.parquet` / `test.parquet` as "user history" to simulate real-time serving | Populating Postgres, and the online inference path (DB → user tower → FAISS → LightGBM) |

**Rule that applies to everyone:** validation split is for tuning, test split is held out until final evaluation — don't touch it earlier.

All parquet artifacts live in `data_processed/` (gitignored — share via the team Drive folder, not git). Shared code (`src/eval.py`, `src/baselines.py`, `src/data.py`, `src/splits.py`) is in the repo under `src/`.
