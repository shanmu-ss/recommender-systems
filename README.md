# Steam Real-Time Recommender System

End-to-end recommendation system on the [UCSD McAuley Lab Steam dataset](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data):
retrieval (**MF-BPR**, **Two-Tower** — from scratch in PyTorch, indexed with **FAISS**), ranking (**LightGBM LambdaRank**),
served live via **FastAPI + PostgreSQL + Streamlit** with `docker compose up`.

## Team

| Person | Role |
|---|---|
| **Junior** | Data & evaluation — EDA, time-based split, shared metrics pipeline, baselines, cold-start analysis, `ANALYSIS.md` (final comparison + limitations) |
| **Abdallah Khaled** | Retrieval — MF-BPR (NB03) and Two-Tower + FAISS (NB04) |
| **Sangeetha Radjavel** | Ranking — feature engineering + LightGBM LambdaRank (NB05), ablation & feature importance in `ANALYSIS.md` |
| **Shanmuga Perumal** | Webapp — PostgreSQL, FastAPI, Streamlit, Docker Compose, latency logging |

## Environment setup (uv)

Requires [uv](https://docs.astral.sh/uv/). One-time install on Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then, from this folder (`C:\dev\recommended_system\repo\recommender-systems`):

```powershell
uv sync                 # creates .venv with Python 3.11 + all project & dev dependencies
uv run jupyter lab      # launch JupyterLab to open the notebooks
```

Useful extras:

```powershell
uv run python -m ipykernel install --user --name recsys --display-name "Python (recsys)"   # register kernel for VS Code / Jupyter
uv add <package>        # add a new dependency (updates pyproject.toml + uv.lock)
uv sync --upgrade       # refresh lockfile to latest compatible versions
```

## Dataset

Local files live in `../../dataset/` (not committed). All four verified against the published UCSD statistics:

| File | Records | Role |
|---|---|---|
| `steam_games.json` (V2) | 32,135 games | Item metadata (genres, tags, price, developer, release date) |
| `australian_user_reviews.json` (V1) | 25,799 users / 59,305 reviews | Timestamped review interactions |
| `australian_users_items.json` (V1) | 88,310 users / 5,153,209 ownership rows | Playtime — implicit signal strength |
| `bundle_data.json` | 615 bundles | Optional bundle co-occurrence features |

Citations: Kang & McAuley (ICDM 2018) · Wan & McAuley (RecSys 2018) · Pathak, Gupta & McAuley (SIGIR 2017).

## Notebooks

| Notebook | Owner | Purpose |
|---|---|---|
| `notebooks/00_dataset_assessment.ipynb` | Junior | Profile all 4 raw files: schema, coverage, distributions, cross-file consistency, split-readiness |
| `notebooks/01_data_prep_eda_split.ipynb` | Junior | Clean data, EDA, time-based split, k-core filter |
| `notebooks/02_baselines_eval.ipynb` | Junior | Frozen eval protocol + Random & Popularity baselines |
| `notebooks/03_mf_bpr.ipynb` | Abdallah | MF-BPR from scratch |
| `notebooks/04_two_tower_faiss.ipynb` | Abdallah | Two-tower retrieval + FAISS indexing |
| `notebooks/05_ranking_lightgbm.ipynb` | Sangeetha | Feature engineering + LightGBM ranker |

## Retrieval and ranking notebooks

Notebooks 03-05 (MF-BPR, two-tower + FAISS, LightGBM ranking) read from `artifacts/`, which uses its own integer `uidx`/`iidx` vocabulary rather than raw string IDs (needed for embedding tables / FAISS). Build it once, after the processed data above exists:

```bash
python scripts/build_recsys_artifacts.py
```

This produces `artifacts/dataset_meta.json`, `artifacts/splits/{train,val,test}.parquet`, and `artifacts/items.parquet` from Person A's canonical `data_processed/*.parquet` — the single source of truth for every model. Item vocabulary = items seen in train (a collaborative model can't embed what it never saw); val/test rows referencing users/items outside that vocabulary are cold-start by construction and reported as a rate in `dataset_meta.json`, not silently dropped.

Then run in order:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_mf_bpr.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_two_tower_faiss.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_ranking_lightgbm.ipynb
```

Each writes its results/model files under `artifacts/<model>/` and small metric summaries under `artifacts/metrics/` (these are committed — large binaries like embeddings and FAISS indices are gitignored).

## Run the webapp (Docker)

Requires Docker Desktop and the trained artifacts (run notebooks 01–05 first, or use the committed `artifacts/` bundle).

```powershell
cd app
docker compose up --build
```

First boot builds the images (torch CPU wheel ~200 MB), seeds PostgreSQL with 12,774 items + 1.95M dataset interactions (~1–2 min, one-time), then:

| Service | URL |
|---|---|
| Streamlit frontend | http://localhost:8501 |
| FastAPI + Swagger | http://localhost:8000/docs |
| Latency metrics | http://localhost:8000/metrics/latency |

Sign in with a **demo persona** (real test-period dataset users — trained user-tower path), **create an account** to go through the cold-start onboarding wizard (genre picks → top-played game picks → pick-mean embedding), or **continue anonymous** for the popularity fallback. Every card shows the model that produced it; the footer shows per-component latency (db / tower / faiss / rank).

## Repo structure

```
src/              shared code: data loading/cleaning, time split, eval pipeline, baselines (Person A)
src/features.py   ranking feature engineering (Person D) -- FeatureStore, fit once / transform anywhere
src/recsys/       eval protocol + uidx/iidx helpers used by notebooks 03-05
scripts/          one-off pipeline/bridge scripts (see below)
notebooks/        narrated notebooks (the project's main deliverable/report): 00 assessment → 01 EDA & split → 02 baselines → 03 MF-BPR → 04 two-tower → 05 ranking
dataset/          raw downloaded files (gitignored)
data_processed/   generated parquet artifacts from Person A's pipeline (gitignored)
artifacts/        uidx/iidx-indexed splits + model outputs + metric summaries (large binaries gitignored)
app/              db/init.sql · api/ (FastAPI + serving core) · frontend/ (Streamlit) · docker-compose.yml
ANALYSIS.md       ablation, cold start, feature importance, latency, limitations
APPROACHES.md     key approach + validated results per notebook (defense prep)
```

### Scripts

| Script | Purpose |
|---|---|
| `scripts/run_person_a_pipeline.py` | Reproduces `data_processed/*.parquet` from `dataset/*.json.gz` without opening the notebook (same pipeline as `notebooks/01_data_preparation_person_a.ipynb`) |
| `scripts/build_recsys_artifacts.py` | Bridges `data_processed/*.parquet` into the `artifacts/` uidx/iidx layout notebooks 03-05 expect |
| `scripts/validate_features.py` | Sanity-checks `src/features.py`'s `FeatureStore` against real train/val data (NaN check, cold-start coverage) |
