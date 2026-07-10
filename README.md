# Steam Real-Time Recommender System

End-to-end recommendation system on the [UCSD McAuley Lab Steam dataset](https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data):
retrieval (**MF-BPR**, **Two-Tower** — from scratch in PyTorch, indexed with **FAISS**), ranking (**LightGBM LambdaRank**),
served live via **FastAPI + PostgreSQL + Streamlit** with `docker compose up`.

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

| Notebook | Purpose |
|---|---|
| `notebooks/00_dataset_assessment.ipynb` | Profile all 4 raw files: schema, coverage, distributions, cross-file consistency, split-readiness |

## Repo layout (target)

```
notebooks/    # 00 assessment → 01 EDA & split → 02 baselines → 03 MF-BPR → 04 two-tower → 05 ranking
src/          # shared code (eval pipeline, models, features)
app/          # FastAPI backend + Streamlit frontend + docker-compose.yml
ANALYSIS.md   # ablation, cold start, feature importance, latency, limitations
```
