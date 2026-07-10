# recommender-systems

Real-time recommendation system built on the Steam dataset (McAuley Lab) — retrieval (MF-BPR, two-tower), ranking (LightGBM), and a live-serving demo webapp.

## Setup

1. **Clone the repo and create a conda environment**
   ```bash
   git clone <repo-url>
   cd recommender-systems
   conda create -n steam-recsys python=3.10 -y
   conda activate steam-recsys
   ```
   (Already have a conda env you use for everything? `conda activate my-env` works too — just make sure it's the only env active, e.g. run `conda deactivate` first if you've also got a venv/other env layered on top, to avoid PATH conflicts between them.)

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**

   From https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data, download:
   - **Version 2: Review Data** → save as `dataset/steam_reviews.json.gz`
   - **Version 2: Item metadata** → save as `dataset/steam_games.json.gz`

   (Not Version 1 — it lacks per-interaction timestamps needed for the mandatory time-based split. See [PERSON_A_SUMMARY.md](PERSON_A_SUMMARY.md) for why.)

## Generate the processed data

Run the data prep notebook end-to-end — it loads the raw files, cleans them, applies the positive-interaction threshold, subsamples to the 5M cap, builds the time-based train/val/test split, and runs the Random/Popularity baselines:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_preparation_person_a.ipynb
```

(Or open `notebooks/01_data_preparation_person_a.ipynb` in Jupyter/Colab and run all cells — takes ~8-10 minutes, mostly spent parsing the 7.79M-row raw review file.)

This produces, under `data_processed/` (gitignored — not committed, share via the team Drive folder):

| File | Contents |
|---|---|
| `games_clean.parquet` | Cleaned item metadata |
| `reviews_clean_full.parquet` | Full cleaned+deduped interaction pool (pre-cap) |
| `reviews_clean_subsampled.parquet` | Final 5M positive interactions used for modeling |
| `train.parquet` / `val.parquet` / `test.parquet` | Time-based splits |

See [PERSON_A_SUMMARY.md](PERSON_A_SUMMARY.md) for the results and which file each team member's model should use.

## Repo structure

```
src/            shared code: data loading/cleaning, time split, eval pipeline, baselines
notebooks/      narrated notebooks (the project's main deliverable/report)
dataset/        raw downloaded files (gitignored)
data_processed/ generated parquet artifacts (gitignored)
```
