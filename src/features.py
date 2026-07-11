"""Feature engineering for the LightGBM ranker (Person D).

Feature categories follow the course's Session 4 framework: user, item,
context, and interaction crosses. There is no impression log for Steam (this
is the "offline/project" case from the slides, not a production click log),
so there is no impression-feature category here -- negatives for the ranker
come from retrieved-but-not-interacted candidates instead (built downstream,
once a retriever is available).

All aggregate features are fit once from a frozen `interactions` split
(train) and a frozen `reference_date` (train's max date). Scoring val/test
(or live) candidates reuses those frozen lookups rather than recomputing
from val/test data -- this mirrors the "batch features" pattern from the
slides (pre-computed, frozen at serving time) and avoids leaking
future information into engineered features.

`FeatureStore.fit` is called once, offline, on the train split.
`FeatureStore.transform` is the function handed off to Person E: given
arbitrary (user_id, item_id) candidate pairs at request time, it returns the
same flat numeric feature vectors the ranker was trained on.
"""
import numpy as np
import pandas as pd

USER_FEATURE_COLS = [
    "user_total_playtime_hours",
    "user_num_games",
    "user_avg_hours_per_game",
    "user_days_since_last_interaction",
]

ITEM_FEATURE_COLS = [
    "item_num_interactions",
    "item_interactions_last_30d",
    "item_avg_hours",
    "item_price",
    "item_is_free",
    "item_days_since_release",
    "item_developer_popularity",
]

CONTEXT_FEATURE_COLS = ["context_dow_sin", "context_dow_cos", "context_is_weekend"]

CROSS_FEATURE_COLS = [
    "user_item_genre_affinity",
    "user_item_price_delta",
    "user_developer_familiarity",
    "user_item_f2p_match",
]

RETRIEVAL_FEATURE_COLS = ["retrieval_score"]

ALL_FEATURE_COLS = (
    USER_FEATURE_COLS
    + ITEM_FEATURE_COLS
    + CONTEXT_FEATURE_COLS
    + CROSS_FEATURE_COLS
    + RETRIEVAL_FEATURE_COLS
    + ["is_new_item"]
)


def _decay_weight(days_ago, halflife_days):
    return 0.5 ** (days_ago.clip(lower=0) / halflife_days)


# ---------------------------------------------------------------------------
# User features
# ---------------------------------------------------------------------------

def compute_user_features(interactions, reference_date):
    """Per-user lifetime aggregates: activity level, breadth, depth, recency."""
    feats = interactions.groupby("user_id").agg(
        user_total_playtime_hours=("hours", "sum"),
        user_num_games=("item_id", "nunique"),
        user_avg_hours_per_game=("hours", "mean"),
        user_last_interaction_date=("date", "max"),
    )
    feats["user_days_since_last_interaction"] = (
        reference_date - feats["user_last_interaction_date"]
    ).dt.days
    return feats.drop(columns=["user_last_interaction_date"])


def compute_user_avg_spend(interactions, games):
    """Average price of games a user has played -- feeds the price_delta cross."""
    merged = interactions.merge(games[["item_id", "price"]], on="item_id", how="left")
    return merged.groupby("user_id")["price"].mean().rename("user_avg_spend")


def compute_user_genre_affinity(interactions, games, reference_date, halflife_days=30):
    """{(user_id, genre): recency-weighted affinity}, long-format DataFrame.

    Session 4's "Level 2" cross: weight = 0.5 ** (days_ago / halflife), summed
    per (user, genre) across the user's history. halflife=30 days is a
    games/films-scale choice (weeks-to-months durable interest), not a news-scale
    hours-decay -- see Session 4 slide 11.
    """
    exploded = interactions.merge(games[["item_id", "genres"]], on="item_id", how="left")
    exploded = exploded.explode("genres").dropna(subset=["genres"])
    days_ago = (reference_date - exploded["date"]).dt.days
    exploded = exploded.assign(weight=_decay_weight(days_ago, halflife_days))
    return (
        exploded.groupby(["user_id", "genres"])["weight"]
        .sum()
        .rename("affinity")
        .reset_index()
    )


def compute_user_developer_counts(interactions, games):
    """{(user_id, developer): count of past interactions} -- feeds developer familiarity."""
    merged = interactions.merge(games[["item_id", "developer"]], on="item_id", how="left")
    return merged.groupby(["user_id", "developer"]).size().rename("count").reset_index()


def compute_user_free_ratio(interactions, games):
    """Fraction of a user's played games that are free-to-play -- feeds the f2p_match cross."""
    is_free = (games["price"] == 0).rename("is_free")
    item_is_free = pd.DataFrame({"item_id": games["item_id"], "is_free": is_free})
    merged = interactions.merge(item_is_free, on="item_id", how="left")
    return merged.groupby("user_id")["is_free"].mean().rename("user_free_ratio")


# ---------------------------------------------------------------------------
# Item features
# ---------------------------------------------------------------------------

def compute_item_features(interactions, games, reference_date):
    """Per-item aggregates: popularity, momentum, engagement quality, price, freshness."""
    feats = interactions.groupby("item_id").agg(
        item_num_interactions=("user_id", "nunique"),
        item_avg_hours=("hours", "mean"),
    )

    recent = interactions[interactions["date"] > reference_date - pd.Timedelta(days=30)]
    recent_counts = recent.groupby("item_id").size()
    feats["item_interactions_last_30d"] = recent_counts.reindex(feats.index, fill_value=0)

    meta = games.set_index("item_id")[["price", "release_date", "developer"]]
    feats = feats.join(meta, how="left")

    feats["item_price"] = feats["price"].fillna(feats["price"].median())
    feats["item_is_free"] = (feats["item_price"] == 0).astype(int)

    days_since_release = (reference_date - feats["release_date"]).dt.days.clip(lower=0)
    feats["item_days_since_release"] = days_since_release.fillna(days_since_release.median())

    dev_totals = feats.groupby("developer")["item_num_interactions"].transform("sum")
    feats["item_developer_popularity"] = dev_totals.fillna(0)

    return feats.drop(columns=["price", "release_date", "developer"])


# ---------------------------------------------------------------------------
# Context features (day-level dates only -- no hour-of-day in this dataset)
# ---------------------------------------------------------------------------

def compute_context_features(dates):
    dow = dates.dt.dayofweek
    return pd.DataFrame(
        {
            "context_dow_sin": np.sin(2 * np.pi * dow / 7),
            "context_dow_cos": np.cos(2 * np.pi * dow / 7),
            "context_is_weekend": (dow >= 5).astype(int),
        },
        index=dates.index,
    )


# ---------------------------------------------------------------------------
# Cross features
# ---------------------------------------------------------------------------

def compute_genre_match_score(pairs, games, genre_affinity):
    """Sum of the user's recency-weighted genre affinity over the item's genres.

    `pairs` needs user_id, item_id columns; index is preserved in the output.
    """
    exploded = pairs[["user_id", "item_id"]].reset_index(names="_row")
    exploded = exploded.merge(games[["item_id", "genres"]], on="item_id", how="left")
    exploded = exploded.explode("genres").dropna(subset=["genres"])
    exploded = exploded.merge(genre_affinity, on=["user_id", "genres"], how="left")
    exploded["affinity"] = exploded["affinity"].fillna(0.0)
    scores = exploded.groupby("_row")["affinity"].sum()
    return scores.reindex(pairs.index, fill_value=0.0)


def compute_developer_familiarity(pairs, games, user_developer_counts, own_interactions=None):
    """Count of the user's past interactions with this item's developer,
    leave-one-out: if the candidate item itself is one of the user's own
    train interactions, its own contribution is excluded.

    Without this, a candidate that IS a genuine positive gets its own
    interaction counted toward "how many games has this user played from
    this developer" -- since per-(user, developer) counts are often small
    (1-3), that +1 can dominate the count for positives specifically. This
    only matters when candidates include the user's own train items (as
    ranker training rows do, per the literal course recipe -- serving-time
    candidates from a real retriever already exclude seen items, so the
    correction is a no-op there).
    """
    item_dev = games.set_index("item_id")["developer"]
    tmp = pairs[["user_id", "item_id"]].copy()
    tmp["developer"] = tmp["item_id"].map(item_dev)
    merged = tmp.merge(user_developer_counts, on=["user_id", "developer"], how="left")
    merged.index = pairs.index
    count = merged["count"].fillna(0.0)

    if own_interactions is not None:
        pair_idx = pd.MultiIndex.from_arrays([pairs["user_id"], pairs["item_id"]])
        own_idx = pd.MultiIndex.from_arrays(
            [own_interactions["user_id"], own_interactions["item_id"]]
        )
        is_own = pd.Series(pair_idx.isin(own_idx), index=pairs.index)
        count = (count - is_own.astype(float)).clip(lower=0.0)
    return count


def compute_price_delta(pairs, item_price, user_avg_spend):
    """item_price - user's average historical spend (positive = pricier than usual)."""
    ip = pairs["item_id"].map(item_price)
    us = pairs["user_id"].map(user_avg_spend)
    return (ip - us).fillna(0.0)


# ---------------------------------------------------------------------------
# FeatureStore: fit once offline on train, transform() at train/val/test/live time
# ---------------------------------------------------------------------------

class FeatureStore:
    """Fit once on the train split; `.transform()` on arbitrary (user_id,
    item_id) candidate pairs afterwards -- including cold users/items not
    seen during fit, and including live candidates from FAISS at request
    time. Pickle this alongside the trained LightGBM model so Person E's API
    computes the exact same features the ranker was trained on.
    """

    def __init__(self, halflife_days=30):
        self.halflife_days = halflife_days

    def fit(self, interactions, games):
        self.reference_date = interactions["date"].max()
        self.games = games.reset_index(drop=True)

        self.user_features = compute_user_features(interactions, self.reference_date)
        self.item_features = compute_item_features(interactions, games, self.reference_date)
        self.user_avg_spend = compute_user_avg_spend(interactions, games)
        self.user_free_ratio = compute_user_free_ratio(interactions, games)
        self.genre_affinity = compute_user_genre_affinity(
            interactions, games, self.reference_date, self.halflife_days
        )
        self.user_developer_counts = compute_user_developer_counts(interactions, games)
        self.own_interactions = interactions[["user_id", "item_id"]].reset_index(drop=True)
        self.item_price = self.item_features["item_price"]

        # cold-start defaults: category/global average, never zero (Session 4, slide 17)
        self._user_defaults = self.user_features.median(numeric_only=True)
        self._item_defaults = self.item_features.median(numeric_only=True)
        self._global_avg_spend = self.user_avg_spend.median()
        self._global_free_ratio = self.user_free_ratio.median()
        return self

    def transform(self, pairs):
        """pairs: DataFrame with user_id, item_id, and optionally date (falls
        back to the fit reference_date if omitted -- e.g. for live serving
        where "now" should be used instead) and retrieval_score (the
        candidate-generating retriever's own score for this pair -- passed
        through as a feature since it's typically the single strongest
        signal; defaults to 0.0 when not supplied).

        Returns a numeric feature DataFrame aligned to pairs.index, column
        order = features.ALL_FEATURE_COLS, ready to hand to LightGBM.
        """
        out = pd.DataFrame(index=pairs.index)

        uf = pairs[["user_id"]].join(self.user_features, on="user_id")
        is_new_user = uf[USER_FEATURE_COLS[0]].isna()
        for col in USER_FEATURE_COLS:
            out[col] = uf[col].fillna(self._user_defaults[col]).values

        itf = pairs[["item_id"]].join(self.item_features, on="item_id")
        out["is_new_item"] = itf[ITEM_FEATURE_COLS[0]].isna().astype(int).values
        for col in ITEM_FEATURE_COLS:
            out[col] = itf[col].fillna(self._item_defaults[col]).values

        dates = pairs["date"] if "date" in pairs.columns else pd.Series(
            self.reference_date, index=pairs.index
        )
        ctx = compute_context_features(dates)
        for col in CONTEXT_FEATURE_COLS:
            out[col] = ctx[col].values

        out["user_item_genre_affinity"] = compute_genre_match_score(
            pairs, self.games, self.genre_affinity
        ).values
        out["user_developer_familiarity"] = compute_developer_familiarity(
            pairs, self.games, self.user_developer_counts, own_interactions=self.own_interactions
        ).values
        user_spend = pairs["user_id"].map(self.user_avg_spend).fillna(self._global_avg_spend)
        out["user_item_price_delta"] = (out["item_price"].values - user_spend.values)

        user_free_ratio = pairs["user_id"].map(self.user_free_ratio).fillna(self._global_free_ratio)
        out["user_item_f2p_match"] = (user_free_ratio.values * out["item_is_free"].values)

        out["retrieval_score"] = (
            pairs["retrieval_score"].values if "retrieval_score" in pairs.columns else 0.0
        )

        out["is_new_user"] = is_new_user.astype(int).values

        return out[ALL_FEATURE_COLS + ["is_new_user"]]
