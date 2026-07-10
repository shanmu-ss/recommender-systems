"""Time-based train/val/test split.

Uses the percentile approach: sort all interactions by date, and cut by
percentile of elapsed time rather than a hand-picked calendar date. This
guarantees a target split ratio regardless of how activity is distributed
across the timeline (a fixed calendar date can accidentally yield a very
lopsided split if activity is skewed toward the end of the window, which is
the case here since the data was already subsampled to the most recent 5M
interactions).

Whole calendar days are kept together in one split (no splitting a single day
across train/val/test) so a user's same-day interactions can't leak across
the boundary.
"""
import pandas as pd


def time_percentile_split(df, date_col="date", val_frac=0.1, test_frac=0.1):
    """Split by percentile of the date distribution.

    Returns (train_df, val_df, test_df, cutoffs) where cutoffs is a dict with
    the actual calendar dates chosen for the val/test boundaries, for
    documentation in the notebook.
    """
    assert 0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1

    dates = df[date_col]
    val_cutoff = dates.quantile(1 - val_frac - test_frac)
    test_cutoff = dates.quantile(1 - test_frac)

    train_df = df[df[date_col] <= val_cutoff].reset_index(drop=True)
    val_df = df[(df[date_col] > val_cutoff) & (df[date_col] <= test_cutoff)].reset_index(drop=True)
    test_df = df[df[date_col] > test_cutoff].reset_index(drop=True)

    cutoffs = {"val_cutoff": val_cutoff, "test_cutoff": test_cutoff}

    total = len(df)
    print(
        f"[time_percentile_split] train={len(train_df):,} ({len(train_df) / total:.1%}) "
        f"| val={len(val_df):,} ({len(val_df) / total:.1%}) "
        f"| test={len(test_df):,} ({len(test_df) / total:.1%})\n"
        f"[time_percentile_split] val_cutoff={val_cutoff.date()}, test_cutoff={test_cutoff.date()}"
    )
    return train_df, val_df, test_df, cutoffs
