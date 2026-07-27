from pathlib import Path

import numpy as np
import pandas as pd

DATETIME_COL = "datetime"


def build_climatology(clean_df: pd.DataFrame, value_cols: list) -> pd.DataFrame:
    """Average value per (month, hour) across all historical years.

    Used to ESTIMATE exogenous inputs (temperature, regional demand) for dates
    beyond the dataset's real coverage, since true future values for these
    don't exist. This is a standard practical substitute, not a real
    measurement — predictions relying on it should be treated as
    approximate, and this should be clearly labeled in the dashboard.
    """
    df = clean_df.copy()
    df["month"] = df[DATETIME_COL].dt.month
    df["hour"] = df[DATETIME_COL].dt.hour
    return df.groupby(["month", "hour"])[value_cols].mean()


def estimate_value(climatology: pd.DataFrame, value_col: str, dt: pd.Timestamp) -> float:
    """Look up the climatological average for a given timestamp's (month, hour)."""
    key = (dt.month, dt.hour)
    if key in climatology.index:
        return float(climatology.loc[key, value_col])
    # Fallback: average across the whole month if the exact hour is missing
    month_mask = climatology.index.get_level_values("month") == dt.month
    return float(climatology.loc[month_mask, value_col].mean())