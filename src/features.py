from pathlib import Path

import holidays
import numpy as np
import pandas as pd

DATETIME_COL = "datetime"
TARGET_COL = "National Hourly Demand"

REGION_COLS = [
    "Northen Region Hourly Demand",
    "Western Region Hourly Demand",
    "Eastern Region Hourly Demand",
    "Southern Region Hourly Demand",
    "North-Eastern Region Hourly Demand",
]

# Must exactly match the column order used to train XGBoost in Phase 4/7
FEATURE_COLS = [
    "hour", "day_of_week", "month", "year", "is_weekend", "is_holiday",
    "lag_1hr", "lag_24hr", "lag_168hr",
    "rolling_avg_3hr", "rolling_avg_6hr", "rolling_avg_24hr",
    "max_temp", "Monthly_load",
] + REGION_COLS


def add_time_features(df: pd.DataFrame, datetime_col: str = DATETIME_COL) -> pd.DataFrame:
    """Same logic as Phase 4 — hour/day/month/year, is_weekend, is_holiday."""
    df = df.copy()
    df["hour"] = df[datetime_col].dt.hour
    df["day_of_week"] = df[datetime_col].dt.dayofweek
    df["month"] = df[datetime_col].dt.month
    df["year"] = df[datetime_col].dt.year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    years_present = df["year"].unique().tolist()
    india_holidays = holidays.India(years=years_present)
    holiday_dates = set(pd.Timestamp(d).normalize() for d in india_holidays.keys())
    df["is_holiday"] = df[datetime_col].dt.normalize().isin(holiday_dates).astype(int)
    return df


def compute_lag_and_rolling(history: pd.Series, target_dt: pd.Timestamp) -> dict:
    """Compute lag_1hr/24hr/168hr and rolling averages for one target timestamp,
    using whatever values (real or previously predicted) exist in `history` —
    a datetime-indexed Series of the target variable up to (not including)
    target_dt. This is what makes recursive multi-step forecasting possible:
    each step's prediction gets appended to `history` before computing the
    next step's features.
    """
    def lag(hours):
        ts = target_dt - pd.Timedelta(hours=hours)
        return history.get(ts, np.nan)

    def rolling(window):
        recent = history.loc[:target_dt - pd.Timedelta(hours=1)].tail(window)
        return float(recent.mean()) if len(recent) > 0 else np.nan

    return {
        "lag_1hr": lag(1),
        "lag_24hr": lag(24),
        "lag_168hr": lag(168),
        "rolling_avg_3hr": rolling(3),
        "rolling_avg_6hr": rolling(6),
        "rolling_avg_24hr": rolling(24),
    }