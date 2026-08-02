"""
src/features.py

Reusable feature engineering functions. These MUST mirror Phase 4
(notebooks/04_feature_engineering.py) exactly — same lag hours, same
rolling windows, same holiday flags — because the trained XGBoost/LSTM/GRU
models expect features built the identical way.

Used by:
  - src/predict.py, to rebuild features for recursive future forecasting
    (each predicted step needs its lag/rolling features recomputed before
    it can be fed back in as input for the next step).
"""

import pandas as pd

try:
    import holidays as holidays_lib
except ImportError:
    holidays_lib = None

LAG_HOURS = [1, 24, 168]        # 1hr, 24hr, 1 week
ROLLING_WINDOWS = [3, 6, 24]    # hours


def add_calendar_features(df: pd.DataFrame, datetime_index: bool = True) -> pd.DataFrame:
    """Step 1 & 2 from Phase 4 — hour/day/month/year + is_weekend/is_holiday."""
    df = df.copy()
    idx = df.index if datetime_index else pd.to_datetime(df["datetime"])

    df["hour"] = idx.hour
    df["day_of_week"] = idx.dayofweek
    df["month"] = idx.month
    df["year"] = idx.year
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    if holidays_lib is not None:
        years = sorted(set(idx.year))
        india_holidays = holidays_lib.India(years=years)
        df["is_holiday"] = idx.normalize().isin(india_holidays).astype(int)
    else:
        # holidays library not installed — default to 0 rather than crash.
        # pip install holidays to enable this properly.
        df["is_holiday"] = 0

    return df


def add_lag_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Step 3 from Phase 4 — lag 1hr, 24hr, 168hr."""
    df = df.copy()
    for lag in LAG_HOURS:
        df[f"lag_{lag}hr"] = df[target_col].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Step 4 from Phase 4 — rolling averages 3hr, 6hr, 24hr.
    Shifted by 1 so the current row never sees its own value (no leakage)."""
    df = df.copy()
    for window in ROLLING_WINDOWS:
        df[f"rolling_avg_{window}hr"] = (
            df[target_col].shift(1).rolling(window=window).mean()
        )
    return df


def build_features(df: pd.DataFrame, target_col: str = "National") -> pd.DataFrame:
    """
    Full Phase 4 pipeline in one call — calendar + lag + rolling features.
    Expects a datetime-indexed dataframe (e.g. from load_data.load_clean_data()).
    """
    df = add_calendar_features(df)
    df = add_lag_features(df, target_col)
    df = add_rolling_features(df, target_col)
    return df


def feature_columns() -> list:
    """
    The exact feature column list the XGBoost model was trained on.
    ⚠️ Verify this against your actual featured_data.csv columns
    (minus the target/datetime columns) — reorder/edit if it doesn't match.
    """
    cols = ["hour", "day_of_week", "month", "year", "is_weekend", "is_holiday"]
    cols += [f"lag_{lag}hr" for lag in LAG_HOURS]
    cols += [f"rolling_avg_{w}hr" for w in ROLLING_WINDOWS]
    cols += ["max_temp", "Monthly_load"]
    cols += [
        "Northen Region Hourly Demand",
        "Western Region Hourly Demand",
        "Eastern Region Hourly Demand",
        "Southern Region Hourly Demand",
        "North-Eastern Region Hourly Demand",
    ]
    return cols