"""
src/load_data.py

Reusable data loading functions, shared by the training notebooks and the
Streamlit dashboard (dashboard/pages/01_overview.py in particular).

⚠️ IMPORTANT — adjust CONFIG below to match your actual column headers.
This was written from the PROJECT_SUMMARY handoff doc, not by inspecting
clean_data.csv directly. If a column name is wrong, every function here
will raise a clear KeyError telling you what it expected — fix the CONFIG
value and everything downstream keeps working.
"""

import os
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG — adjust these to match your real column names if needed
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLEAN_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "clean_data.csv")
FEATURED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "featured_data.csv")

DATETIME_COL = "datetime"
TEMP_COL = "max_temp"

# National + 5 regional demand columns, per PROJECT_SUMMARY.pdf
REGION_COLUMNS = ["National Hourly Demand", "Northen Region Hourly Demand", "Western Region Hourly Demand", "Eastern Region Hourly Demand", "Southern Region Hourly Demand", "North-Eastern Region Hourly Demand"]

# The single column every model in Phases 5-10 was actually trained on.
# Per Phase 12 spec's "Open Decisions": only National is currently supported
# by the trained models. Region filtering on Page 1 (Overview) can still
# work for all regions since that's just a display chart, not a prediction.
TARGET_COL = "National Hourly Demand"
SCALED_TARGET_COL = "National Hourly Demand (scaled)"


def load_clean_data() -> pd.DataFrame:
    """
    Load the Phase 3 output (clean_data.csv), parse the datetime column,
    and set it as the index. Used by Page 1 (Overview) and Page 4
    (Anomaly Detection).
    """
    if not os.path.exists(CLEAN_DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {CLEAN_DATA_PATH}. Run Phase 3 "
            f"(notebooks/03_cleaning_preprocessing.py) first, or copy your "
            f"clean_data.csv into data/processed/."
        )
    df = pd.read_csv(CLEAN_DATA_PATH)

    if DATETIME_COL not in df.columns:
        raise KeyError(
            f"Expected a '{DATETIME_COL}' column in clean_data.csv but found: "
            f"{df.columns.tolist()}. Update DATETIME_COL in src/load_data.py."
        )

    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).set_index(DATETIME_COL)
    return df


def load_featured_data() -> pd.DataFrame:
    """
    Load the Phase 4 output (featured_data.csv) — hour/day/month/year,
    is_weekend, is_holiday, lag features, rolling averages, temperature.
    Used by src/predict.py for XGBoost/LSTM/GRU predictions.
    """
    if not os.path.exists(FEATURED_DATA_PATH):
        raise FileNotFoundError(
            f"Could not find {FEATURED_DATA_PATH}. Run Phase 4 "
            f"(notebooks/04_feature_engineering.py) first, or copy your "
            f"featured_data.csv into data/processed/."
        )
    df = pd.read_csv(FEATURED_DATA_PATH)

    if DATETIME_COL not in df.columns:
        raise KeyError(
            f"Expected a '{DATETIME_COL}' column in featured_data.csv but found: "
            f"{df.columns.tolist()}. Update DATETIME_COL in src/load_data.py."
        )

    df[DATETIME_COL] = pd.to_datetime(df[DATETIME_COL])
    df = df.sort_values(DATETIME_COL).set_index(DATETIME_COL)
    return df


def get_available_regions(df: pd.DataFrame) -> list:
    """Returns the subset of REGION_COLUMNS actually present in a dataframe."""
    return [c for c in REGION_COLUMNS if c in df.columns]


def get_last_known_date() -> pd.Timestamp:
    """
    The dataset's last real timestamp (per PROJECT_SUMMARY, 2024-04-30).
    Used by Page 2 (Predict) to build the "Future" forecast disclaimer
    and as the anchor point for recursive forecasting.
    """
    df = load_clean_data()
    return df.index.max()