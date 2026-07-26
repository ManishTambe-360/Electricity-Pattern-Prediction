import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SCALER_DIR = BASE_DIR / "data" / "scalers"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
SCALER_DIR.mkdir(parents=True, exist_ok=True)

LOAD_FILE = RAW_DIR / "hourlyLoadDataIndia.xlsx"
TEMP_FILE = RAW_DIR / "monthly_temp.xlsx"

# Confirmed column names
DATETIME_COL = "datetime"
NATIONAL_COL = "National Hourly Demand"
REGION_COLS = [
    "Northen Region Hourly Demand",
    "Western Region Hourly Demand",
    "Eastern Region Hourly Demand",
    "Southern Region Hourly Demand",
    "North-Eastern Region Hourly Demand",
]
YEAR_COL = "Year"
MONTH_COL = "Month"
MONTHLY_LOAD_COL = "Monthly_load"
MAX_TEMP_COL = "max_temp"

LOAD_COLS = [NATIONAL_COL] + REGION_COLS
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ---------------------------------------------------------------------------
# Load raw data
# ---------------------------------------------------------------------------
load_df = pd.read_excel(LOAD_FILE)
load_df.columns = [str(c).strip() for c in load_df.columns]
load_df[DATETIME_COL] = pd.to_datetime(load_df[DATETIME_COL])
load_df = load_df.sort_values(DATETIME_COL).reset_index(drop=True)

temp_df = pd.read_excel(TEMP_FILE)
temp_df.columns = [str(c).strip() for c in temp_df.columns]

print(f"Raw load data: {load_df.shape}")
print(f"Raw temp data: {temp_df.shape}")

# ---------------------------------------------------------------------------
# Handle missing timestamps (forward fill)
# ---------------------------------------------------------------------------
full_range = pd.date_range(load_df[DATETIME_COL].min(), load_df[DATETIME_COL].max(), freq="H")
load_df = load_df.set_index(DATETIME_COL).reindex(full_range)
load_df.index.name = DATETIME_COL

n_filled = load_df[NATIONAL_COL].isna().sum()
load_df[LOAD_COLS] = load_df[LOAD_COLS].ffill()
# In case the series starts with a gap, back-fill any remaining leading NaNs
load_df[LOAD_COLS] = load_df[LOAD_COLS].bfill()

load_df = load_df.reset_index()
print(f"Timestamps forward-filled: {n_filled}")
print(f"Load data after reindexing to full hourly range: {load_df.shape}")

# ---------------------------------------------------------------------------
# Remove / cap extreme outliers (IQR method, capped not dropped, per column)
# ---------------------------------------------------------------------------
def cap_outliers_iqr(df: pd.DataFrame, cols: list, factor: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"  {col}: capped {n_outliers} outliers "
              f"(bounds: {lower:.2f} to {upper:.2f})")
    return df

print("\nCapping outliers (IQR method):")
load_df = cap_outliers_iqr(load_df, LOAD_COLS)

# ---------------------------------------------------------------------------
# Merge temperature data with load data
# (temp is monthly -> broadcast to every hour within that Year+Month)
# ---------------------------------------------------------------------------
load_df["year"] = load_df[DATETIME_COL].dt.year
load_df["month_num"] = load_df[DATETIME_COL].dt.month

temp_df["month_num"] = temp_df[MONTH_COL].apply(lambda m: MONTH_ORDER.index(m) + 1)

clean_df = pd.merge(
    load_df,
    temp_df[[YEAR_COL, "month_num", MONTHLY_LOAD_COL, MAX_TEMP_COL]],
    left_on=["year", "month_num"],
    right_on=[YEAR_COL, "month_num"],
    how="left",
)

n_unmatched = clean_df[MAX_TEMP_COL].isna().sum()
if n_unmatched > 0:
    print(f"\nWarning: {n_unmatched} hourly rows had no matching monthly temperature "
          f"(likely months outside temp data's 2019-2021 range). "
          f"Forward/back-filling temperature for those rows.")
    clean_df[MAX_TEMP_COL] = clean_df[MAX_TEMP_COL].ffill().bfill()
    clean_df[MONTHLY_LOAD_COL] = clean_df[MONTHLY_LOAD_COL].ffill().bfill()

clean_df = clean_df.drop(columns=[YEAR_COL, "month_num", "year"])

print(f"\nMerged data shape: {clean_df.shape}")

# ---------------------------------------------------------------------------
# Normalize load values (MinMaxScaler) — fit on National Hourly Demand,
# since that's the primary prediction target used for inverse-transform
# in the LSTM/GRU phases later
# ---------------------------------------------------------------------------
scaler = MinMaxScaler()
clean_df[f"{NATIONAL_COL} (scaled)"] = scaler.fit_transform(clean_df[[NATIONAL_COL]])

scaler_path = SCALER_DIR / "minmax_scaler.pkl"
joblib.dump(scaler, scaler_path)
print(f"Saved MinMaxScaler to: {scaler_path}")

# ---------------------------------------------------------------------------
# Save clean data
# ---------------------------------------------------------------------------
clean_data_path = PROCESSED_DIR / "clean_data.csv"
clean_df.to_csv(clean_data_path, index=False)
print(f"Saved clean data to: {clean_data_path}")
print(f"Final clean data shape: {clean_df.shape}")
print(f"Final columns: {list(clean_df.columns)}")