import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import holidays

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SPLIT_DIR = PROCESSED_DIR / "train_test_split"
SPLIT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_DATA_FILE = PROCESSED_DIR / "clean_data.csv"

DATETIME_COL = "datetime"
NATIONAL_COL = "National Hourly Demand"
REGION_COLS = [
    "Northen Region Hourly Demand",
    "Western Region Hourly Demand",
    "Eastern Region Hourly Demand",
    "Southern Region Hourly Demand",
    "North-Eastern Region Hourly Demand",
]
TARGET_COL = NATIONAL_COL

# ---------------------------------------------------------------------------
# Load clean data
# ---------------------------------------------------------------------------
df = pd.read_csv(CLEAN_DATA_FILE, parse_dates=[DATETIME_COL])
df = df.sort_values(DATETIME_COL).reset_index(drop=True)
print(f"Loaded clean data: {df.shape}")

# ---------------------------------------------------------------------------
# Extract hour, day of week, month, year
# ---------------------------------------------------------------------------
df["hour"] = df[DATETIME_COL].dt.hour
df["day_of_week"] = df[DATETIME_COL].dt.dayofweek  # 0 = Monday
df["day_name"] = df[DATETIME_COL].dt.day_name()
df["month"] = df[DATETIME_COL].dt.month
df["year"] = df[DATETIME_COL].dt.year

print("Extracted hour, day_of_week, day_name, month, year")

# ---------------------------------------------------------------------------
# is_weekend and is_holiday flags (Indian holidays)
# ---------------------------------------------------------------------------
df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

years_present = df["year"].unique().tolist()
india_holidays = holidays.India(years=years_present)
holiday_dates = set(pd.Timestamp(d).normalize() for d in india_holidays.keys())

df["is_holiday"] = df[DATETIME_COL].dt.normalize().isin(holiday_dates).astype(int)

print(f"is_weekend flag created — {df['is_weekend'].sum()} weekend hours")
print(f"is_holiday flag created — {df['is_holiday'].sum()} holiday hours "
      f"({len(holiday_dates)} unique holiday dates across {years_present})")

# ---------------------------------------------------------------------------
# Lag features — 1hr, 24hr, 168hr (1 week)
# ---------------------------------------------------------------------------
df["lag_1hr"] = df[TARGET_COL].shift(1)
df["lag_24hr"] = df[TARGET_COL].shift(24)
df["lag_168hr"] = df[TARGET_COL].shift(168)

print("Created lag features: lag_1hr, lag_24hr, lag_168hr")

# ---------------------------------------------------------------------------
# Rolling averages — 3hr, 6hr, 24hr
# (shifted by 1 so the rolling window only uses past values, not the current
# row's target — avoids leaking the current hour's demand into its own features)
# ---------------------------------------------------------------------------
df["rolling_avg_3hr"] = df[TARGET_COL].shift(1).rolling(window=3).mean()
df["rolling_avg_6hr"] = df[TARGET_COL].shift(1).rolling(window=6).mean()
df["rolling_avg_24hr"] = df[TARGET_COL].shift(1).rolling(window=24).mean()

print("Created rolling averages: rolling_avg_3hr, rolling_avg_6hr, rolling_avg_24hr")

# ---------------------------------------------------------------------------
# Temperature column is already merged from Phase 3 (max_temp, Monthly_load)
# ---------------------------------------------------------------------------
print("Temperature columns already present from Phase 3: 'max_temp', 'Monthly_load'")

# ---------------------------------------------------------------------------
# Drop rows with NaNs introduced by lag/rolling features
# (first 168 rows won't have a full week of history)
# ---------------------------------------------------------------------------
before_drop = len(df)
df = df.dropna().reset_index(drop=True)
after_drop = len(df)
print(f"Dropped {before_drop - after_drop} rows with incomplete lag/rolling history "
      f"(kept {after_drop} rows)")

# ---------------------------------------------------------------------------
# Temporal train/test split — last 20% as test (no shuffling, time order kept)
# ---------------------------------------------------------------------------
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)

feature_cols = [
    "hour", "day_of_week", "month", "year", "is_weekend", "is_holiday",
    "lag_1hr", "lag_24hr", "lag_168hr",
    "rolling_avg_3hr", "rolling_avg_6hr", "rolling_avg_24hr",
    "max_temp", "Monthly_load",
] + REGION_COLS

X_train = train_df[feature_cols]
y_train = train_df[[TARGET_COL]]
X_test = test_df[feature_cols]
y_test = test_df[[TARGET_COL]]

print(f"\nTrain set: {X_train.shape[0]} rows ({train_df[DATETIME_COL].min()} to {train_df[DATETIME_COL].max()})")
print(f"Test set:  {X_test.shape[0]} rows ({test_df[DATETIME_COL].min()} to {test_df[DATETIME_COL].max()})")

# ---------------------------------------------------------------------------
# Save splits
# ---------------------------------------------------------------------------
X_train.to_csv(SPLIT_DIR / "X_train.csv", index=False)
X_test.to_csv(SPLIT_DIR / "X_test.csv", index=False)
y_train.to_csv(SPLIT_DIR / "y_train.csv", index=False)
y_test.to_csv(SPLIT_DIR / "y_test.csv", index=False)

print(f"\nSaved train/test splits to: {SPLIT_DIR}")

# ---------------------------------------------------------------------------
# Save full featured data
# ---------------------------------------------------------------------------
featured_data_path = PROCESSED_DIR / "featured_data.csv"
df.to_csv(featured_data_path, index=False)
print(f"Saved featured data to: {featured_data_path}")
print(f"Final featured data shape: {df.shape}")
print(f"Feature columns: {feature_cols}")