"""
notebooks/13_regional_xgboost.py

Trains one XGBoost model per REGIONAL column (skips National — already
trained in Phase 7). Reuses Phase 7's best hyperparameters rather than
re-running RandomizedSearchCV per region.

Output: models/regional/xgboost_<safe_region_name>.pkl
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import load_data, features

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(load_data.PROJECT_ROOT)
REGIONAL_MODEL_DIR = PROJECT_ROOT / "models" / "regional"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REGIONAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FORCE_RETRAIN = False

BEST_XGB_PARAMS = {
    "subsample": 0.9, "n_estimators": 300, "max_depth": 5,
    "learning_rate": 0.1, "colsample_bytree": 1.0,
    "tree_method": "hist", "n_jobs": 2, "random_state": 42,
}


def safe_name(region_col: str) -> str:
    """'Northen Region Hourly Demand' -> 'Northen'"""
    return region_col.split(" Region")[0].replace(" ", "_")


def compute_metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, dtype="float64"), np.asarray(predicted, dtype="float64")
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


def regional_feature_columns(target_col: str) -> list:
    """Same shape as features.feature_columns(), but 'other regions' excludes
    the target column instead of always excluding National."""
    cols = ["hour", "day_of_week", "month", "year", "is_weekend", "is_holiday"]
    cols += [f"lag_{lag}hr" for lag in features.LAG_HOURS]
    cols += [f"rolling_avg_{w}hr" for w in features.ROLLING_WINDOWS]
    cols += ["max_temp", "Monthly_load"]
    other_regions = [c for c in load_data.REGION_COLUMNS if c != target_col]
    cols += other_regions
    return cols


print("Loading clean data...")
clean_df = load_data.load_clean_data()  # datetime-indexed
print(f"Loaded {len(clean_df)} rows")

targets = [c for c in load_data.REGION_COLUMNS if c != load_data.TARGET_COL]
all_metrics = []
metrics_path = METRICS_DIR / "xgboost_regional_metrics.csv"

for target_col in targets:
    region_short = safe_name(target_col)
    model_path = REGIONAL_MODEL_DIR / f"xgboost_{region_short}.pkl"

    print(f"\n{'='*60}\nRegion: {region_short}  ({target_col})\n{'='*60}")

    df = features.build_features(clean_df, target_col=target_col)
    feature_cols = regional_feature_columns(target_col)
    df = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True) \
        if not isinstance(df.index, pd.DatetimeIndex) else df.dropna(subset=feature_cols + [target_col])

    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    if model_path.exists() and not FORCE_RETRAIN:
        print("Found existing model, loading instead of retraining.")
        model = joblib.load(model_path)
    else:
        t0 = time.time()
        model = XGBRegressor(**BEST_XGB_PARAMS)
        model.fit(X_train, y_train)
        print(f"Trained in {time.time()-t0:.1f}s")
        joblib.dump(model, model_path)
        print(f"Saved to: {model_path}")

    preds = model.predict(X_test)
    metrics = compute_metrics(y_test, preds)
    metrics["region"] = region_short
    all_metrics.append(metrics)
    print(f"{region_short} — RMSE: {metrics['RMSE']:.2f} | MAE: {metrics['MAE']:.2f} | MAPE: {metrics['MAPE']:.2f}%")

    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)

print(f"\nAll done. Metrics saved to: {metrics_path}")
print(pd.DataFrame(all_metrics)[["region", "RMSE", "MAE", "MAPE"]].to_string(index=False))