"""
notebooks/15_regional_prophet.py

Trains one Prophet model per REGIONAL column (skips National — already
trained in Phase 6). Reuses the tuned config from Phase 6b
(seasonality_mode="additive", changepoint_prior_scale=0.01,
temperature as a regressor) rather than re-running the grid search
per region.

Output: models/regional/prophet_<safe_region_name>.json
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import load_data

warnings.filterwarnings("ignore")

from prophet import Prophet
from prophet.serialize import model_to_json

PROJECT_ROOT = Path(load_data.PROJECT_ROOT)
REGIONAL_MODEL_DIR = PROJECT_ROOT / "models" / "regional"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REGIONAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FORCE_RETRAIN = False

# Reused from Phase 6b's grid search — see 06b_prophet_tuning.py
SEASONALITY_MODE = "additive"
CHANGEPOINT_PRIOR_SCALE = 0.01
TEMP_COL = load_data.TEMP_COL


def safe_name(region_col: str) -> str:
    return region_col.split(" Region")[0].replace(" ", "_")


def compute_metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, dtype="float64"), np.asarray(predicted, dtype="float64")
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    actual, predicted = actual[mask], predicted[mask]
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


print("Loading clean data...")
clean_df = load_data.load_clean_data().reset_index()  # Prophet needs 'ds' as a column, not index
print(f"Loaded {len(clean_df)} rows")

targets = [c for c in load_data.REGION_COLUMNS if c != load_data.TARGET_COL]
all_metrics = []
metrics_path = METRICS_DIR / "prophet_regional_metrics.csv"

for target_col in targets:
    region_short = safe_name(target_col)
    model_path = REGIONAL_MODEL_DIR / f"prophet_{region_short}.json"

    print(f"\n{'='*60}\nRegion: {region_short}  ({target_col})\n{'='*60}")

    df = clean_df.rename(columns={load_data.DATETIME_COL: "ds", target_col: "y"})
    df = df[["ds", "y", TEMP_COL]].dropna()

    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    print(f"Train: {len(train_df)} | Test: {len(test_df)}")

    if model_path.exists() and not FORCE_RETRAIN:
        print("Found existing model, loading instead of retraining.")
        from prophet.serialize import model_from_json
        with open(model_path, "r") as f:
            model = model_from_json(f.read())
    else:
        t0 = time.time()
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=True,
            seasonality_mode=SEASONALITY_MODE,
            changepoint_prior_scale=CHANGEPOINT_PRIOR_SCALE,
            interval_width=0.95,
        )
        model.add_country_holidays(country_name="IN")
        model.add_regressor(TEMP_COL)
        model.fit(train_df[["ds", "y", TEMP_COL]])
        print(f"Trained in {time.time()-t0:.1f}s")

        with open(model_path, "w") as f:
            f.write(model_to_json(model))
        print(f"Saved to: {model_path}")

    future = test_df[["ds", TEMP_COL]].copy()
    forecast = model.predict(future)
    metrics = compute_metrics(test_df["y"], forecast["yhat"])
    metrics["region"] = region_short
    all_metrics.append(metrics)
    print(f"{region_short} — RMSE: {metrics['RMSE']:.2f} | MAE: {metrics['MAE']:.2f} | MAPE: {metrics['MAPE']:.2f}%")

    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)

print(f"\nAll done. Metrics saved to: {metrics_path}")
print(pd.DataFrame(all_metrics)[["region", "RMSE", "MAE", "MAPE"]].to_string(index=False))