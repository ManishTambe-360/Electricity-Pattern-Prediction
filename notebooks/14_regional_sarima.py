"""
notebooks/14_regional_sarima.py

Trains one SARIMA model per REGIONAL column (skips National — already
trained in Phase 5). Reuses the tuned order found via auto_arima in
Phase 5b (SARIMA(2,1,2)x(2,0,0,7)) rather than re-running the search
per region — there's no strong reason to expect weekly seasonality
structure to differ by region.

Output: models/regional/sarima_<safe_region_name>.pkl
"""
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import load_data

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(load_data.PROJECT_ROOT)
REGIONAL_MODEL_DIR = PROJECT_ROOT / "models" / "regional"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REGIONAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FORCE_RETRAIN = False

# Reused from Phase 5b's auto_arima search — see 05b_sarima_tuning.py
BEST_ORDER = (2, 1, 2)
BEST_SEASONAL_ORDER = (2, 0, 0, 7)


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
clean_df = load_data.load_clean_data()  # datetime-indexed
print(f"Loaded {len(clean_df)} rows")

targets = [c for c in load_data.REGION_COLUMNS if c != load_data.TARGET_COL]
all_metrics = []
metrics_path = METRICS_DIR / "sarima_regional_metrics.csv"

for target_col in targets:
    region_short = safe_name(target_col)
    model_path = REGIONAL_MODEL_DIR / f"sarima_{region_short}.pkl"

    print(f"\n{'='*60}\nRegion: {region_short}  ({target_col})\n{'='*60}")

    daily_series = clean_df[target_col].resample("D").mean()
    split_idx = int(len(daily_series) * 0.8)
    train_daily = daily_series.iloc[:split_idx]
    test_daily = daily_series.iloc[split_idx:]
    print(f"Daily train: {len(train_daily)} | Daily test: {len(test_daily)}")

    if model_path.exists() and not FORCE_RETRAIN:
        print("Found existing model, loading instead of retraining.")
        sarima_fit = joblib.load(model_path)
    else:
        t0 = time.time()
        model = SARIMAX(
            train_daily,
            order=BEST_ORDER,
            seasonal_order=BEST_SEASONAL_ORDER,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        sarima_fit = model.fit(disp=False, maxiter=100)
        print(f"Trained in {time.time()-t0:.1f}s")
        joblib.dump(sarima_fit, model_path)
        print(f"Saved to: {model_path}")

    forecast = sarima_fit.forecast(steps=len(test_daily))
    forecast.index = test_daily.index
    metrics = compute_metrics(test_daily, forecast)
    metrics["region"] = region_short
    all_metrics.append(metrics)
    print(f"{region_short} — RMSE: {metrics['RMSE']:.2f} | MAE: {metrics['MAE']:.2f} | MAPE: {metrics['MAPE']:.2f}%")

    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)

print(f"\nAll done. Metrics saved to: {metrics_path}")
print(pd.DataFrame(all_metrics)[["region", "RMSE", "MAE", "MAPE"]].to_string(index=False))