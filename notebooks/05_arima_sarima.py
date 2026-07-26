import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

warnings.filterwarnings("ignore")

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("mlflow not installed — metrics will print/save to CSV only.")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "results" / "figures"
MODEL_DIR = BASE_DIR / "models"
YEARLY_MODEL_DIR = MODEL_DIR / "arima_yearly"
METRICS_DIR = BASE_DIR / "results" / "metrics"

for d in [FIG_DIR, MODEL_DIR, YEARLY_MODEL_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLEAN_DATA_FILE = PROCESSED_DIR / "clean_data.csv"

DATETIME_COL = "datetime"
TARGET_COL = "National Hourly Demand"

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ARIMA_ORDER = (1, 1, 1)
ARIMA_MAXITER = 50
FORCE_RETRAIN = False   # set True to re-fit years that already have a saved model
TRAIN_TEST_SPLIT_WITHIN_YEAR = 0.8

# ---------------------------------------------------------------------------
# Load clean data — only what's needed, lightweight dtype
# ---------------------------------------------------------------------------
t0 = time.time()
df = pd.read_csv(
    CLEAN_DATA_FILE,
    usecols=[DATETIME_COL, TARGET_COL],
    parse_dates=[DATETIME_COL],
    dtype={TARGET_COL: "float32"},
)
df = df.sort_values(DATETIME_COL).reset_index(drop=True)
df = df.set_index(DATETIME_COL)
df.index.freq = "H"

series = df[TARGET_COL]
del df
gc.collect()

print(f"Loaded series: {len(series)} hourly points, "
      f"{series.index.min()} to {series.index.max()}  ({time.time()-t0:.1f}s)")

years_present = sorted(series.index.year.unique().tolist())
print(f"Years found in data: {years_present}")

# ---------------------------------------------------------------------------
# ACF / PACF plot — run once, on the most recent full year, just for reference
# ---------------------------------------------------------------------------
ref_year = years_present[-1]
ref_series = series[series.index.year == ref_year]
if len(ref_series) > 200:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    plot_acf(ref_series.diff().dropna(), lags=48, ax=axes[0])
    axes[0].set_title(f"ACF (first-differenced, {ref_year})")
    plot_pacf(ref_series.diff().dropna(), lags=48, ax=axes[1])
    axes[1].set_title(f"PACF (first-differenced, {ref_year})")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "arima_acf_pacf.png", dpi=150)
    plt.close(fig)
    print(f"Saved ACF/PACF plot for reference year {ref_year}")

# ---------------------------------------------------------------------------
# Train ARIMA one year at a time (checkpointed)
# ---------------------------------------------------------------------------
def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    actual, predicted = actual.align(predicted, join="inner")
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


all_year_metrics = []
metrics_path = METRICS_DIR / "arima_yearly_metrics.csv"

for year in years_present:
    year_model_path = YEARLY_MODEL_DIR / f"arima_model_{year}.pkl"
    year_forecast_fig = FIG_DIR / f"arima_forecast_{year}.png"

    year_series = series[series.index.year == year]
    if len(year_series) < 100:
        print(f"\nSkipping {year} — only {len(year_series)} hourly points, too few to train on.")
        continue

    split_idx = int(len(year_series) * TRAIN_TEST_SPLIT_WITHIN_YEAR)
    train_year = year_series.iloc[:split_idx]
    test_year = year_series.iloc[split_idx:]

    # Checkpoint: skip re-training if this year is already done
    if year_model_path.exists() and not FORCE_RETRAIN:
        print(f"\n{year}: found existing model at {year_model_path.name}, loading instead of re-fitting.")
        arima_fit = joblib.load(year_model_path)
    else:
        print(f"\n{year}: fitting ARIMA{ARIMA_ORDER} on {len(train_year)} hourly points "
              f"(test: {len(test_year)} points)...")
        t0 = time.time()
        arima_model = ARIMA(train_year, order=ARIMA_ORDER)
        arima_fit = arima_model.fit(method_kwargs={"maxiter": ARIMA_MAXITER})
        print(f"  {year}: fit complete in {time.time()-t0:.1f}s")
        joblib.dump(arima_fit, year_model_path)
        del arima_model
        gc.collect()

    forecast = arima_fit.forecast(steps=len(test_year))
    forecast.index = test_year.index

    metrics = compute_metrics(test_year, forecast)
    metrics["year"] = year
    metrics["train_points"] = len(train_year)
    metrics["test_points"] = len(test_year)
    all_year_metrics.append(metrics)
    print(f"  {year}: RMSE={metrics['RMSE']:.2f} | MAE={metrics['MAE']:.2f} | MAPE={metrics['MAPE']:.2f}%")

    # Plot this year's forecast vs actual
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(test_year.index, test_year.values, label="Actual", color="#1f77b4", linewidth=0.8)
    ax.plot(forecast.index, forecast.values, label="ARIMA Forecast", color="#d62728", linewidth=0.8)
    ax.set_title(f"ARIMA{ARIMA_ORDER} Forecast vs Actual — {year}")
    ax.set_xlabel("Date")
    ax.set_ylabel("National Hourly Demand")
    ax.legend()
    fig.tight_layout()
    fig.savefig(year_forecast_fig, dpi=150)
    plt.close(fig)

    # Save running progress after every year, so partial results survive a crash
    pd.DataFrame(all_year_metrics).to_csv(metrics_path, index=False)

    del arima_fit, forecast
    gc.collect()

print(f"\nAll yearly ARIMA runs complete. Metrics saved to: {metrics_path}")

yearly_metrics_df = pd.DataFrame(all_year_metrics)
print("\nYear-by-year ARIMA performance:")
print(yearly_metrics_df[["year", "RMSE", "MAE", "MAPE"]].to_string(index=False))

# Use the most recent year's model as the "primary" saved model,
# matching the single-file expectation in the folder structure
latest_year = years_present[-1]
latest_model_path = YEARLY_MODEL_DIR / f"arima_model_{latest_year}.pkl"
if latest_model_path.exists():
    joblib.dump(joblib.load(latest_model_path), MODEL_DIR / "arima_model.pkl")
    print(f"\nCopied {latest_year} model to models/arima_model.pkl as the primary ARIMA model.")

# ---------------------------------------------------------------------------
# Combined chart: all years' forecasts vs actual, side by side
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(yearly_metrics_df["year"].astype(str), yearly_metrics_df["RMSE"], color="#1f77b4")
ax.set_title("ARIMA RMSE by Year")
ax.set_xlabel("Year")
ax.set_ylabel("RMSE")
fig.tight_layout()
fig.savefig(FIG_DIR / "arima_rmse_by_year.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# SARIMA — still trained once on full daily history (already fast, no need to chunk)
# ---------------------------------------------------------------------------
daily_series = series.resample("D").mean()
daily_series.index.freq = "D"

split_idx_daily = int(len(daily_series) * 0.8)
train_daily = daily_series.iloc[:split_idx_daily]
test_daily = daily_series.iloc[split_idx_daily:]
print(f"\nDaily train: {len(train_daily)} | Daily test: {len(test_daily)}")

SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL_ORDER = (1, 1, 1, 7)

sarima_model_path = MODEL_DIR / "sarima_model.pkl"
if sarima_model_path.exists() and not FORCE_RETRAIN:
    print("Found existing SARIMA model, loading instead of re-fitting.")
    sarima_fit = joblib.load(sarima_model_path)
else:
    print(f"Fitting SARIMA{SARIMA_ORDER}x{SARIMA_SEASONAL_ORDER} on daily training data...")
    t0 = time.time()
    sarima_model = SARIMAX(
        train_daily,
        order=SARIMA_ORDER,
        seasonal_order=SARIMA_SEASONAL_ORDER,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    sarima_fit = sarima_model.fit(disp=False, maxiter=ARIMA_MAXITER)
    print(f"SARIMA fit complete in {time.time()-t0:.1f}s")
    joblib.dump(sarima_fit, sarima_model_path)
    del sarima_model
    gc.collect()

sarima_forecast = sarima_fit.forecast(steps=len(test_daily))
sarima_forecast.index = test_daily.index
sarima_metrics = compute_metrics(test_daily, sarima_forecast)
print(f"SARIMA (daily) — RMSE: {sarima_metrics['RMSE']:.2f} | "
      f"MAE: {sarima_metrics['MAE']:.2f} | MAPE: {sarima_metrics['MAPE']:.2f}%")

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_daily.index, test_daily.values, label="Actual", color="#1f77b4", marker="o", markersize=3)
ax.plot(sarima_forecast.index, sarima_forecast.values, label="SARIMA Forecast", color="#d62728", marker="o", markersize=3)
ax.set_title(f"SARIMA{SARIMA_ORDER}x{SARIMA_SEASONAL_ORDER} Forecast vs Actual (Daily)")
ax.set_xlabel("Date")
ax.set_ylabel("Average Daily Demand")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "sarima_forecast.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Final combined metrics file (yearly ARIMA + SARIMA) and MLflow logging
# ---------------------------------------------------------------------------
final_rows = yearly_metrics_df[["year", "RMSE", "MAE", "MAPE"]].copy()
final_rows.insert(0, "model", "ARIMA")
sarima_row = pd.DataFrame([{"model": "SARIMA", "year": "all (daily)", **sarima_metrics}])
final_metrics = pd.concat([final_rows, sarima_row], ignore_index=True)
final_metrics.to_csv(METRICS_DIR / "arima_sarima_metrics.csv", index=False)
print(f"\nSaved combined metrics to: {METRICS_DIR / 'arima_sarima_metrics.csv'}")

if MLFLOW_AVAILABLE:
    for _, row in yearly_metrics_df.iterrows():
        with mlflow.start_run(run_name=f"ARIMA_{int(row['year'])}"):
            mlflow.log_params({"order": ARIMA_ORDER, "year": int(row["year"])})
            mlflow.log_metrics({"RMSE": row["RMSE"], "MAE": row["MAE"], "MAPE": row["MAPE"]})
    with mlflow.start_run(run_name="SARIMA"):
        mlflow.log_params({"order": SARIMA_ORDER, "seasonal_order": SARIMA_SEASONAL_ORDER})
        mlflow.log_metrics(sarima_metrics)
    print("Logged metrics to MLflow (run 'mlflow ui' to view).")

print("\nDone.")