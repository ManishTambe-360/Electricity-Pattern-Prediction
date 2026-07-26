import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("mlflow not installed — metrics will print/save to CSV only.")

if not PROPHET_AVAILABLE:
    raise SystemExit("Install prophet first: pip install prophet")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "results" / "figures"
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"

for d in [FIG_DIR, MODEL_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLEAN_DATA_FILE = PROCESSED_DIR / "clean_data.csv"

DATETIME_COL = "datetime"
TARGET_COL = "National Hourly Demand"

# ---------------------------------------------------------------------------
# Load clean data, rename to ds/y (Prophet's required column names)
# ---------------------------------------------------------------------------
t0 = time.time()
df = pd.read_csv(
    CLEAN_DATA_FILE,
    usecols=[DATETIME_COL, TARGET_COL],
    parse_dates=[DATETIME_COL],
    dtype={TARGET_COL: "float32"},
)
df = df.sort_values(DATETIME_COL).reset_index(drop=True)
df = df.rename(columns={DATETIME_COL: "ds", TARGET_COL: "y"})

print(f"Loaded data: {len(df)} hourly points, "
      f"{df['ds'].min()} to {df['ds'].max()}  ({time.time()-t0:.1f}s)")

# Chronological 80/20 split — same convention as SARIMA/ARIMA, so results
# are directly comparable in Phase 10
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx].reset_index(drop=True)
test_df = df.iloc[split_idx:].reset_index(drop=True)
print(f"Train: {len(train_df)} | Test: {len(test_df)}")
print(f"Train range: {train_df['ds'].min()} to {train_df['ds'].max()}")
print(f"Test range:  {test_df['ds'].min()} to {test_df['ds'].max()}")

# ---------------------------------------------------------------------------
# Fit Prophet model with Indian public holidays
# ---------------------------------------------------------------------------
print("\nFitting Prophet model with Indian holidays "
      "(this can take a few minutes on ~37K hourly points)...")
t0 = time.time()

model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=True,   # meaningful here since data is hourly
    interval_width=0.95,      # 95% confidence intervals
)
model.add_country_holidays(country_name="IN")

model.fit(train_df[["ds", "y"]])
print(f"Prophet fit complete in {time.time()-t0:.1f}s")

# ---------------------------------------------------------------------------
# Forecast over the test period, with confidence intervals
# ---------------------------------------------------------------------------
future = test_df[["ds"]].copy()
forecast = model.predict(future)

# Merge actuals back in for evaluation/plotting
result_df = test_df[["ds", "y"]].merge(
    forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]], on="ds", how="left"
)

# ---------------------------------------------------------------------------
# Metrics: RMSE, MAE, MAPE
# ---------------------------------------------------------------------------
def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    actual, predicted = actual.align(predicted, join="inner")
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


metrics = compute_metrics(result_df["y"], result_df["yhat"])
print(f"\nProphet — RMSE: {metrics['RMSE']:.2f} | MAE: {metrics['MAE']:.2f} | "
      f"MAPE: {metrics['MAPE']:.2f}%")

# ---------------------------------------------------------------------------
# Plot forecast vs actual, with confidence interval band
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(result_df["ds"], result_df["y"], label="Actual", color="#1f77b4", linewidth=0.8)
ax.plot(result_df["ds"], result_df["yhat"], label="Prophet Forecast", color="#d62728", linewidth=0.8)
ax.fill_between(result_df["ds"], result_df["yhat_lower"], result_df["yhat_upper"],
                 color="#d62728", alpha=0.15, label="95% Confidence Interval")
ax.set_title("Prophet Forecast vs Actual (with Confidence Intervals)")
ax.set_xlabel("Date")
ax.set_ylabel("National Hourly Demand")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "prophet_forecast.png", dpi=150)
plt.close(fig)
print(f"Saved forecast plot to: {FIG_DIR / 'prophet_forecast.png'}")

# ---------------------------------------------------------------------------
# Trend decomposition plot — daily, weekly, yearly components separately
# ---------------------------------------------------------------------------
full_forecast_for_components = model.predict(df[["ds"]])
fig = model.plot_components(full_forecast_for_components)
fig.set_size_inches(14, 10)
fig.tight_layout()
fig.savefig(FIG_DIR / "prophet_components.png", dpi=150)
plt.close(fig)
print(f"Saved trend decomposition plot to: {FIG_DIR / 'prophet_components.png'}")

# ---------------------------------------------------------------------------
# Save model
# Prophet's own docs recommend JSON serialization over pickle for
# long-term compatibility, so we save both formats
# ---------------------------------------------------------------------------
from prophet.serialize import model_to_json

model_json_path = MODEL_DIR / "prophet_model.json"
with open(model_json_path, "w") as f:
    f.write(model_to_json(model))
print(f"Saved model (JSON, recommended format) to: {model_json_path}")

model_pkl_path = MODEL_DIR / "prophet_model.pkl"
joblib.dump(model, model_pkl_path)
print(f"Saved model (pickle, for consistency with other models) to: {model_pkl_path}")

# ---------------------------------------------------------------------------
# Save metrics
# ---------------------------------------------------------------------------
metrics_df = pd.DataFrame([{"model": "Prophet", "granularity": "hourly", **metrics}])
metrics_path = METRICS_DIR / "prophet_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)
print(f"Saved metrics to: {metrics_path}")

if MLFLOW_AVAILABLE:
    with mlflow.start_run(run_name="Prophet"):
        mlflow.log_params({
            "yearly_seasonality": True,
            "weekly_seasonality": True,
            "daily_seasonality": True,
            "holidays": "IN",
            "interval_width": 0.95,
        })
        mlflow.log_metrics(metrics)
    print("Logged metrics to MLflow.")

del model, forecast, full_forecast_for_components
gc.collect()

print("\nDone.")