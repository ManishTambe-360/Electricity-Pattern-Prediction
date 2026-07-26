import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

try:
    import pmdarima as pm
    PMDARIMA_AVAILABLE = True
except ImportError:
    PMDARIMA_AVAILABLE = False
    print("pmdarima not installed — run 'pip install pmdarima' first.")

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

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

if not PMDARIMA_AVAILABLE:
    raise SystemExit("Install pmdarima first: pip install pmdarima")

# ---------------------------------------------------------------------------
# Load data, resample to daily (same approach as before)
# ---------------------------------------------------------------------------
df = pd.read_csv(
    CLEAN_DATA_FILE,
    usecols=[DATETIME_COL, TARGET_COL],
    parse_dates=[DATETIME_COL],
    dtype={TARGET_COL: "float32"},
)
df = df.sort_values(DATETIME_COL).reset_index(drop=True)
df = df.set_index(DATETIME_COL)
df.index.freq = "H"

daily_series = df[TARGET_COL].resample("D").mean()
daily_series.index.freq = "D"
del df
gc.collect()

split_idx = int(len(daily_series) * 0.8)
train_daily = daily_series.iloc[:split_idx]
test_daily = daily_series.iloc[split_idx:]
print(f"Daily train: {len(train_daily)} | Daily test: {len(test_daily)}")

# ---------------------------------------------------------------------------
# Auto-tune SARIMA order using pmdarima
# Searches (p,d,q) and seasonal (P,D,Q,7), picks lowest AIC
# ---------------------------------------------------------------------------
print("\nSearching for best SARIMA order (this takes a couple of minutes on daily data)...")
t0 = time.time()

auto_model = pm.auto_arima(
    train_daily,
    seasonal=True,
    m=7,                     # weekly seasonality on daily data
    start_p=0, start_q=0, max_p=3, max_q=3,
    start_P=0, start_Q=0, max_P=2, max_Q=2,
    d=None, D=None,          # let it determine differencing order via statistical tests
    trace=True,              # prints every combination it tries and its AIC
    stepwise=True,           # smart search instead of brute-force (much faster)
    suppress_warnings=True,
    error_action="ignore",
    information_criterion="aic",
    n_jobs=1,                 # keep single-threaded — safer on limited RAM
)

print(f"\nSearch complete in {time.time()-t0:.1f}s")
print(f"Best order found: {auto_model.order}")
print(f"Best seasonal order found: {auto_model.seasonal_order}")
print(auto_model.summary())

BEST_ORDER = auto_model.order
BEST_SEASONAL_ORDER = auto_model.seasonal_order

del auto_model
gc.collect()

# ---------------------------------------------------------------------------
# Refit final SARIMAX model with the tuned order (statsmodels, for consistency
# with the rest of the project and easier forecasting/saving downstream)
# ---------------------------------------------------------------------------
print(f"\nRefitting SARIMAX{BEST_ORDER}x{BEST_SEASONAL_ORDER} on training data...")
t0 = time.time()
sarima_model = SARIMAX(
    train_daily,
    order=BEST_ORDER,
    seasonal_order=BEST_SEASONAL_ORDER,
    enforce_stationarity=False,
    enforce_invertibility=False,
)
sarima_fit = sarima_model.fit(disp=False, maxiter=100)
print(f"Refit complete in {time.time()-t0:.1f}s")

sarima_forecast = sarima_fit.forecast(steps=len(test_daily))
sarima_forecast.index = test_daily.index

del sarima_model
gc.collect()

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    actual, predicted = actual.align(predicted, join="inner")
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


tuned_metrics = compute_metrics(test_daily, sarima_forecast)
print(f"\nTuned SARIMA{BEST_ORDER}x{BEST_SEASONAL_ORDER} — "
      f"RMSE: {tuned_metrics['RMSE']:.2f} | MAE: {tuned_metrics['MAE']:.2f} | "
      f"MAPE: {tuned_metrics['MAPE']:.2f}%")

# Load previous (untuned) metrics for a direct before/after comparison, if available
old_metrics_path = METRICS_DIR / "arima_sarima_metrics.csv"
if old_metrics_path.exists():
    old_df = pd.read_csv(old_metrics_path)
    old_sarima_row = old_df[old_df["model"] == "SARIMA"]
    if not old_sarima_row.empty:
        print(f"\nPrevious untuned SARIMA — RMSE: {old_sarima_row['RMSE'].values[0]:.2f} | "
              f"MAE: {old_sarima_row['MAE'].values[0]:.2f} | "
              f"MAPE: {old_sarima_row['MAPE'].values[0]:.2f}%")
        improvement = old_sarima_row['MAPE'].values[0] - tuned_metrics['MAPE']
        print(f"MAPE improvement: {improvement:+.2f} percentage points")

# ---------------------------------------------------------------------------
# Plot forecast vs actual
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_daily.index, test_daily.values, label="Actual", color="#1f77b4", marker="o", markersize=3)
ax.plot(sarima_forecast.index, sarima_forecast.values, label="Tuned SARIMA Forecast", color="#2ca02c", marker="o", markersize=3)
ax.set_title(f"Tuned SARIMA{BEST_ORDER}x{BEST_SEASONAL_ORDER} Forecast vs Actual (Daily)")
ax.set_xlabel("Date")
ax.set_ylabel("Average Daily Demand")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "sarima_forecast_tuned.png", dpi=150)
plt.close(fig)
print(f"\nSaved tuned forecast plot to: {FIG_DIR / 'sarima_forecast_tuned.png'}")

# ---------------------------------------------------------------------------
# Save tuned model (overwrites the untuned one as the primary SARIMA model)
# ---------------------------------------------------------------------------
joblib.dump(sarima_fit, MODEL_DIR / "sarima_model.pkl")
print(f"Saved tuned model to: {MODEL_DIR / 'sarima_model.pkl'}")

# ---------------------------------------------------------------------------
# Update metrics file — replace SARIMA row with tuned results
# ---------------------------------------------------------------------------
if old_metrics_path.exists():
    old_df = pd.read_csv(old_metrics_path)
    old_df = old_df[old_df["model"] != "SARIMA"]
    new_row = pd.DataFrame([{
        "model": "SARIMA", "year": "all (daily, tuned)",
        "order": str(BEST_ORDER), "seasonal_order": str(BEST_SEASONAL_ORDER),
        **tuned_metrics
    }])
    updated_df = pd.concat([old_df, new_row], ignore_index=True)
else:
    updated_df = pd.DataFrame([{
        "model": "SARIMA", "year": "all (daily, tuned)",
        "order": str(BEST_ORDER), "seasonal_order": str(BEST_SEASONAL_ORDER),
        **tuned_metrics
    }])

updated_df.to_csv(old_metrics_path, index=False)
print(f"Updated metrics file: {old_metrics_path}")

if MLFLOW_AVAILABLE:
    with mlflow.start_run(run_name="SARIMA_tuned"):
        mlflow.log_params({"order": BEST_ORDER, "seasonal_order": BEST_SEASONAL_ORDER})
        mlflow.log_metrics(tuned_metrics)
    print("Logged tuned SARIMA metrics to MLflow.")

print("\nDone.")