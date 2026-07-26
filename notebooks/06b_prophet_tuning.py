import gc
import time
import warnings
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

try:
    from prophet import Prophet
    from prophet.serialize import model_to_json
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False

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
TEMP_COL = "max_temp"

# ---------------------------------------------------------------------------
# Load data — include temperature this time, as a regressor
# ---------------------------------------------------------------------------
t0 = time.time()
df = pd.read_csv(
    CLEAN_DATA_FILE,
    usecols=[DATETIME_COL, TARGET_COL, TEMP_COL],
    parse_dates=[DATETIME_COL],
    dtype={TARGET_COL: "float32", TEMP_COL: "float32"},
)
df = df.sort_values(DATETIME_COL).reset_index(drop=True)
df = df.rename(columns={DATETIME_COL: "ds", TARGET_COL: "y"})
print(f"Loaded data: {len(df)} hourly points  ({time.time()-t0:.1f}s)")

split_idx = int(len(df) * 0.8)
train_full = df.iloc[:split_idx].reset_index(drop=True)
test_full = df.iloc[split_idx:].reset_index(drop=True)
print(f"Full train: {len(train_full)} | Full test: {len(test_full)}")

# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------
def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    actual, predicted = actual.align(predicted, join="inner")
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


def fit_and_score(train_data, val_data, seasonality_mode, changepoint_prior_scale,
                   use_regressor=True, daily_seasonality=True):
    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=daily_seasonality,
        seasonality_mode=seasonality_mode,
        changepoint_prior_scale=changepoint_prior_scale,
        interval_width=0.95,
    )
    m.add_country_holidays(country_name="IN")
    if use_regressor:
        m.add_regressor(TEMP_COL)
        m.fit(train_data[["ds", "y", TEMP_COL]])
        future = val_data[["ds", TEMP_COL]].copy()
    else:
        m.fit(train_data[["ds", "y"]])
        future = val_data[["ds"]].copy()

    forecast = m.predict(future)
    merged = val_data[["ds", "y"]].merge(forecast[["ds", "yhat"]], on="ds", how="left")
    metrics = compute_metrics(merged["y"], merged["yhat"])
    return m, metrics

# ---------------------------------------------------------------------------
# STAGE 1: Small grid search on a recent, smaller subset (fast)
# Use last ~9 months as search-train, next ~2 months as search-validation,
# entirely within the training window (never touches the real test set)
# ---------------------------------------------------------------------------
search_val_days = 60
search_train_days = 270

search_val_end = train_full["ds"].max()
search_val_start = search_val_end - pd.Timedelta(days=search_val_days)
search_train_start = search_val_start - pd.Timedelta(days=search_train_days)

search_train = train_full[(train_full["ds"] >= search_train_start) & (train_full["ds"] < search_val_start)].reset_index(drop=True)
search_val = train_full[(train_full["ds"] >= search_val_start) & (train_full["ds"] <= search_val_end)].reset_index(drop=True)

print(f"\nGrid search subset — train: {len(search_train)} pts "
      f"({search_train['ds'].min()} to {search_train['ds'].max()})")
print(f"Grid search subset — val:   {len(search_val)} pts "
      f"({search_val['ds'].min()} to {search_val['ds'].max()})")

SEASONALITY_MODES = ["additive", "multiplicative"]
CHANGEPOINT_SCALES = [0.01, 0.1, 0.5]

grid_results = []
print(f"\nSearching {len(SEASONALITY_MODES) * len(CHANGEPOINT_SCALES)} combinations "
      f"on the smaller subset...")

for mode, cps in product(SEASONALITY_MODES, CHANGEPOINT_SCALES):
    t0 = time.time()
    _, metrics = fit_and_score(search_train, search_val, mode, cps)
    elapsed = time.time() - t0
    grid_results.append({"seasonality_mode": mode, "changepoint_prior_scale": cps,
                          "elapsed_sec": elapsed, **metrics})
    print(f"  mode={mode:<14} cps={cps:<5} -> "
          f"RMSE={metrics['RMSE']:.1f} MAE={metrics['MAE']:.1f} "
          f"MAPE={metrics['MAPE']:.2f}%  ({elapsed:.1f}s)")
    gc.collect()

grid_df = pd.DataFrame(grid_results).sort_values("MAPE").reset_index(drop=True)
best_config = grid_df.iloc[0]
print(f"\nBest config from search: seasonality_mode={best_config['seasonality_mode']}, "
      f"changepoint_prior_scale={best_config['changepoint_prior_scale']} "
      f"(search MAPE={best_config['MAPE']:.2f}%)")

grid_df.to_csv(METRICS_DIR / "prophet_grid_search_results.csv", index=False)
print(f"Saved full grid search results to: {METRICS_DIR / 'prophet_grid_search_results.csv'}")

# ---------------------------------------------------------------------------
# STAGE 2: Refit the winning configuration on the FULL training data,
# evaluate on the FULL real test set (same test window as SARIMA/ARIMA)
# ---------------------------------------------------------------------------
print(f"\nRefitting best config on full training data "
      f"({len(train_full)} points, this is the slow step)...")
t0 = time.time()
final_model, final_metrics = fit_and_score(
    train_full, test_full,
    seasonality_mode=best_config["seasonality_mode"],
    changepoint_prior_scale=best_config["changepoint_prior_scale"],
)
print(f"Final fit complete in {time.time()-t0:.1f}s")
print(f"\nTuned Prophet — RMSE: {final_metrics['RMSE']:.2f} | "
      f"MAE: {final_metrics['MAE']:.2f} | MAPE: {final_metrics['MAPE']:.2f}%")

# ---------------------------------------------------------------------------
# Before/after comparison against the original untuned run
# ---------------------------------------------------------------------------
old_metrics_path = METRICS_DIR / "prophet_metrics.csv"
if old_metrics_path.exists():
    old_df = pd.read_csv(old_metrics_path)
    old_row = old_df[old_df["model"] == "Prophet"]
    if not old_row.empty:
        print(f"\nPrevious untuned Prophet — RMSE: {old_row['RMSE'].values[0]:.2f} | "
              f"MAE: {old_row['MAE'].values[0]:.2f} | MAPE: {old_row['MAPE'].values[0]:.2f}%")
        improvement = old_row["MAPE"].values[0] - final_metrics["MAPE"]
        print(f"MAPE improvement: {improvement:+.2f} percentage points")

# ---------------------------------------------------------------------------
# Forecast plot on full test set
# ---------------------------------------------------------------------------
future_full = test_full[["ds", TEMP_COL]].copy()
forecast_full = final_model.predict(future_full)
result_df = test_full[["ds", "y"]].merge(
    forecast_full[["ds", "yhat", "yhat_lower", "yhat_upper"]], on="ds", how="left"
)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(result_df["ds"], result_df["y"], label="Actual", color="#1f77b4", linewidth=0.8)
ax.plot(result_df["ds"], result_df["yhat"], label="Tuned Prophet Forecast", color="#2ca02c", linewidth=0.8)
ax.fill_between(result_df["ds"], result_df["yhat_lower"], result_df["yhat_upper"],
                 color="#2ca02c", alpha=0.15, label="95% Confidence Interval")
ax.set_title(f"Tuned Prophet Forecast vs Actual "
             f"(mode={best_config['seasonality_mode']}, cps={best_config['changepoint_prior_scale']})")
ax.set_xlabel("Date")
ax.set_ylabel("National Hourly Demand")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "prophet_forecast_tuned.png", dpi=150)
plt.close(fig)
print(f"\nSaved tuned forecast plot to: {FIG_DIR / 'prophet_forecast_tuned.png'}")

# ---------------------------------------------------------------------------
# Trend decomposition for tuned model
# ---------------------------------------------------------------------------
full_components_input = df[["ds", TEMP_COL]].copy()
full_forecast_for_components = final_model.predict(full_components_input)
fig = final_model.plot_components(full_forecast_for_components)
fig.set_size_inches(14, 12)
fig.tight_layout()
fig.savefig(FIG_DIR / "prophet_components_tuned.png", dpi=150)
plt.close(fig)
print(f"Saved tuned trend decomposition to: {FIG_DIR / 'prophet_components_tuned.png'}")

# ---------------------------------------------------------------------------
# Save tuned model (overwrites original as primary model)
# ---------------------------------------------------------------------------
with open(MODEL_DIR / "prophet_model.json", "w") as f:
    f.write(model_to_json(final_model))
joblib.dump(final_model, MODEL_DIR / "prophet_model.pkl")
print(f"Saved tuned model to: {MODEL_DIR / 'prophet_model.pkl'} "
      f"and {MODEL_DIR / 'prophet_model.json'}")

# ---------------------------------------------------------------------------
# Update metrics file
# ---------------------------------------------------------------------------
new_row = pd.DataFrame([{
    "model": "Prophet", "granularity": "hourly",
    "seasonality_mode": best_config["seasonality_mode"],
    "changepoint_prior_scale": best_config["changepoint_prior_scale"],
    "used_temperature_regressor": True,
    **final_metrics,
}])
new_row.to_csv(old_metrics_path, index=False)
print(f"Updated metrics file: {old_metrics_path}")

if MLFLOW_AVAILABLE:
    with mlflow.start_run(run_name="Prophet_tuned"):
        mlflow.log_params({
            "seasonality_mode": best_config["seasonality_mode"],
            "changepoint_prior_scale": best_config["changepoint_prior_scale"],
            "used_temperature_regressor": True,
        })
        mlflow.log_metrics(final_metrics)
    print("Logged tuned Prophet metrics to MLflow.")

print("\nDone.")