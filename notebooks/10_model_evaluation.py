import gc
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

import tensorflow as tf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet.serialize import model_from_json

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
SPLIT_DIR = PROCESSED_DIR / "train_test_split"
SCALER_DIR = BASE_DIR / "data" / "scalers"
FIG_DIR = BASE_DIR / "results" / "figures"
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"

CLEAN_DATA_FILE = PROCESSED_DIR / "clean_data.csv"
FEATURED_DATA_FILE = PROCESSED_DIR / "featured_data.csv"
SCALER_FILE = SCALER_DIR / "minmax_scaler.pkl"

DATETIME_COL = "datetime"
TARGET_COL = "National Hourly Demand"
SCALED_TARGET_COL = "National Hourly Demand (scaled)"
TEMP_COL = "max_temp"
WINDOW_SIZE = 24


def compute_metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    actual, predicted = actual[mask], predicted[mask]
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


# ---------------------------------------------------------------------------
# STEP 1: Load metrics already saved by each phase's script
# ---------------------------------------------------------------------------
print("=" * 70)
print("Loading saved metrics from all models")
print("=" * 70)

rows = []

# --- ARIMA: yearly metrics -> recent-year + average summary rows ---
arima_yearly_path = METRICS_DIR / "arima_yearly_metrics.csv"
if arima_yearly_path.exists():
    arima_yearly = pd.read_csv(arima_yearly_path)
    recent = arima_yearly.sort_values("year").iloc[-1]
    avg = arima_yearly[["RMSE", "MAE", "MAPE"]].mean()
    rows.append({"model": f"ARIMA (most recent year: {int(recent['year'])})",
                  "RMSE": recent["RMSE"], "MAE": recent["MAE"], "MAPE": recent["MAPE"],
                  "best_use": "Cycle detection (recent period)"})
    rows.append({"model": "ARIMA (6-year average)",
                  "RMSE": avg["RMSE"], "MAE": avg["MAE"], "MAPE": avg["MAPE"],
                  "best_use": "Cycle detection (long-run average)"})
    print(f"ARIMA — loaded {len(arima_yearly)} yearly rows")
else:
    print("WARNING: arima_yearly_metrics.csv not found — skipping ARIMA")

# --- SARIMA: tuned metrics ---
sarima_path = METRICS_DIR / "arima_sarima_metrics.csv"
if sarima_path.exists():
    sarima_df = pd.read_csv(sarima_path)
    sarima_row = sarima_df[sarima_df["model"] == "SARIMA"]
    if not sarima_row.empty:
        r = sarima_row.iloc[0]
        rows.append({"model": "SARIMA", "RMSE": r["RMSE"], "MAE": r["MAE"], "MAPE": r["MAPE"],
                      "best_use": "Weekly seasonal cycles"})
        print("SARIMA — loaded")
else:
    print("WARNING: arima_sarima_metrics.csv not found — skipping SARIMA")

# --- Prophet: tuned metrics ---
prophet_path = METRICS_DIR / "prophet_metrics.csv"
if prophet_path.exists():
    prophet_df = pd.read_csv(prophet_path)
    r = prophet_df.iloc[0]
    rows.append({"model": "Prophet", "RMSE": r["RMSE"], "MAE": r["MAE"], "MAPE": r["MAPE"],
                  "best_use": "Holiday & seasonal forecasting"})
    print("Prophet — loaded")
else:
    print("WARNING: prophet_metrics.csv not found — skipping Prophet")

# --- XGBoost: tuned row only ---
xgb_path = METRICS_DIR / "xgboost_metrics.csv"
if xgb_path.exists():
    xgb_df = pd.read_csv(xgb_path)
    tuned_row = xgb_df[xgb_df["model"] == "XGBoost_tuned"]
    if not tuned_row.empty:
        r = tuned_row.iloc[0]
        rows.append({"model": "XGBoost", "RMSE": r["RMSE"], "MAE": r["MAE"], "MAPE": r["MAPE"],
                      "best_use": "Feature-based short-horizon prediction"})
        print("XGBoost — loaded")
else:
    print("WARNING: xgboost_metrics.csv not found — skipping XGBoost")

# --- LSTM ---
lstm_path = METRICS_DIR / "lstm_metrics.csv"
if lstm_path.exists():
    r = pd.read_csv(lstm_path).iloc[0]
    rows.append({"model": "LSTM", "RMSE": r["RMSE"], "MAE": r["MAE"], "MAPE": r["MAPE"],
                  "best_use": "Long sequence dependencies"})
    print("LSTM — loaded")
else:
    print("WARNING: lstm_metrics.csv not found — skipping LSTM")

# --- GRU ---
gru_path = METRICS_DIR / "gru_metrics.csv"
if gru_path.exists():
    r = pd.read_csv(gru_path).iloc[0]
    rows.append({"model": "GRU", "RMSE": r["RMSE"], "MAE": r["MAE"], "MAPE": r["MAPE"],
                  "best_use": "Fast sequence modeling"})
    print("GRU — loaded")
else:
    print("WARNING: gru_metrics.csv not found — skipping GRU")

comparison_df = pd.DataFrame(rows)
comparison_df = comparison_df[["model", "RMSE", "MAE", "MAPE", "best_use"]]
comparison_df = comparison_df.sort_values("MAPE").reset_index(drop=True)

print("\n" + "=" * 70)
print("MODEL COMPARISON TABLE (sorted by MAPE, best first)")
print("=" * 70)
print(comparison_df.to_string(index=False))

# ---------------------------------------------------------------------------
# STEP 2: Save comparison table
# ---------------------------------------------------------------------------
results_metrics_path = METRICS_DIR / "all_models_results.csv"
comparison_df.to_csv(results_metrics_path, index=False)
print(f"\nSaved comparison table to: {results_metrics_path}")

# ---------------------------------------------------------------------------
# STEP 3: Regenerate predictions from saved models on a SHARED test window,
# so we can plot every model's actual forecast on one chart (not just metrics)
# Shared window = the standard last-20% hourly test period used by
# SARIMA/Prophet/XGBoost/LSTM/GRU. ARIMA is excluded from this specific
# overlay since its yearly models use a different, shorter test period.
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("Regenerating predictions for the combined forecast chart")
print("(this reloads each saved model — may take a couple of minutes)")
print("=" * 70)

clean_df = pd.read_csv(CLEAN_DATA_FILE, usecols=[DATETIME_COL, TARGET_COL, TEMP_COL],
                        parse_dates=[DATETIME_COL])
clean_df = clean_df.sort_values(DATETIME_COL).reset_index(drop=True)

split_idx = int(len(clean_df) * 0.8)
test_hourly = clean_df.iloc[split_idx:].reset_index(drop=True)
print(f"Shared hourly test window: {len(test_hourly)} points, "
      f"{test_hourly[DATETIME_COL].min()} to {test_hourly[DATETIME_COL].max()}")

overlay_predictions = {"datetime": test_hourly[DATETIME_COL], "Actual": test_hourly[TARGET_COL]}

# --- SARIMA (daily) ---
try:
    sarima_fit = joblib.load(MODEL_DIR / "sarima_model.pkl")
    daily_series = clean_df.set_index(DATETIME_COL)[TARGET_COL].resample("D").mean()
    daily_split_idx = int(len(daily_series) * 0.8)
    test_daily_index = daily_series.iloc[daily_split_idx:].index
    sarima_forecast = sarima_fit.forecast(steps=len(test_daily_index))
    sarima_forecast.index = test_daily_index
    overlay_predictions["SARIMA"] = pd.Series(sarima_forecast.values, index=test_daily_index)
    print("SARIMA predictions regenerated (daily)")
except Exception as e:
    print(f"Could not regenerate SARIMA predictions: {e}")

# --- Prophet (hourly) ---
try:
    with open(MODEL_DIR / "prophet_model.json", "r") as f:
        prophet_model = model_from_json(f.read())
    prophet_future = test_hourly.rename(columns={DATETIME_COL: "ds"})[["ds", TEMP_COL]]
    prophet_forecast = prophet_model.predict(prophet_future)
    overlay_predictions["Prophet"] = pd.Series(
        prophet_forecast["yhat"].values, index=test_hourly[DATETIME_COL]
    )
    print("Prophet predictions regenerated (hourly)")
    del prophet_model
    gc.collect()
except Exception as e:
    print(f"Could not regenerate Prophet predictions: {e}")

# --- XGBoost (hourly, using saved test split) ---
try:
    xgb_model = joblib.load(MODEL_DIR / "xgboost_model.pkl")
    X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")
    featured_dt = pd.read_csv(FEATURED_DATA_FILE, usecols=[DATETIME_COL], parse_dates=[DATETIME_COL])
    xgb_test_dt = featured_dt[DATETIME_COL].iloc[-len(X_test):].reset_index(drop=True)
    xgb_pred = xgb_model.predict(X_test)
    overlay_predictions["XGBoost"] = pd.Series(xgb_pred, index=xgb_test_dt)
    print("XGBoost predictions regenerated (hourly)")
    del xgb_model
    gc.collect()
except Exception as e:
    print(f"Could not regenerate XGBoost predictions: {e}")


# --- LSTM / GRU (hourly, rebuild windowed dataset) ---
def predict_sequence_model(model_path: Path, label: str):
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        scaler = joblib.load(SCALER_FILE)
        featured_df = pd.read_csv(
            FEATURED_DATA_FILE,
            usecols=[DATETIME_COL, SCALED_TARGET_COL],
            parse_dates=[DATETIME_COL],
        )
        featured_df = featured_df.sort_values(DATETIME_COL).reset_index(drop=True)
        scaled_series = featured_df[SCALED_TARGET_COL].values.astype("float32")

        split = int(len(scaled_series) * 0.8)
        test_series = scaled_series[split:]
        context = scaled_series[split - WINDOW_SIZE: split]
        test_with_context = np.concatenate([context, test_series]).reshape(-1, 1)

        inputs = test_with_context[:-1]
        targets = test_with_context[WINDOW_SIZE:]
        ds = tf.keras.utils.timeseries_dataset_from_array(
            data=inputs, targets=targets, sequence_length=WINDOW_SIZE,
            batch_size=128, shuffle=False,
        )
        scaled_pred = model.predict(ds, verbose=0).flatten()
        scaled_pred = scaled_pred[:len(test_series)]
        pred_mw = scaler.inverse_transform(scaled_pred.reshape(-1, 1)).flatten()

        test_dt = featured_df[DATETIME_COL].iloc[split:split + len(pred_mw)].reset_index(drop=True)
        print(f"{label} predictions regenerated (hourly)")
        del model
        gc.collect()
        return pd.Series(pred_mw, index=test_dt)
    except Exception as e:
        print(f"Could not regenerate {label} predictions: {e}")
        return None


lstm_series = predict_sequence_model(MODEL_DIR / "lstm_model.h5", "LSTM")
if lstm_series is not None:
    overlay_predictions["LSTM"] = lstm_series

gru_series = predict_sequence_model(MODEL_DIR / "gru_model.h5", "GRU")
if gru_series is not None:
    overlay_predictions["GRU"] = gru_series

# ---------------------------------------------------------------------------
# STEP 4: Plot all model predictions on the same chart vs actual
# Resampled to DAILY for readability (hourly overlay of 6 series is unreadable)
# ---------------------------------------------------------------------------
actual_daily = test_hourly.set_index(DATETIME_COL)[TARGET_COL].resample("D").mean()

fig, ax = plt.subplots(figsize=(16, 7))
ax.plot(actual_daily.index, actual_daily.values, label="Actual", color="black", linewidth=1.8)

colors = {"SARIMA": "#d62728", "Prophet": "#2ca02c", "XGBoost": "#9467bd",
          "LSTM": "#1f77b4", "GRU": "#ff7f0e"}

for name, color in colors.items():
    if name in overlay_predictions:
        series = overlay_predictions[name]
        if not isinstance(series, pd.Series):
            continue
        if name == "SARIMA":
            daily = series  # already daily
        else:
            daily = pd.Series(series.values, index=pd.to_datetime(series.index)).resample("D").mean()
        ax.plot(daily.index, daily.values, label=name, color=color, linewidth=1.1, alpha=0.85)

ax.set_title("All Models — Forecast vs Actual (Daily-Averaged, Shared Test Period)")
ax.set_xlabel("Date")
ax.set_ylabel("National Demand")
ax.legend(loc="upper left", ncol=3)
fig.tight_layout()
fig.savefig(FIG_DIR / "model_comparison.png", dpi=150)
plt.close(fig)
print(f"\nSaved combined comparison chart to: {FIG_DIR / 'model_comparison.png'}")

# ---------------------------------------------------------------------------
# STEP 5: Metrics bar chart (RMSE/MAE/MAPE side by side per model)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, metric in zip(axes, ["RMSE", "MAE", "MAPE"]):
    ax.bar(comparison_df["model"], comparison_df[metric], color="#1f77b4")
    ax.set_title(metric)
    ax.tick_params(axis="x", rotation=75)
fig.tight_layout()
fig.savefig(FIG_DIR / "model_metrics_bar_comparison.png", dpi=150)
plt.close(fig)
print(f"Saved metrics bar comparison chart to: "
      f"{FIG_DIR / 'model_metrics_bar_comparison.png'}")

# ---------------------------------------------------------------------------
# STEP 6: Write final conclusion
# ---------------------------------------------------------------------------
best_overall = comparison_df.iloc[0]
best_interpretable = comparison_df[comparison_df["model"].isin(["SARIMA", "Prophet"])].sort_values("MAPE").iloc[0] \
    if comparison_df["model"].isin(["SARIMA", "Prophet"]).any() else None

conclusion_lines = [
    "Phase 10 - Final Model Comparison Conclusion",
    "=" * 50,
    "",
    "Full comparison table (sorted by MAPE, lower is better):",
    comparison_df.to_string(index=False),
    "",
    f"Best overall (lowest MAPE): {best_overall['model']} "
    f"({best_overall['MAPE']:.2f}% MAPE)",
    "",
    "Important context:",
    "- XGBoost, LSTM, and GRU rely heavily on the previous hour's actual demand",
    "  (lag_1hr / recent windowed values). This makes them very strong for",
    "  short-horizon (1-hour-ahead) forecasting where recent actuals are known,",
    "  but their advantage shrinks for longer-horizon forecasts (e.g. 'next 2 days'),",
    "  since future actuals to feed the lag features won't be available.",
    "- SARIMA and Prophet don't depend on the immediately preceding actual value,",
    "  making them more appropriate for genuine multi-step-ahead forecasting,",
    "  even though their MAPE looks higher on this 1-step-style evaluation.",
    "- ARIMA is intentionally the simplest baseline; its yearly models show it",
    "  performs noticeably worse during anomalous periods (e.g. 2020/COVID),",
    "  consistent with its limited ability to adapt to regime changes.",
    "",
    "Recommendation for the dashboard (Phase 12):",
    "- Use XGBoost or LSTM/GRU for short-horizon (next few hours) predictions.",
    "- Use SARIMA or Prophet for longer-horizon (multi-day) predictions, since",
    "  they don't require unavailable future lag values.",
]

conclusion_text = "\n".join(conclusion_lines)
conclusion_path = METRICS_DIR / "phase10_conclusion.txt"
conclusion_path.write_text(conclusion_text)
print(f"\n{conclusion_text}")
print(f"\nSaved conclusion to: {conclusion_path}")

if MLFLOW_AVAILABLE:
    with mlflow.start_run(run_name="Phase10_Comparison_Summary"):
        for _, row in comparison_df.iterrows():
            mlflow.log_metric(f"{row['model']}_MAPE", row["MAPE"])
    print("Logged summary MAPEs to MLflow.")

print("\nDone.")