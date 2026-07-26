import os
import time
import warnings
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # force CPU, avoid any GPU driver probing overhead
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # quiet TensorFlow's noisy startup logs

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

# Limit CPU threads — conservative default for an older, likely 2-4 core CPU
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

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
SCALER_DIR = BASE_DIR / "data" / "scalers"
FIG_DIR = BASE_DIR / "results" / "figures"
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"

for d in [FIG_DIR, MODEL_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FEATURED_DATA_FILE = PROCESSED_DIR / "featured_data.csv"
SCALER_FILE = SCALER_DIR / "minmax_scaler.pkl"

DATETIME_COL = "datetime"
TARGET_COL = "National Hourly Demand"
SCALED_TARGET_COL = "National Hourly Demand (scaled)"

WINDOW_SIZE = 24     # 24-hour sliding window, per project spec
BATCH_SIZE = 128
MAX_EPOCHS = 30
EARLY_STOP_PATIENCE = 4

# ---------------------------------------------------------------------------
# Load featured data (already has the scaled target from Phase 3)
# ---------------------------------------------------------------------------
t0 = time.time()
df = pd.read_csv(
    FEATURED_DATA_FILE,
    usecols=[DATETIME_COL, TARGET_COL, SCALED_TARGET_COL],
    parse_dates=[DATETIME_COL],
    dtype={TARGET_COL: "float32", SCALED_TARGET_COL: "float32"},
)
df = df.sort_values(DATETIME_COL).reset_index(drop=True)
print(f"Loaded featured data: {len(df)} points  ({time.time()-t0:.1f}s)")

scaler = joblib.load(SCALER_FILE)
print(f"Loaded scaler from: {SCALER_FILE}")

scaled_series = df[SCALED_TARGET_COL].values.astype("float32")

# ---------------------------------------------------------------------------
# Chronological 80/20 split — same convention as every other model
# ---------------------------------------------------------------------------
split_idx = int(len(scaled_series) * 0.8)
train_series = scaled_series[:split_idx]
test_series = scaled_series[split_idx:]

# Keep a bit of train-tail as context so test windows can start right at the split
context = scaled_series[split_idx - WINDOW_SIZE: split_idx]
test_series_with_context = np.concatenate([context, test_series])

test_datetimes = df[DATETIME_COL].iloc[split_idx:].reset_index(drop=True)

print(f"Train: {len(train_series)} points | Test: {len(test_series)} points")

# ---------------------------------------------------------------------------
# Build memory-efficient windowed datasets using tf.data
# (windows generated lazily — does NOT duplicate the full array 24x in RAM)
# ---------------------------------------------------------------------------
def make_dataset(series: np.ndarray, window_size: int, batch_size: int, shuffle: bool):
    series = series.reshape(-1, 1)
    inputs = series[:-1]     # all but the last point, to align input/target windows
    targets = series[window_size:]  # the value right after each window

    ds = tf.keras.utils.timeseries_dataset_from_array(
        data=inputs,
        targets=targets,
        sequence_length=window_size,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42 if shuffle else None,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(train_series, WINDOW_SIZE, BATCH_SIZE, shuffle=True)
test_ds = make_dataset(test_series_with_context, WINDOW_SIZE, BATCH_SIZE, shuffle=False)

# Small validation split carved from the tail of training data (chronological,
# not random, so it still respects time order)
val_split_idx = int(len(train_series) * 0.9)
val_context = train_series[val_split_idx - WINDOW_SIZE: val_split_idx]
val_series_with_context = np.concatenate([val_context, train_series[val_split_idx:]])
train_only_series = train_series[:val_split_idx]

train_ds = make_dataset(train_only_series, WINDOW_SIZE, BATCH_SIZE, shuffle=True)
val_ds = make_dataset(val_series_with_context, WINDOW_SIZE, BATCH_SIZE, shuffle=False)

print(f"Train (post val-split): {len(train_only_series)} | "
      f"Val: {len(train_series) - val_split_idx} | Test: {len(test_series)}")

# ---------------------------------------------------------------------------
# Build LSTM architecture — exactly per project spec:
# Input(24hrs) -> LSTM(64) -> Dropout(0.2) -> LSTM(32) -> Dense(1)
# ---------------------------------------------------------------------------
model = Sequential([
    Input(shape=(WINDOW_SIZE, 1)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dense(1),
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()

# ---------------------------------------------------------------------------
# Train with early stopping to prevent overfitting and wasted CPU time
# ---------------------------------------------------------------------------
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=EARLY_STOP_PATIENCE,
    restore_best_weights=True,
)

print(f"\nTraining LSTM (max {MAX_EPOCHS} epochs, early stopping patience="
      f"{EARLY_STOP_PATIENCE})...")
t0 = time.time()
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=MAX_EPOCHS,
    callbacks=[early_stop],
    verbose=1,
)
print(f"\nTraining complete in {time.time()-t0:.1f}s "
      f"({len(history.history['loss'])} epochs run)")

# ---------------------------------------------------------------------------
# Predict on test set, inverse-transform back to MW scale
# ---------------------------------------------------------------------------
scaled_predictions = model.predict(test_ds, verbose=0).flatten()

n_preds = len(scaled_predictions)
scaled_predictions = scaled_predictions[:len(test_series)]
actual_scaled = test_series[:len(scaled_predictions)]

predictions_mw = scaler.inverse_transform(scaled_predictions.reshape(-1, 1)).flatten()
actual_mw = scaler.inverse_transform(actual_scaled.reshape(-1, 1)).flatten()

test_datetimes = test_datetimes.iloc[:len(predictions_mw)].reset_index(drop=True)

# ---------------------------------------------------------------------------
# Metrics: RMSE, MAE, MAPE (computed on real MW scale, not scaled 0-1 values)
# ---------------------------------------------------------------------------
def compute_metrics(actual, predicted) -> dict:
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


metrics = compute_metrics(actual_mw, predictions_mw)
print(f"\nLSTM — RMSE: {metrics['RMSE']:.2f} | MAE: {metrics['MAE']:.2f} | "
      f"MAPE: {metrics['MAPE']:.2f}%")

# ---------------------------------------------------------------------------
# Plot training loss vs validation loss
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(history.history["loss"], label="Training Loss", color="#1f77b4")
ax.plot(history.history["val_loss"], label="Validation Loss", color="#d62728")
ax.set_title("LSTM Training vs Validation Loss")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (MSE, scaled)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "lstm_training_loss.png", dpi=150)
plt.close(fig)
print(f"Saved training loss plot to: {FIG_DIR / 'lstm_training_loss.png'}")

# ---------------------------------------------------------------------------
# Plot actual vs predicted (MW scale)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_datetimes, actual_mw, label="Actual", color="#1f77b4", linewidth=0.8)
ax.plot(test_datetimes, predictions_mw, label="LSTM Predicted", color="#d62728", linewidth=0.8)
ax.set_title("LSTM — Actual vs Predicted (MW scale)")
ax.set_xlabel("Date")
ax.set_ylabel("National Hourly Demand")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "lstm_actual_vs_predicted.png", dpi=150)
plt.close(fig)
print(f"Saved actual vs predicted chart to: "
      f"{FIG_DIR / 'lstm_actual_vs_predicted.png'}")

# ---------------------------------------------------------------------------
# Save model
# ---------------------------------------------------------------------------
model_path = MODEL_DIR / "lstm_model.h5"
model.save(model_path)
print(f"\nSaved model to: {model_path}")

# ---------------------------------------------------------------------------
# Save metrics, log to MLflow
# ---------------------------------------------------------------------------
metrics_df = pd.DataFrame([{
    "model": "LSTM", "window_size": WINDOW_SIZE,
    "epochs_run": len(history.history["loss"]), **metrics
}])
metrics_path = METRICS_DIR / "lstm_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)
print(f"Saved metrics to: {metrics_path}")

if MLFLOW_AVAILABLE:
    with mlflow.start_run(run_name="LSTM"):
        mlflow.log_params({
            "window_size": WINDOW_SIZE, "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS, "epochs_run": len(history.history["loss"]),
        })
        mlflow.log_metrics(metrics)
    print("Logged metrics to MLflow.")

print("\nDone.")