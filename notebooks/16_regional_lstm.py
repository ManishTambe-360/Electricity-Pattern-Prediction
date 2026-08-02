"""
notebooks/16_regional_lstm.py

Trains one LSTM model per REGIONAL column (skips National — already
trained in Phase 8). Same architecture and windowing approach as
National's LSTM: Input(24hr) -> LSTM(64) -> Dropout(0.2) -> LSTM(32) -> Dense(1).

Note: each region needs its OWN MinMaxScaler, since regions have very
different demand scales (e.g. North-Eastern's values are far smaller
than Northen's) — National's scaler can't be reused here.

Output:
  models/regional/lstm_<safe_region_name>.h5
  data/scalers/regional/minmax_scaler_<safe_region_name>.pkl
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import load_data

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dropout, Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

PROJECT_ROOT = Path(load_data.PROJECT_ROOT)
REGIONAL_MODEL_DIR = PROJECT_ROOT / "models" / "regional"
REGIONAL_SCALER_DIR = PROJECT_ROOT / "data" / "scalers" / "regional"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
for d in [REGIONAL_MODEL_DIR, REGIONAL_SCALER_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FORCE_RETRAIN = False
WINDOW_SIZE = 24
BATCH_SIZE = 128
MAX_EPOCHS = 30
EARLY_STOP_PATIENCE = 4


def safe_name(region_col: str) -> str:
    return region_col.split(" Region")[0].replace(" ", "_")


def compute_metrics(actual, predicted) -> dict:
    actual, predicted = np.asarray(actual, dtype="float64"), np.asarray(predicted, dtype="float64")
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}


def make_dataset(series: np.ndarray, window_size: int, batch_size: int, shuffle: bool):
    series = series.reshape(-1, 1)
    inputs = series[:-1]
    targets = series[window_size:]
    ds = tf.keras.utils.timeseries_dataset_from_array(
        data=inputs, targets=targets, sequence_length=window_size,
        batch_size=batch_size, shuffle=shuffle, seed=42 if shuffle else None,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


print("Loading clean data...")
clean_df = load_data.load_clean_data()
print(f"Loaded {len(clean_df)} rows")

targets = [c for c in load_data.REGION_COLUMNS if c != load_data.TARGET_COL]
all_metrics = []
metrics_path = METRICS_DIR / "lstm_regional_metrics.csv"

for target_col in targets:
    region_short = safe_name(target_col)
    model_path = REGIONAL_MODEL_DIR / f"lstm_{region_short}.h5"
    scaler_path = REGIONAL_SCALER_DIR / f"minmax_scaler_{region_short}.pkl"

    print(f"\n{'='*60}\nRegion: {region_short}  ({target_col})\n{'='*60}")

    raw_series = clean_df[target_col].values.astype("float32")

    # Fit (or load) a region-specific scaler — regions have very different scales
    if scaler_path.exists() and not FORCE_RETRAIN:
        scaler = joblib.load(scaler_path)
    else:
        scaler = MinMaxScaler()
        scaler.fit(raw_series.reshape(-1, 1))
        joblib.dump(scaler, scaler_path)
        print(f"Saved scaler to: {scaler_path}")

    scaled_series = scaler.transform(raw_series.reshape(-1, 1)).flatten().astype("float32")

    split_idx = int(len(scaled_series) * 0.8)
    train_series = scaled_series[:split_idx]
    test_series = scaled_series[split_idx:]
    context = scaled_series[split_idx - WINDOW_SIZE: split_idx]
    test_series_with_context = np.concatenate([context, test_series])

    val_split_idx = int(len(train_series) * 0.9)
    val_context = train_series[val_split_idx - WINDOW_SIZE: val_split_idx]
    val_series_with_context = np.concatenate([val_context, train_series[val_split_idx:]])
    train_only_series = train_series[:val_split_idx]

    train_ds = make_dataset(train_only_series, WINDOW_SIZE, BATCH_SIZE, shuffle=True)
    val_ds = make_dataset(val_series_with_context, WINDOW_SIZE, BATCH_SIZE, shuffle=False)
    test_ds = make_dataset(test_series_with_context, WINDOW_SIZE, BATCH_SIZE, shuffle=False)

    if model_path.exists() and not FORCE_RETRAIN:
        print("Found existing model, loading instead of retraining.")
        model = tf.keras.models.load_model(model_path, compile=False)
    else:
        model = Sequential([
            Input(shape=(WINDOW_SIZE, 1)),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dense(1),
        ])
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])

        early_stop = EarlyStopping(monitor="val_loss", patience=EARLY_STOP_PATIENCE,
                                    restore_best_weights=True)

        t0 = time.time()
        history = model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS,
                             callbacks=[early_stop], verbose=1)
        print(f"Trained in {time.time()-t0:.1f}s ({len(history.history['loss'])} epochs)")

        model.save(model_path)
        print(f"Saved to: {model_path}")

    scaled_predictions = model.predict(test_ds, verbose=0).flatten()
    scaled_predictions = scaled_predictions[:len(test_series)]
    actual_scaled = test_series[:len(scaled_predictions)]

    predictions = scaler.inverse_transform(scaled_predictions.reshape(-1, 1)).flatten()
    actual = scaler.inverse_transform(actual_scaled.reshape(-1, 1)).flatten()

    metrics = compute_metrics(actual, predictions)
    metrics["region"] = region_short
    all_metrics.append(metrics)
    print(f"{region_short} — RMSE: {metrics['RMSE']:.2f} | MAE: {metrics['MAE']:.2f} | MAPE: {metrics['MAPE']:.2f}%")

    pd.DataFrame(all_metrics).to_csv(metrics_path, index=False)
    del model
    tf.keras.backend.clear_session()

print(f"\nAll done. Metrics saved to: {metrics_path}")
print(pd.DataFrame(all_metrics)[["region", "RMSE", "MAE", "MAPE"]].to_string(index=False))