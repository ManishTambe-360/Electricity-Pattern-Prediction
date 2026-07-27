from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from .load_data import load_clean_data, load_featured_data, SCALER_DIR
from .preprocess import build_climatology, estimate_value
from .features import add_time_features, compute_lag_and_rolling, REGION_COLS, FEATURE_COLS, TARGET_COL

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

WINDOW_SIZE = 24
SHORT_HORIZON_HOURS = 48   # <=48h -> ML/DL models; beyond -> SARIMA/Prophet
TEMP_COL = "max_temp"

SHORT_HORIZON_MODELS = ["xgboost", "lstm", "gru"]
LONG_HORIZON_MODELS = ["sarima", "prophet"]


def recommend_model(horizon_hours: int) -> str:
    """Guided recommendation, per the project's Phase 10 conclusion:
    short horizons favor lag-dependent ML/DL models, long horizons favor
    SARIMA/Prophet, which don't rely on knowing recent actuals.
    Callers may override this and request any model directly.
    """
    return "xgboost" if horizon_hours <= SHORT_HORIZON_HOURS else "sarima"


def load_model_by_name(name: str):
    name = name.lower()
    if name == "xgboost":
        return joblib.load(MODEL_DIR / "xgboost_model.pkl")
    if name == "sarima":
        return joblib.load(MODEL_DIR / "sarima_model.pkl")
    if name == "arima":
        return joblib.load(MODEL_DIR / "arima_model.pkl")
    if name == "prophet":
        from prophet.serialize import model_from_json
        with open(MODEL_DIR / "prophet_model.json") as f:
            return model_from_json(f.read())
    if name in ("lstm", "gru"):
        return tf.keras.models.load_model(MODEL_DIR / f"{name}_model.h5", compile=False)
    raise ValueError(f"Unknown model name: {name}")


# ---------------------------------------------------------------------------
# HISTORICAL BACKTEST — predict within a date range the data already covers,
# using real (not estimated) feature values. Good for the dashboard's
# Overview / Model Insights pages, and for honest accuracy demos.
# ---------------------------------------------------------------------------
# --- Add these imports near the top of src/predict.py ---
import tensorflow as tf  # already imported for LSTM/GRU future forecasting


# ---------------------------------------------------------------------------
# HISTORICAL BACKTEST — extended to support Prophet, SARIMA, LSTM, GRU
# in addition to XGBoost. ARIMA is intentionally excluded — see note below.
# ---------------------------------------------------------------------------
def predict_historical(model_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    model_name = model_name.lower()

    if model_name == "xgboost":
        return _predict_historical_xgboost(start_date, end_date)
    if model_name == "prophet":
        return _predict_historical_prophet(start_date, end_date)
    if model_name == "sarima":
        return _predict_historical_sarima(start_date, end_date)
    if model_name in ("lstm", "gru"):
        return _predict_historical_sequence_model(model_name, start_date, end_date)
    if model_name == "arima":
        raise NotImplementedError(
            "Live historical backtesting isn't supported for ARIMA, since it was "
            "trained as 6 separate yearly models rather than one continuous model. "
            "Use the pre-generated charts instead: "
            "results/figures/arima_forecast_<year>.png"
        )
    raise ValueError(f"Unknown model name: {model_name}")


def _predict_historical_xgboost(start_date: str, end_date: str) -> pd.DataFrame:
    featured_df = load_featured_data()
    mask = (featured_df["datetime"] >= start_date) & (featured_df["datetime"] <= end_date)
    subset = featured_df.loc[mask].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No data found between {start_date} and {end_date}")

    model = load_model_by_name("xgboost")
    preds = model.predict(subset[FEATURE_COLS])

    return pd.DataFrame({
        "datetime": subset["datetime"],
        "actual": subset[TARGET_COL],
        "predicted": preds,
    })


def _predict_historical_prophet(start_date: str, end_date: str) -> pd.DataFrame:
    """Prophet can predict on any past 'ds' date directly — no special handling
    needed, unlike SARIMA/LSTM/GRU which are stateful sequence models."""
    model = load_model_by_name("prophet")
    clean_df = load_clean_data()

    mask = (clean_df["datetime"] >= start_date) & (clean_df["datetime"] <= end_date)
    subset = clean_df.loc[mask].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No data found between {start_date} and {end_date}")

    future = subset.rename(columns={"datetime": "ds"})[["ds", TEMP_COL]]
    forecast = model.predict(future)

    return pd.DataFrame({
        "datetime": subset["datetime"],
        "actual": subset[TARGET_COL],
        "predicted": forecast["yhat"].values,
    })


def _predict_historical_sarima(start_date: str, end_date: str) -> pd.DataFrame:
    """SARIMA needs in-sample prediction (get_prediction), not forecast() —
    forecast() only extrapolates forward from the model's internal end point.
    We extend the model with the held-out test data first (same trick used
    in predict_future), so in-sample prediction can reach right up to the
    real dataset end (~2024-04-30), not just the original training cutoff.

    Note: SARIMA operates on DAILY data — start_date/end_date get resampled
    to whole days, so hourly-level actual/predicted comparison isn't possible
    here the way it is for XGBoost/Prophet.
    """
    model = load_model_by_name("sarima")
    clean_df = load_clean_data()
    daily_series = clean_df.set_index("datetime")[TARGET_COL].resample("D").mean()

    daily_split_idx = int(len(daily_series) * 0.8)
    held_out_test = daily_series.iloc[daily_split_idx:]
    extended_model = model.append(held_out_test, refit=False)

    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()

    if start_ts < daily_series.index.min() or end_ts > daily_series.index.max():
        raise ValueError(
            f"Date range must be within the dataset's known range "
            f"({daily_series.index.min().date()} to {daily_series.index.max().date()})"
        )

    pred_result = extended_model.get_prediction(start=start_ts, end=end_ts)
    predicted = pred_result.predicted_mean

    actual = daily_series.loc[start_ts:end_ts]

    return pd.DataFrame({
        "datetime": actual.index,
        "actual": actual.values,
        "predicted": predicted.reindex(actual.index).values,
    })


def _predict_historical_sequence_model(model_name: str, start_date: str, end_date: str) -> pd.DataFrame:
    """LSTM/GRU need a real 24-hour window of ACTUAL prior values ending right
    before each target hour — unlike predict_future, which recursively feeds
    its own predictions forward, this uses genuine historical data throughout,
    since everything in this range is already known.
    """
    model = tf.keras.models.load_model(MODEL_DIR / f"{model_name}_model.h5", compile=False)
    scaler = joblib.load(SCALER_DIR / "minmax_scaler.pkl")
    featured_df = load_featured_data()

    scaled_col = f"{TARGET_COL} (scaled)"
    full_series = featured_df.set_index("datetime")[scaled_col]

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    target_range = full_series.loc[start_ts:end_ts]
    if target_range.empty:
        raise ValueError(f"No data found between {start_date} and {end_date}")

    predictions = []
    for target_dt in target_range.index:
        window_start = target_dt - pd.Timedelta(hours=WINDOW_SIZE)
        window = full_series.loc[window_start: target_dt - pd.Timedelta(hours=1)]
        if len(window) < WINDOW_SIZE:
            continue  # not enough history before this point (e.g. very start of dataset)

        x = window.values[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, 1).astype("float32")
        scaled_pred = float(model.predict(x, verbose=0).flatten()[0])
        pred_mw = float(scaler.inverse_transform([[scaled_pred]])[0][0])
        predictions.append({"datetime": target_dt, "predicted": pred_mw})

    pred_df = pd.DataFrame(predictions)
    actual_df = featured_df[["datetime", TARGET_COL]].rename(columns={TARGET_COL: "actual"})
    result = pred_df.merge(actual_df, on="datetime", how="left")
    return result[["datetime", "actual", "predicted"]]

# ---------------------------------------------------------------------------
# FUTURE FORECAST — genuinely extends beyond the dataset's real coverage.
# Continues from the dataset's last known timestamp, NOT from today's real
# calendar date (the models have no knowledge of anything after ~Apr 2024).
# ---------------------------------------------------------------------------
def predict_future(model_name: str, periods: int) -> pd.DataFrame:
    model_name = model_name.lower()
    if model_name == "xgboost":
        return _predict_future_xgboost(periods)
    if model_name in ("lstm", "gru"):
        return _predict_future_sequence_model(model_name, periods)
    if model_name == "sarima":
        return _predict_future_sarima(periods)
    if model_name == "prophet":
        return _predict_future_prophet(periods)
    raise ValueError(f"Unsupported model for future forecasting: {model_name}")


def _predict_future_xgboost(periods: int) -> pd.DataFrame:
    model = load_model_by_name("xgboost")
    clean_df = load_clean_data()

    climatology_cols = ["max_temp", "Monthly_load"] + REGION_COLS
    climatology = build_climatology(clean_df, climatology_cols)

    history = clean_df.set_index("datetime")[TARGET_COL]
    last_dt = clean_df["datetime"].max()

    predictions = []
    for step in range(1, periods + 1):
        target_dt = last_dt + pd.Timedelta(hours=step)
        row = {"datetime": target_dt}
        row.update(add_time_features(pd.DataFrame({"datetime": [target_dt]})).iloc[0].to_dict())
        row.update(compute_lag_and_rolling(history, target_dt))
        for col in climatology_cols:
            row[col] = estimate_value(climatology, col, target_dt)

        X_row = pd.DataFrame([row])[FEATURE_COLS]
        pred = float(model.predict(X_row)[0])
        predictions.append({"datetime": target_dt, "predicted": pred})

        history.loc[target_dt] = pred  # feed prediction back in for next step's lags

    return pd.DataFrame(predictions)


def _predict_future_sequence_model(model_name: str, periods: int) -> pd.DataFrame:
    model = load_model_by_name(model_name)
    scaler = joblib.load(SCALER_DIR / "minmax_scaler.pkl")
    featured_df = load_featured_data()

    scaled_col = f"{TARGET_COL} (scaled)"
    scaled_series = featured_df[scaled_col].values.astype("float32")
    window = list(scaled_series[-WINDOW_SIZE:])
    last_dt = featured_df["datetime"].max()

    predictions = []
    for step in range(1, periods + 1):
        x = np.array(window[-WINDOW_SIZE:]).reshape(1, WINDOW_SIZE, 1)
        scaled_pred = float(model.predict(x, verbose=0).flatten()[0])
        window.append(scaled_pred)

        target_dt = last_dt + pd.Timedelta(hours=step)
        pred_mw = float(scaler.inverse_transform([[scaled_pred]])[0][0])
        predictions.append({"datetime": target_dt, "predicted": pred_mw})

    return pd.DataFrame(predictions)


def _predict_future_sarima(periods: int) -> pd.DataFrame:
    model = load_model_by_name("sarima")
    clean_df = load_clean_data()

    daily_series = clean_df.set_index("datetime")[TARGET_COL].resample("D").mean()
    daily_split_idx = int(len(daily_series) * 0.8)
    held_out_test = daily_series.iloc[daily_split_idx:]

    # Extend the fitted model with the held-out data it was tested on,
    # so its internal "last known point" becomes the true dataset end
    # (~2024-04-30), not the original training cutoff (~2023-04-07)
    extended_model = model.append(held_out_test, refit=False)

    forecast = extended_model.forecast(steps=periods)
    return pd.DataFrame({"datetime": forecast.index, "predicted": forecast.values})


def _predict_future_prophet(periods: int) -> pd.DataFrame:
    model = load_model_by_name("prophet")
    clean_df = load_clean_data()
    climatology = build_climatology(clean_df, ["max_temp"])

    last_dt = clean_df["datetime"].max()
    future_dates = pd.date_range(last_dt + pd.Timedelta(hours=1), periods=periods, freq="H")
    future_df = pd.DataFrame({"ds": future_dates})
    future_df["max_temp"] = future_df["ds"].apply(lambda dt: estimate_value(climatology, "max_temp", dt))

    forecast = model.predict(future_df)
    return pd.DataFrame({"datetime": forecast["ds"], "predicted": forecast["yhat"]})