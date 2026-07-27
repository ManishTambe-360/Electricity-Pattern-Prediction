"""
src/predict.py

Loads any saved model and runs predictions. Powers dashboard/pages/02_predict.py
(the core "Predict" page) and is read by 03_model_insights.py indirectly via
recommend_model().

⚠️ Two open decisions from the handoff docs are RESOLVED here with a
specific choice — flagged clearly so your team can revisit them:

  1. Model/horizon guardrail (Page 2 note): implemented as a SOFT WARNING,
     not a hard block. The user can still run a "wrong" model/horizon
     combination, but sees a clear caution message first. Change
     ALLOW_OVERRIDE to False below to make it a hard block instead.

  2. Prophet future temperature (PROJECT_SUMMARY "unresolved" note):
     implemented as a seasonal estimate — the historical average max_temp
     for that calendar month — rather than a non-regressor fallback.

  3. Regional predictions (Open Decision #1): NOT implemented. Every
     function below predicts National demand only, matching the trained
     models. Passing a region other than "National" raises a clear error
     rather than silently returning wrong numbers.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd

from src import load_data, features, evaluate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SCALER_PATH = os.path.join(PROJECT_ROOT, "data", "scalers", "minmax_scaler.pkl")

ALLOW_OVERRIDE = True  # soft warning (True) vs hard block (False) — see docstring

MODEL_FILES = {
    "ARIMA": None,  # not live-predictable — see recommend_model() / NotImplementedError below
    "SARIMA": os.path.join(MODELS_DIR, "sarima_model.pkl"),
    "Prophet": os.path.join(MODELS_DIR, "prophet_model.pkl"),
    "XGBoost": os.path.join(MODELS_DIR, "xgboost_model.pkl"),
    "LSTM": os.path.join(MODELS_DIR, "lstm_model.h5"),
    "GRU": os.path.join(MODELS_DIR, "gru_model.h5"),
}

# Short horizon = these; long horizon = SARIMA/Prophet. Matches Phase 10's
# "Critical interpretive note" about lag-dependent models vs. honest long-horizon ones.
SHORT_HORIZON_MODELS = {"XGBoost", "LSTM", "GRU"}
LONG_HORIZON_MODELS = {"SARIMA", "Prophet"}
SHORT_HORIZON_CUTOFF_HOURS = 48

SEQ_LEN = 24  # LSTM/GRU input window, per the Phase 8/9 architecture spec


# ---------------------------------------------------------------------------
# Model recommendation / guardrails
# ---------------------------------------------------------------------------

def recommend_model(horizon_hours: int) -> dict:
    """
    Suggests a model for a given forecast horizon and flags whether a
    *different* model choice would be a mismatch.

    Returns:
        {
          "recommended": "XGBoost",
          "category": "short" | "long",
          "note": "<human-readable explanation>"
        }
    """
    if horizon_hours <= SHORT_HORIZON_CUTOFF_HOURS:
        return {
            "recommended": "XGBoost",
            "category": "short",
            "note": (
                f"Horizon is {horizon_hours}hr (<= {SHORT_HORIZON_CUTOFF_HOURS}hr). "
                f"XGBoost/LSTM/GRU are recommended — they rely on recent lag "
                f"values, which are reliable at this range. ARIMA/SARIMA/Prophet "
                f"will likely underperform here."
            ),
        }
    return {
        "recommended": "SARIMA",
        "category": "long",
        "note": (
            f"Horizon is {horizon_hours}hr (> {SHORT_HORIZON_CUTOFF_HOURS}hr). "
            f"SARIMA/Prophet are recommended — XGBoost/LSTM/GRU's accuracy "
            f"drops sharply here because their own predictions become the lag "
            f"inputs for later steps, compounding error."
        ),
    }


def check_guardrail(model_name: str, horizon_hours: int) -> dict:
    """
    Returns {"ok": bool, "message": str}. If ok is False and ALLOW_OVERRIDE
    is True, the dashboard should show `message` as a warning but still let
    the user proceed. If ALLOW_OVERRIDE is False, the dashboard should block
    the run entirely and show `message` as an error.
    """
    rec = recommend_model(horizon_hours)
    is_short_choice = model_name in SHORT_HORIZON_MODELS
    is_long_choice = model_name in LONG_HORIZON_MODELS
    mismatch = (rec["category"] == "short" and is_long_choice) or (
        rec["category"] == "long" and is_short_choice
    )
    if not mismatch:
        return {"ok": True, "message": ""}
    return {
        "ok": False,
        "message": (
            f"{model_name} isn't the best fit for a {horizon_hours}hr horizon. "
            f"{rec['note']}"
        ),
    }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_name: str):
    if model_name == "ARIMA":
        raise NotImplementedError(
            "ARIMA doesn't support live prediction (it was trained as 6 separate "
            "yearly models). Show the static charts from results/figures/ "
            "(arima_forecast_2019.png ... 2024.png) on the Model Insights page instead."
        )

    path = MODEL_FILES.get(model_name)
    if path is None or not os.path.exists(path):
        raise FileNotFoundError(f"No saved model file found for '{model_name}' at {path}")

    if model_name in ("SARIMA", "XGBoost"):
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except pickle.UnpicklingError:
            import joblib
            return joblib.load(path)

    if model_name == "Prophet":
        try:
            from prophet.serialize import model_from_json
            with open(path.replace(".pkl", ".json"), "r") as f:
                return model_from_json(f.read())
        except (ImportError, FileNotFoundError):
            with open(path, "rb") as f:
                return pickle.load(f)

    if model_name in ("LSTM", "GRU"):
        import tensorflow as tf
        # compile=False avoids the newer-Keras deserialization bug noted in
        # PROJECT_SUMMARY's Phase 10 fix.
        return tf.keras.models.load_model(path, compile=False)

    raise ValueError(f"Unknown model_name: {model_name}")


def load_scaler():
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found at {SCALER_PATH}")
    import joblib
    return joblib.load(SCALER_PATH)


def _check_region(region: str):
    if region != load_data.TARGET_COL:
        raise NotImplementedError(
            f"Only '{load_data.TARGET_COL}' predictions are currently supported "
            f"(see Phase 12 spec, Open Decision #1). '{region}' was requested. "
            f"Extending src/predict.py to support per-region models is unbuilt work."
        )


# ---------------------------------------------------------------------------
# Historical (backtest) predictions
# ---------------------------------------------------------------------------

def predict_historical(model_name: str, start_date, end_date, region: str = "National") -> dict:
    """
    Returns:
        {
          "df": DataFrame[datetime, actual, predicted],
          "metrics": {"RMSE":.., "MAE":.., "MAPE":..}
        }
    """
    _check_region(region)
    start_date, end_date = pd.to_datetime(start_date), pd.to_datetime(end_date)

    if model_name in ("XGBoost",):
        feat_df = load_data.load_featured_data()
        window = feat_df.loc[start_date:end_date].dropna()
        model = load_model(model_name)
        X = window[features.feature_columns()]
        y_true = window[load_data.TARGET_COL]
        y_pred = model.predict(X)

    elif model_name in ("LSTM", "GRU"):
        feat_df = load_data.load_featured_data()
        cols = features.feature_columns()
        window = feat_df.loc[start_date:end_date].dropna()
        model = load_model(model_name)
        scaler = load_scaler()

        X_seq, y_true_list, idx_list = [], [], []
        vals = feat_df.loc[:end_date].dropna()
        for ts in window.index:
            seq_slice = vals.loc[:ts].tail(SEQ_LEN)
            if len(seq_slice) < SEQ_LEN:
                continue
            X_seq.append(seq_slice[[load_data.SCALED_TARGET_COL]].values)
            y_true_list.append(vals.loc[ts, load_data.TARGET_COL])
            idx_list.append(ts)

        X_seq = np.array(X_seq)
        y_pred_scaled = model.predict(X_seq, verbose=0).flatten()
        # Inverse-transform back to MW scale (Phase 8/9 Step 4)
        y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_true = np.array(y_true_list)
        window = pd.DataFrame(index=idx_list)

    elif model_name == "SARIMA":
        model = load_model(model_name)
        daily = load_data.load_clean_data()[load_data.TARGET_COL].resample("D").mean()
        pred = model.predict(start=start_date, end=end_date)
        y_true = daily.loc[start_date:end_date]
        y_pred = pred.reindex(y_true.index)
        window = pd.DataFrame(index=y_true.index)

    elif model_name == "Prophet":
        model = load_model(model_name)
        clean = load_data.load_clean_data()
        daily = clean[[load_data.TARGET_COL, load_data.TEMP_COL]].resample("D").mean()
        future = daily.loc[start_date:end_date].reset_index()
        future = future.rename(columns={load_data.DATETIME_COL: "ds"})
        if load_data.TEMP_COL in future.columns:
            future = future.rename(columns={load_data.TEMP_COL: load_data.TEMP_COL})
        forecast = model.predict(future[["ds", load_data.TEMP_COL]])
        y_true = daily.loc[start_date:end_date, load_data.TARGET_COL].values
        y_pred = forecast["yhat"].values
        window = pd.DataFrame(index=daily.loc[start_date:end_date].index)

    else:
        raise ValueError(f"Unsupported model for historical predict: {model_name}")

    out = pd.DataFrame({"actual": y_true, "predicted": y_pred}, index=window.index)
    out.index.name = "datetime"
    metrics = evaluate.compute_metrics(out["actual"], out["predicted"])
    return {"df": out.reset_index(), "metrics": metrics}


# ---------------------------------------------------------------------------
# Future (genuine forecast) predictions
# ---------------------------------------------------------------------------

def predict_future(model_name: str, steps_ahead: int, region: str = "National") -> dict:
    """
    Forecasts `steps_ahead` HOURS beyond the dataset's last known date.

    Returns:
        {
          "df": DataFrame[datetime, predicted],
          "disclaimer": "<mandatory banner text per Phase 12 spec>"
        }
    """
    _check_region(region)
    last_date = load_data.get_last_known_date()
    disclaimer = (
        f"This forecast continues from {last_date.date()} (the dataset's last "
        f"known date), not from today."
    )

    if model_name in ("XGBoost", "LSTM", "GRU"):
        feat_df = load_data.load_featured_data()
        cols = features.feature_columns()
        history = feat_df.copy()
        model = load_model(model_name)
        scaler = load_scaler() if model_name in ("LSTM", "GRU") else None

        preds = []
        future_ts = last_date
        for _ in range(steps_ahead):
            future_ts = future_ts + pd.Timedelta(hours=1)
            # Build one future row: calendar features are deterministic;
            # lag/rolling features come from actual history + prior predictions.
            row = pd.DataFrame(index=[future_ts])
            row = features.add_calendar_features(row)
            for lag in features.LAG_HOURS:
                lag_ts = future_ts - pd.Timedelta(hours=lag)
                row[f"lag_{lag}hr"] = history[load_data.TARGET_COL].get(lag_ts, np.nan)
            for w in features.ROLLING_WINDOWS:
                row[f"rolling_avg_{w}hr"] = history[load_data.TARGET_COL].tail(w).mean()
            row[load_data.TEMP_COL] = history[load_data.TEMP_COL].iloc[-1]  # carry last known temp forward
            row = row.dropna(axis=1, how="all")

            X = row.reindex(columns=cols, fill_value=np.nan)
            if X.isnull().any().any():
                # Not enough history (e.g. lag_168hr this early) — skip refining,
                # forward-fill from the most recent available value instead.
                X = X.fillna(method="ffill", axis=1).fillna(method="bfill", axis=1)

            if model_name == "XGBoost":
                y_next = float(model.predict(X)[0])
            else:  # LSTM / GRU — needs a full SEQ_LEN sequence, not one row
                seq = history[cols].tail(SEQ_LEN - 1)
                seq_full = pd.concat([seq, X])
                y_next_scaled = model.predict(seq_full.values[np.newaxis, ...], verbose=0)[0][0]
                y_next = float(scaler.inverse_transform([[y_next_scaled]])[0][0])

            preds.append((future_ts, y_next))
            new_row = X.copy()
            new_row[load_data.TARGET_COL] = y_next
            history = pd.concat([history, new_row])

        out = pd.DataFrame(preds, columns=["datetime", "predicted"])

    elif model_name == "SARIMA":
        model = load_model(model_name)
        steps_days = max(1, steps_ahead // 24)
        forecast = model.get_forecast(steps=steps_days)
        idx = pd.date_range(last_date.normalize() + pd.Timedelta(days=1), periods=steps_days, freq="D")
        out = pd.DataFrame({"datetime": idx, "predicted": forecast.predicted_mean.values})

    elif model_name == "Prophet":
        model = load_model(model_name)
        steps_days = max(1, steps_ahead // 24)
        future = model.make_future_dataframe(periods=steps_days, freq="D", include_history=False)

        # Unresolved-in-spec problem: no real future temperature. Estimate
        # using the historical average max_temp for that calendar month.
        clean = load_data.load_clean_data()
        monthly_avg_temp = clean.groupby(clean.index.month)[load_data.TEMP_COL].mean()
        future[load_data.TEMP_COL] = future["ds"].dt.month.map(monthly_avg_temp)

        forecast = model.predict(future)
        out = forecast[["ds", "yhat"]].rename(columns={"ds": "datetime", "yhat": "predicted"})

    else:
        raise ValueError(f"Unsupported model for future predict: {model_name}")

    return {"df": out, "disclaimer": disclaimer}