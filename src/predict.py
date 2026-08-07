"""
src/predict.py

Loads any saved model (National or Regional) and runs predictions.
Powers dashboard/pages/02_predict.py.

UPDATE: Regional predictions are now implemented for all 5 live models
(XGBoost, SARIMA, Prophet, LSTM, GRU) using the models trained in
notebooks/13-17_regional_*.py. ARIMA remains National-only (unbuilt —
see load_model()'s NotImplementedError).

Design choices (unchanged from before):
  1. Model/horizon guardrail: SOFT WARNING (ALLOW_OVERRIDE = True below).
  2. Prophet future temperature: historical monthly average (seasonal estimate).
"""

import os
import pickle
import numpy as np
import pandas as pd

from src import load_data, features, evaluate

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
REGIONAL_MODELS_DIR = os.path.join(MODELS_DIR, "regional")
SCALER_PATH = os.path.join(PROJECT_ROOT, "data", "scalers", "minmax_scaler.pkl")
REGIONAL_SCALER_DIR = os.path.join(PROJECT_ROOT, "data", "scalers", "regional")

ALLOW_OVERRIDE = True

SHORT_HORIZON_MODELS = {"XGBoost", "LSTM", "GRU"}
LONG_HORIZON_MODELS = {"SARIMA", "Prophet"}
SHORT_HORIZON_CUTOFF_HOURS = 48
SEQ_LEN = 24


# ---------------------------------------------------------------------------
# Region name helpers
# ---------------------------------------------------------------------------

def region_safe_name(region_col: str) -> str:
    """'Northen Region Hourly Demand' -> 'Northen'. Matches the naming
    used by notebooks/13-17_regional_*.py when saving model files."""
    return region_col.split(" Region")[0].replace(" ", "_")


def _check_region(region: str):
    """Validates region is a known column — no longer blocks non-National
    regions, since regional models now exist."""
    if region not in load_data.REGION_COLUMNS:
        raise ValueError(
            f"Unknown region '{region}'. Must be one of: {load_data.REGION_COLUMNS}"
        )


def _is_national(region: str) -> bool:
    return region == load_data.TARGET_COL


# ---------------------------------------------------------------------------
# Model recommendation / guardrails (unchanged)
# ---------------------------------------------------------------------------

def recommend_model(horizon_hours: int) -> dict:
    if horizon_hours <= SHORT_HORIZON_CUTOFF_HOURS:
        return {
            "recommended": "XGBoost", "category": "short",
            "note": (f"Horizon is {horizon_hours}hr (<= {SHORT_HORIZON_CUTOFF_HOURS}hr). "
                      f"XGBoost/LSTM/GRU are recommended — they rely on recent lag "
                      f"values, which are reliable at this range."),
        }
    return {
        "recommended": "SARIMA", "category": "long",
        "note": (f"Horizon is {horizon_hours}hr (> {SHORT_HORIZON_CUTOFF_HOURS}hr). "
                  f"SARIMA/Prophet are recommended — XGBoost/LSTM/GRU's accuracy "
                  f"drops sharply here since predictions compound as lag inputs."),
    }


def check_guardrail(model_name: str, horizon_hours: int) -> dict:
    rec = recommend_model(horizon_hours)
    is_short_choice = model_name in SHORT_HORIZON_MODELS
    is_long_choice = model_name in LONG_HORIZON_MODELS
    mismatch = (rec["category"] == "short" and is_long_choice) or (
        rec["category"] == "long" and is_short_choice
    )
    if not mismatch:
        return {"ok": True, "message": ""}
    return {"ok": False, "message": f"{model_name} isn't the best fit for a {horizon_hours}hr horizon. {rec['note']}"}


# ---------------------------------------------------------------------------
# Model loading — now region-aware
# ---------------------------------------------------------------------------

def _model_path(model_name: str, region: str, ext: str) -> str:
    """Resolves National vs Regional file paths using each notebook's
    save-naming convention."""
    if _is_national(region):
        filename = {
            "SARIMA": "sarima_model", "Prophet": "prophet_model",
            "XGBoost": "xgboost_model", "LSTM": "lstm_model", "GRU": "gru_model",
        }[model_name]
        return os.path.join(MODELS_DIR, f"{filename}.{ext}")

    safe_region = region_safe_name(region)
    prefix = {
        "SARIMA": "sarima", "Prophet": "prophet",
        "XGBoost": "xgboost", "LSTM": "lstm", "GRU": "gru",
    }[model_name]
    return os.path.join(REGIONAL_MODELS_DIR, f"{prefix}_{safe_region}.{ext}")


def load_model(model_name: str, region: str = None):
    region = region or load_data.TARGET_COL
    if model_name == "ARIMA":
        raise NotImplementedError(
            "ARIMA doesn't support live prediction for National or any region "
            "(trained as 6 separate yearly models, National only). Show the "
            "static charts on the Model Insights page instead."
        )

    if model_name in ("SARIMA", "XGBoost"):
        path = _model_path(model_name, region, "pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model found for {model_name}/{region} at {path}")
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except pickle.UnpicklingError:
            import joblib
            return joblib.load(path)

    if model_name == "Prophet":
        path = _model_path(model_name, region, "json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model found for {model_name}/{region} at {path}")
        from prophet.serialize import model_from_json
        with open(path, "r") as f:
            return model_from_json(f.read())

    if model_name in ("LSTM", "GRU"):
        path = _model_path(model_name, region, "h5")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No saved model found for {model_name}/{region} at {path}")
        import tensorflow as tf
        return tf.keras.models.load_model(path, compile=False)

    raise ValueError(f"Unknown model_name: {model_name}")


def load_scaler(region: str = None):
    """LSTM/GRU need a region-specific scaler — different regions have very
    different demand scales, so National's scaler can't be reused."""
    region = region or load_data.TARGET_COL
    import joblib
    if _is_national(region):
        path = SCALER_PATH
    else:
        safe_region = region_safe_name(region)
        path = os.path.join(REGIONAL_SCALER_DIR, f"minmax_scaler_{safe_region}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Scaler not found for region '{region}' at {path}")
    return joblib.load(path)


def _feature_columns_for(region: str) -> list:
    """National's model uses all 5 regions as input features. Each regional
    model uses the OTHER 4 regions (excluding itself) as input features —
    matches notebooks/13_regional_xgboost.py's regional_feature_columns()."""
    cols = ["hour", "day_of_week", "month", "year", "is_weekend", "is_holiday"]
    cols += [f"lag_{lag}hr" for lag in features.LAG_HOURS]
    cols += [f"rolling_avg_{w}hr" for w in features.ROLLING_WINDOWS]
    cols += ["max_temp", "Monthly_load"]
    cols += [c for c in load_data.REGION_COLUMNS if c != region and c != load_data.TARGET_COL] \
        if _is_national(region) else \
        [c for c in load_data.REGION_COLUMNS if c != region]
    return cols


# ---------------------------------------------------------------------------
# Historical (backtest) predictions — now region-aware
# ---------------------------------------------------------------------------

def predict_historical(model_name: str, start_date, end_date, region: str = "National") -> dict:
    if model_name == "ARIMA":
        raise NotImplementedError(
            "ARIMA doesn't support live prediction for National or any region "
            "(trained as 6 separate yearly models). Use the static charts on "
            "the Model Insights page instead."
        )

    region = load_data.TARGET_COL if region in ("National", None) else region
    _check_region(region)
    start_date, end_date = pd.to_datetime(start_date), pd.to_datetime(end_date)
    target_col = region
    feature_cols = _feature_columns_for(region)

    if model_name == "XGBoost":
        clean_df = load_data.load_clean_data()
        feat_df = features.build_features(clean_df, target_col=target_col)
        feat_df = feat_df.dropna(subset=feature_cols + [target_col])
        window = feat_df.loc[start_date:end_date]
        model = load_model(model_name, region)
        X = window[feature_cols]
        y_true = window[target_col]
        y_pred = model.predict(X)
        out_index = window.index

    elif model_name in ("LSTM", "GRU"):
        clean_df = load_data.load_clean_data()
        model = load_model(model_name, region)
        scaler = load_scaler(region)
        scaled = pd.Series(
            scaler.transform(clean_df[[target_col]])[:, 0], index=clean_df.index
        )
        window = scaled.loc[start_date:end_date]

        X_seq, y_true_list, idx_list = [], [], []
        for ts in window.index:
            seq_slice = scaled.loc[:ts].tail(SEQ_LEN)
            if len(seq_slice) < SEQ_LEN:
                continue
            X_seq.append(seq_slice.values.reshape(-1, 1))
            y_true_list.append(clean_df.loc[ts, target_col])
            idx_list.append(ts)

        X_seq = np.array(X_seq)
        y_pred_scaled = model.predict(X_seq, verbose=0).flatten()
        y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_true = np.array(y_true_list)
        out_index = idx_list

    elif model_name == "SARIMA":
        model = load_model(model_name, region)
        daily = load_data.load_clean_data()[target_col].resample("D").mean()
        split_idx = int(len(daily) * 0.8)
        held_out = daily.iloc[split_idx:]
        extended_model = model.append(held_out, refit=False)
        pred = extended_model.get_prediction(start=start_date, end=end_date).predicted_mean
        y_true = daily.loc[start_date:end_date]
        y_pred = pred.reindex(y_true.index)
        out_index = y_true.index

    elif model_name == "Prophet":
        model = load_model(model_name, region)
        clean = load_data.load_clean_data()
        daily = clean[[target_col, load_data.TEMP_COL]].resample("D").mean()
        future = daily.loc[start_date:end_date].reset_index()
        future = future.rename(columns={load_data.DATETIME_COL: "ds"})
        forecast = model.predict(future[["ds", load_data.TEMP_COL]])
        y_true = daily.loc[start_date:end_date, target_col].values
        y_pred = forecast["yhat"].values
        out_index = daily.loc[start_date:end_date].index

    else:
        raise ValueError(f"Unsupported model for historical predict: {model_name}")

    out = pd.DataFrame({"actual": y_true, "predicted": y_pred}, index=out_index)
    out.index.name = "datetime"
    metrics = evaluate.compute_metrics(out["actual"], out["predicted"])
    return {"df": out.reset_index(), "metrics": metrics}


# ---------------------------------------------------------------------------
# Future (genuine forecast) predictions — now region-aware
# ---------------------------------------------------------------------------

def predict_future(model_name: str, steps_ahead: int, region: str = "National") -> dict:
    if model_name == "ARIMA":
        raise NotImplementedError(
            "ARIMA doesn't support live prediction for National or any region "
            "(trained as 6 separate yearly models). Use the static charts on "
            "the Model Insights page instead."
        )

    region = load_data.TARGET_COL if region in ("National", None) else region
    _check_region(region)
    target_col = region
    last_date = load_data.get_last_known_date()
    disclaimer = (
        f"This forecast continues from {last_date.date()} (the dataset's last "
        f"known date), not from today."
    )

    if model_name in ("XGBoost", "LSTM", "GRU"):
        clean_df = load_data.load_clean_data()
        feature_cols = _feature_columns_for(region)
        history = features.build_features(clean_df, target_col=target_col)
        model = load_model(model_name, region)
        scaler = load_scaler(region) if model_name in ("LSTM", "GRU") else None

        preds = []
        future_ts = last_date
        for _ in range(steps_ahead):
            future_ts = future_ts + pd.Timedelta(hours=1)
            row = pd.DataFrame(index=[future_ts])
            row = features.add_calendar_features(row)
            for lag in features.LAG_HOURS:
                lag_ts = future_ts - pd.Timedelta(hours=lag)
                row[f"lag_{lag}hr"] = history[target_col].get(lag_ts, np.nan)
            for w in features.ROLLING_WINDOWS:
                row[f"rolling_avg_{w}hr"] = history[target_col].tail(w).mean()
            row[load_data.TEMP_COL] = history[load_data.TEMP_COL].iloc[-1]
            for other_col in [c for c in load_data.REGION_COLUMNS if c != target_col]:
                if other_col in feature_cols:
                    row[other_col] = history[other_col].iloc[-1]
            row = row.dropna(axis=1, how="all")

            X = row.reindex(columns=feature_cols, fill_value=np.nan)
            if X.isnull().any().any():
                X = X.ffill(axis=1).bfill(axis=1)

            if model_name == "XGBoost":
                y_next = float(model.predict(X)[0])
            else:
                seq = history[[target_col]].tail(SEQ_LEN - 1)
                seq_scaled = scaler.transform(seq.values)
                last_val_scaled = scaler.transform([[history[target_col].iloc[-1]]])
                seq_full = np.concatenate([seq_scaled, last_val_scaled]).reshape(1, SEQ_LEN, 1)
                y_next_scaled = model.predict(seq_full, verbose=0)[0][0]
                y_next = float(scaler.inverse_transform([[y_next_scaled]])[0][0])

            preds.append((future_ts, y_next))
            new_row = pd.DataFrame({target_col: [y_next]}, index=[future_ts])
            for c in row.columns:
                if c != target_col and c in history.columns:
                    new_row[c] = row[c].values[0]
            history = pd.concat([history, new_row])

        out = pd.DataFrame(preds, columns=["datetime", "predicted"])

    elif model_name == "SARIMA":
        model = load_model(model_name, region)
        steps_days = max(1, steps_ahead // 24)
        forecast = model.get_forecast(steps=steps_days)
        idx = pd.date_range(last_date.normalize() + pd.Timedelta(days=1), periods=steps_days, freq="D")
        out = pd.DataFrame({"datetime": idx, "predicted": forecast.predicted_mean.values})

    elif model_name == "Prophet":
        model = load_model(model_name, region)
        steps_days = max(1, steps_ahead // 24)
        idx = pd.date_range(last_date.normalize() + pd.Timedelta(days=1), periods=steps_days, freq="D")
        future = pd.DataFrame({"ds": idx})

        clean = load_data.load_clean_data()
        monthly_avg_temp = clean.groupby(clean.index.month)[load_data.TEMP_COL].mean()
        future[load_data.TEMP_COL] = future["ds"].dt.month.map(monthly_avg_temp)

        forecast = model.predict(future)
        out = forecast[["ds", "yhat"]].rename(columns={"ds": "datetime", "yhat": "predicted"})

    else:
        raise ValueError(f"Unsupported model for future predict: {model_name}")

    return {"df": out, "disclaimer": disclaimer}