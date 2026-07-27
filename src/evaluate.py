"""
src/evaluate.py

Reusable metric functions — RMSE, MAE, MAPE — used by every training
notebook (05-10) and now reused by the dashboard's Predict page.
"""

import numpy as np


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error, as a percentage (e.g. 4.2 means 4.2%)."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_true != 0  # avoid division by zero
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_metrics(y_true, y_pred) -> dict:
    """Convenience wrapper — returns all three metrics in one dict, used
    directly by dashboard/pages/02_predict.py to show metric cards."""
    return {
        "RMSE": round(rmse(y_true, y_pred), 2),
        "MAE": round(mae(y_true, y_pred), 2),
        "MAPE": round(mape(y_true, y_pred), 2),
    }