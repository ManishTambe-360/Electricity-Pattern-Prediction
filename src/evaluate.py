import numpy as np


def compute_metrics(actual, predicted) -> dict:
    """Standard RMSE/MAE/MAPE, used consistently across every model in this project."""
    actual = np.asarray(actual, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    mask = ~np.isnan(actual) & ~np.isnan(predicted)
    actual, predicted = actual[mask], predicted[mask]
    if len(actual) == 0:
        return {"RMSE": float("nan"), "MAE": float("nan"), "MAPE": float("nan")}
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}