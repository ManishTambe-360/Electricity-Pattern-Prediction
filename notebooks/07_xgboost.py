import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV

warnings.filterwarnings("ignore")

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
SPLIT_DIR = PROCESSED_DIR / "train_test_split"
FIG_DIR = BASE_DIR / "results" / "figures"
MODEL_DIR = BASE_DIR / "models"
METRICS_DIR = BASE_DIR / "results" / "metrics"

for d in [FIG_DIR, MODEL_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

FEATURED_DATA_FILE = PROCESSED_DIR / "featured_data.csv"
DATETIME_COL = "datetime"
TARGET_COL = "National Hourly Demand"

# ---------------------------------------------------------------------------
# Load train/test splits from Phase 4
# ---------------------------------------------------------------------------
t0 = time.time()
X_train = pd.read_csv(SPLIT_DIR / "X_train.csv")
X_test = pd.read_csv(SPLIT_DIR / "X_test.csv")
y_train = pd.read_csv(SPLIT_DIR / "y_train.csv").squeeze("columns")
y_test = pd.read_csv(SPLIT_DIR / "y_test.csv").squeeze("columns")

print(f"Loaded splits: X_train {X_train.shape}, X_test {X_test.shape}  "
      f"({time.time()-t0:.1f}s)")
print(f"Feature columns: {list(X_train.columns)}")

# Recover datetime for the test period (for plotting) — same chronological
# split as Phase 4, so the tail of featured_data.csv lines up with X_test
featured_df = pd.read_csv(FEATURED_DATA_FILE, usecols=[DATETIME_COL], parse_dates=[DATETIME_COL])
test_datetimes = featured_df[DATETIME_COL].iloc[-len(X_test):].reset_index(drop=True)

# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------
def compute_metrics(actual, predicted) -> dict:
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    mae = float(np.mean(np.abs(actual - predicted)))
    mape = float(np.mean(np.abs((actual - predicted) / actual)) * 100)
    return {"RMSE": rmse, "MAE": mae, "MAPE": mape}

# ---------------------------------------------------------------------------
# Step 1: Train XGBoost with default parameters first (baseline)
# tree_method="hist" — fast, memory-efficient histogram algorithm,
# well suited to weaker/older CPUs vs the default exact method
# ---------------------------------------------------------------------------
print("\nTraining baseline XGBoost (default parameters)...")
t0 = time.time()
baseline_model = XGBRegressor(
    tree_method="hist",
    n_jobs=2,          # conservative for an older, likely 2-4 core CPU
    random_state=42,
)
baseline_model.fit(X_train, y_train)
print(f"Baseline training complete in {time.time()-t0:.1f}s")

baseline_pred = baseline_model.predict(X_test)
baseline_metrics = compute_metrics(y_test, baseline_pred)
print(f"Baseline XGBoost — RMSE: {baseline_metrics['RMSE']:.2f} | "
      f"MAE: {baseline_metrics['MAE']:.2f} | MAPE: {baseline_metrics['MAPE']:.2f}%")

# ---------------------------------------------------------------------------
# Step 2: Hyperparameter tuning — learning rate, max depth, n_estimators
# Uses RandomizedSearchCV with few iterations and few CV folds to stay fast
# on limited hardware, instead of an exhaustive grid search
# ---------------------------------------------------------------------------
print("\nTuning hyperparameters (RandomizedSearchCV, lightweight settings "
      "for low-end hardware)...")
t0 = time.time()

param_distributions = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
}

search_model = XGBRegressor(tree_method="hist", n_jobs=2, random_state=42)

random_search = RandomizedSearchCV(
    estimator=search_model,
    param_distributions=param_distributions,
    n_iter=15,              # only 15 combinations tried, not exhaustive
    cv=3,                   # 3-fold, not 5 — fewer refits, faster
    scoring="neg_root_mean_squared_error",
    n_jobs=1,                # outer loop single-threaded; inner model uses n_jobs=2
                              # avoids oversubscribing your CPU cores
    random_state=42,
    verbose=1,
)

random_search.fit(X_train, y_train)
print(f"\nHyperparameter search complete in {time.time()-t0:.1f}s")
print(f"Best parameters found: {random_search.best_params_}")

best_model = random_search.best_estimator_
tuned_pred = best_model.predict(X_test)
tuned_metrics = compute_metrics(y_test, tuned_pred)

print(f"\nTuned XGBoost — RMSE: {tuned_metrics['RMSE']:.2f} | "
      f"MAE: {tuned_metrics['MAE']:.2f} | MAPE: {tuned_metrics['MAPE']:.2f}%")
print(f"(Baseline was — RMSE: {baseline_metrics['RMSE']:.2f} | "
      f"MAE: {baseline_metrics['MAE']:.2f} | MAPE: {baseline_metrics['MAPE']:.2f}%)")

improvement = baseline_metrics["MAPE"] - tuned_metrics["MAPE"]
print(f"MAPE improvement from tuning: {improvement:+.2f} percentage points")

# ---------------------------------------------------------------------------
# Step 3: Feature importance chart
# ---------------------------------------------------------------------------
importance = pd.Series(best_model.feature_importances_, index=X_train.columns)
importance = importance.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(importance.index, importance.values, color="#1f77b4")
ax.set_title("XGBoost Feature Importance")
ax.set_xlabel("Importance")
fig.tight_layout()
fig.savefig(FIG_DIR / "xgboost_feature_importance.png", dpi=150)
plt.close(fig)
print(f"\nSaved feature importance chart to: "
      f"{FIG_DIR / 'xgboost_feature_importance.png'}")

print("\nTop 5 most important features:")
print(importance.sort_values(ascending=False).head(5).to_string())

# ---------------------------------------------------------------------------
# Step 4: Actual vs predicted plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_datetimes, y_test.values, label="Actual", color="#1f77b4", linewidth=0.8)
ax.plot(test_datetimes, tuned_pred, label="XGBoost Predicted", color="#d62728", linewidth=0.8)
ax.set_title("Tuned XGBoost — Actual vs Predicted")
ax.set_xlabel("Date")
ax.set_ylabel("National Hourly Demand")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "xgboost_actual_vs_predicted.png", dpi=150)
plt.close(fig)
print(f"Saved actual vs predicted chart to: "
      f"{FIG_DIR / 'xgboost_actual_vs_predicted.png'}")

# ---------------------------------------------------------------------------
# Step 5: Save model
# ---------------------------------------------------------------------------
model_path = MODEL_DIR / "xgboost_model.pkl"
joblib.dump(best_model, model_path)
print(f"\nSaved tuned model to: {model_path}")

# ---------------------------------------------------------------------------
# Step 6: Save metrics, log to MLflow
# ---------------------------------------------------------------------------
metrics_df = pd.DataFrame([
    {"model": "XGBoost_baseline", **baseline_metrics},
    {"model": "XGBoost_tuned", "best_params": str(random_search.best_params_), **tuned_metrics},
])
metrics_path = METRICS_DIR / "xgboost_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)
print(f"Saved metrics to: {metrics_path}")

if MLFLOW_AVAILABLE:
    with mlflow.start_run(run_name="XGBoost_baseline"):
        mlflow.log_metrics(baseline_metrics)
    with mlflow.start_run(run_name="XGBoost_tuned"):
        mlflow.log_params(random_search.best_params_)
        mlflow.log_metrics(tuned_metrics)
    print("Logged metrics to MLflow.")

print("\nDone.")