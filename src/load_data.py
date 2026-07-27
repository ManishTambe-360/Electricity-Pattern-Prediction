from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SCALER_DIR = BASE_DIR / "data" / "scalers"

DATETIME_COL = "datetime"


def load_clean_data() -> pd.DataFrame:
    """Phase 3 output — cleaned, merged, but not yet feature-engineered."""
    df = pd.read_csv(PROCESSED_DIR / "clean_data.csv", parse_dates=[DATETIME_COL])
    return df.sort_values(DATETIME_COL).reset_index(drop=True)


def load_featured_data() -> pd.DataFrame:
    """Phase 4 output — full feature set, used by XGBoost/LSTM/GRU."""
    df = pd.read_csv(PROCESSED_DIR / "featured_data.csv", parse_dates=[DATETIME_COL])
    return df.sort_values(DATETIME_COL).reset_index(drop=True)


def load_train_test_split():
    split_dir = PROCESSED_DIR / "train_test_split"
    X_train = pd.read_csv(split_dir / "X_train.csv")
    X_test = pd.read_csv(split_dir / "X_test.csv")
    y_train = pd.read_csv(split_dir / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(split_dir / "y_test.csv").squeeze("columns")
    return X_train, X_test, y_train, y_test