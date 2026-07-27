"""
src/anomaly.py

NEW module — not part of Phases 1-11, built specifically to power
dashboard/pages/04_anomaly_detection.py (per DASHBOARD_DESIGN_SPEC.pdf).

Method (explainable, not a black-box model, per the design spec):
  For each date, compare its demand to the historical distribution of
  demand on that SAME day-of-year across all other years in the dataset.
  Flag it as anomalous if it deviates more than N standard deviations
  from that day-of-year's historical mean.

  This naturally catches things like:
    - The COVID dip (April 2020) — every day in that window is far below
      what that calendar day normally looks like in other years.
    - Festival surges / heatwave spikes — same idea, just above the mean
      instead of below it.

Design choice flagged in the spec as still open: "how sensitive should
detection be". Default here is N_STD = 3 (fairly conservative — only
flags clear outliers). Change N_STD when calling detect_anomalies() to
make it more or less sensitive.
"""

import pandas as pd


def detect_anomalies(
    df: pd.DataFrame,
    value_col: str = "National",
    n_std: float = 3.0,
) -> pd.DataFrame:
    """
    df must be datetime-indexed (e.g. output of load_data.load_clean_data()).
    Returns a DAILY dataframe with columns:
      - value_col            (daily mean demand)
      - doy_mean, doy_std    (historical baseline for that day-of-year)
      - deviation             (value_col - doy_mean)
      - anomaly_score         (deviation / doy_std, i.e. a z-score)
      - is_anomaly             (bool, True if |anomaly_score| > n_std)
    """
    daily = df[[value_col]].resample("D").mean()
    daily["day_of_year"] = daily.index.dayofyear

    baseline = daily.groupby("day_of_year")[value_col].agg(["mean", "std"])
    baseline.columns = ["doy_mean", "doy_std"]

    daily = daily.join(baseline, on="day_of_year")
    daily["deviation"] = daily[value_col] - daily["doy_mean"]

    # Guard against div-by-zero for day-of-years with only 1 historical value
    safe_std = daily["doy_std"].replace(0, pd.NA)
    daily["anomaly_score"] = daily["deviation"] / safe_std
    daily["anomaly_score"] = daily["anomaly_score"].fillna(0)

    daily["is_anomaly"] = daily["anomaly_score"].abs() > n_std

    return daily.drop(columns=["day_of_year"])


def get_flagged_dates(anomaly_df: pd.DataFrame) -> pd.DataFrame:
    """
    Returns just the flagged rows, with a plain-language reason column,
    sorted by how extreme the anomaly is. Used for the table on Page 4.
    """
    flagged = anomaly_df[anomaly_df["is_anomaly"]].copy()
    flagged["reason"] = flagged["anomaly_score"].apply(
        lambda z: f"{abs(z):.1f} std {'below' if z < 0 else 'above'} normal for this day of year"
    )
    flagged = flagged.sort_values("anomaly_score", key=lambda s: s.abs(), ascending=False)
    return flagged[["deviation", "anomaly_score", "reason"]]