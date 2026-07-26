import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
FIG_DIR = BASE_DIR / "results" / "figures"
NOTES_DIR = BASE_DIR / "results" / "notes"

LOAD_FILE = RAW_DIR / "hourlyLoadDataIndia.xlsx"
TEMP_FILE = RAW_DIR / "monthly_temp.xlsx"

FIG_DIR.mkdir(parents=True, exist_ok=True)
NOTES_DIR.mkdir(parents=True, exist_ok=True)

REGIONS = ["North", "South", "East", "West", "Northeast", "Central"]
MIN_SANE_YEAR = 1990
MAX_SANE_YEAR = 2035


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_excel(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Expected file not found: {path}\n"
            f"Place the raw Kaggle files in '{RAW_DIR}' before running this script."
        )
    df = pd.read_excel(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _is_sane_date_series(dt: pd.Series) -> bool:
    """Reject parses that land outside a believable calendar range
    (guards against pandas misreading small integers as ns-epoch)."""
    valid = dt.dropna()
    if valid.empty:
        return False
    return valid.dt.year.between(MIN_SANE_YEAR, MAX_SANE_YEAR).mean() > 0.9


def find_year_month_columns(df: pd.DataFrame):
    cols_lower = {c.lower(): c for c in df.columns}
    year_col = cols_lower.get("year")
    month_col = cols_lower.get("month")
    return year_col, month_col


def build_date_from_year_month(df: pd.DataFrame, year_col: str, month_col: str = None):
    """Construct a proper datetime column from separate Year (+ optional Month) columns."""
    years = pd.to_numeric(df[year_col], errors="coerce").astype("Int64")
    if month_col:
        months = pd.to_numeric(df[month_col], errors="coerce").astype("Int64")
        dt = pd.to_datetime(
            {"year": years, "month": months.fillna(1), "day": 1},
            errors="coerce",
        )
        label = f"{year_col}+{month_col}"
    else:
        dt = pd.to_datetime(years.astype(str), format="%Y", errors="coerce")
        label = year_col
    return dt, label


def find_datetime_column(df: pd.DataFrame):
    """Returns (datetime_series, label). Prefers explicit Year/Month columns,
    then named date/time columns, then a guarded generic fallback."""
    year_col, month_col = find_year_month_columns(df)
    if year_col is not None:
        dt, label = build_date_from_year_month(df, year_col, month_col)
        if _is_sane_date_series(dt):
            return dt, label

    name_candidates = [
        c for c in df.columns
        if any(k in c.lower() for k in ["date", "time", "timestamp", "ds"])
    ]
    for c in name_candidates:
        try:
            dt = pd.to_datetime(df[c], errors="raise")
            if _is_sane_date_series(dt):
                return dt, c
        except (ValueError, TypeError):
            continue

    # Guarded generic fallback: skip plain-integer columns (they trigger the
    # ns-epoch misparse bug), only accept parses landing in a sane year range.
    for c in df.columns:
        if pd.api.types.is_integer_dtype(df[c]):
            continue
        try:
            dt = pd.to_datetime(df[c], errors="coerce")
            if dt.notna().mean() > 0.9 and _is_sane_date_series(dt):
                return dt, c
        except (ValueError, TypeError):
            continue

    raise ValueError(
        f"Could not auto-detect a datetime column in columns: {list(df.columns)}. "
        f"Please set the date column manually near the top of the script."
    )


def find_national_demand_column(df: pd.DataFrame, exclude: list) -> str:
    candidates = [
        c for c in df.columns
        if c not in exclude
        and any(k in c.lower() for k in ["national", "total", "all_india", "india", "demand", "load"])
    ]
    if candidates:
        for key in ["national", "total", "all_india"]:
            for c in candidates:
                if key in c.lower():
                    return c
        return candidates[0]
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in exclude]
    if len(numeric_cols) == 1:
        return numeric_cols[0]
    raise ValueError(
        f"Could not auto-detect a national demand column in columns: {list(df.columns)}. "
        f"Please set NATIONAL_COL manually near the top of the script."
    )


def find_region_columns(df: pd.DataFrame, exclude: list) -> list:
    found = [c for c in df.columns if c not in exclude and c.strip() in REGIONS]
    if not found:
        found = [
            c for c in df.columns
            if c not in exclude
            and any(r.lower() in c.lower() for r in REGIONS)
        ]
    return found


def find_temperature_column(df: pd.DataFrame, exclude: list) -> str:
    candidates = [
        c for c in df.columns
        if c not in exclude and any(k in c.lower() for k in ["temp", "celsius", "°c"])
    ]
    if candidates:
        # Prefer max_temp if both min/max exist, since it best represents peak-demand-driving heat
        for key in ["max_temp", "max"]:
            for c in candidates:
                if key in c.lower():
                    return c
        return candidates[0]
    numeric_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in exclude]
    if len(numeric_cols) == 1:
        return numeric_cols[0]
    raise ValueError(
        f"Could not auto-detect a temperature column in columns: {list(df.columns)}. "
        f"Please set TEMP_COL manually near the top of the script."
    )


def missing_value_report(df: pd.DataFrame, name: str) -> pd.DataFrame:
    report = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(f"\n--- Missing value report: {name} ---")
    print(report)
    return report


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
load_df = load_excel(LOAD_FILE)
temp_df = load_excel(TEMP_FILE)

print(f"Loaded {LOAD_FILE.name}: {load_df.shape[0]} rows, {load_df.shape[1]} columns")
print(f"Loaded {TEMP_FILE.name}: {temp_df.shape[0]} rows, {temp_df.shape[1]} columns")

# ---------------------------------------------------------------------------
# Preview columns, shape, dtypes, missing values
# ---------------------------------------------------------------------------
print("\nhourlyLoadDataIndia.xlsx - columns:", list(load_df.columns))
print(load_df.head())
print(load_df.dtypes)

print("\nmonthly_temp.xlsx - columns:", list(temp_df.columns))
print(temp_df.head())
print(temp_df.dtypes)

load_missing = missing_value_report(load_df, "hourlyLoadDataIndia.xlsx")
temp_missing = missing_value_report(temp_df, "monthly_temp.xlsx")

load_dt_series, DATETIME_COL = find_datetime_column(load_df)
load_df["parsed_date"] = load_dt_series
NATIONAL_COL = find_national_demand_column(load_df, exclude=[DATETIME_COL, "parsed_date"])
REGION_COLS = find_region_columns(load_df, exclude=[DATETIME_COL, NATIONAL_COL, "parsed_date"])

temp_dt_series, TEMP_DATETIME_COL = find_datetime_column(temp_df)
temp_df["parsed_date"] = temp_dt_series
TEMP_COL = find_temperature_column(temp_df, exclude=[TEMP_DATETIME_COL, "parsed_date"])

print(f"\nDetected datetime column (load data): '{DATETIME_COL}'")
print(f"Detected national demand column: '{NATIONAL_COL}'")
print(f"Detected regional columns: {REGION_COLS}")
print(f"Detected datetime column (temp data): '{TEMP_DATETIME_COL}'")
print(f"Detected temperature column: '{TEMP_COL}'")

load_df = load_df.sort_values("parsed_date").reset_index(drop=True)
temp_df = temp_df.sort_values("parsed_date").reset_index(drop=True)

# ---------------------------------------------------------------------------
# Date range and record counts
# ---------------------------------------------------------------------------
load_start, load_end = load_df["parsed_date"].min(), load_df["parsed_date"].max()
temp_start, temp_end = temp_df["parsed_date"].min(), temp_df["parsed_date"].max()

n_unparsed_load = load_df["parsed_date"].isna().sum()
n_unparsed_temp = temp_df["parsed_date"].isna().sum()

print(f"Load data date range: {load_start} to {load_end}  ({len(load_df)} records, "
      f"{n_unparsed_load} unparseable timestamps)")
print(f"Temp data date range: {temp_start} to {temp_end}  ({len(temp_df)} records, "
      f"{n_unparsed_temp} unparseable timestamps)")

expected_hours = pd.date_range(load_start, load_end, freq="H")
missing_hours = expected_hours.difference(load_df["parsed_date"])
print(f"Expected hourly records in range: {len(expected_hours)} | "
      f"Missing hourly timestamps: {len(missing_hours)}")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
if "seaborn-v0_8-darkgrid" in plt.style.available:
    plt.style.use("seaborn-v0_8-darkgrid")

# National demand line plot
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(load_df["parsed_date"], load_df[NATIONAL_COL], color="#1f77b4", linewidth=0.6)
ax.set_title("National Electricity Demand Over Time")
ax.set_xlabel("Date")
ax.set_ylabel(f"Demand ({NATIONAL_COL})")
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIG_DIR / "raw_national_demand.png", dpi=150)
plt.close(fig)

# Regional demand stacked area plot
if REGION_COLS:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.stackplot(
        load_df["parsed_date"],
        [load_df[c].fillna(0) for c in REGION_COLS],
        labels=REGION_COLS,
        alpha=0.85,
    )
    ax.set_title("Regional Electricity Demand Over Time (Stacked)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand")
    ax.legend(loc="upper left", ncol=min(len(REGION_COLS), 4))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "raw_regional_demand.png", dpi=150)
    plt.close(fig)
else:
    print("No regional columns detected — skipping regional stacked plot. "
          "Set REGION_COLS manually if your file has per-region columns.")

# Temperature bar plot
fig, ax = plt.subplots(figsize=(14, 5))
ax.bar(temp_df["parsed_date"], temp_df[TEMP_COL], width=200, color="#d62728", alpha=0.8)
ax.set_title("Temperature Over Time")
ax.set_xlabel("Date")
ax.set_ylabel(f"Temperature ({TEMP_COL})")
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIG_DIR / "raw_temperature.png", dpi=150)
plt.close(fig)

# Combined overview figure
n_panels = 3 if REGION_COLS else 2
fig, axes = plt.subplots(n_panels, 1, figsize=(14, 4 * n_panels), sharex=False)

axes[0].plot(load_df["parsed_date"], load_df[NATIONAL_COL], color="#1f77b4", linewidth=0.6)
axes[0].set_title("National Electricity Demand")
axes[0].set_ylabel("Demand")

panel_idx = 1
if REGION_COLS:
    axes[panel_idx].stackplot(
        load_df["parsed_date"],
        [load_df[c].fillna(0) for c in REGION_COLS],
        labels=REGION_COLS,
        alpha=0.85,
    )
    axes[panel_idx].set_title("Regional Electricity Demand")
    axes[panel_idx].set_ylabel("Demand")
    axes[panel_idx].legend(loc="upper left", ncol=min(len(REGION_COLS), 4), fontsize=8)
    panel_idx += 1

axes[panel_idx].bar(temp_df["parsed_date"], temp_df[TEMP_COL], width=200, color="#d62728", alpha=0.8)
axes[panel_idx].set_title("Temperature")
axes[panel_idx].set_ylabel("Temperature")
axes[panel_idx].set_xlabel("Date")

fig.tight_layout()
fig.savefig(FIG_DIR / "raw_data_overview.png", dpi=150)
plt.close(fig)

print(f"Saved plots to: {FIG_DIR}")

# ---------------------------------------------------------------------------
# Save initial observations
# ---------------------------------------------------------------------------
observations = f"""\
Initial Observations
=====================

hourlyLoadDataIndia.xlsx
    Shape: {load_df.shape}
    Date range: {load_start} to {load_end}
    Missing hourly timestamps in range: {len(missing_hours)}
    Detected datetime column: {DATETIME_COL}
    Detected national demand column: {NATIONAL_COL}
    Detected regional columns: {REGION_COLS if REGION_COLS else "none detected"}
    Columns with missing values:
{load_missing[load_missing["missing_count"] > 0].to_string() if (load_missing["missing_count"] > 0).any() else "        none"}

monthly_temp.xlsx
    Shape: {temp_df.shape}
    Date range: {temp_start} to {temp_end}
    Detected datetime column: {TEMP_DATETIME_COL}
    Detected temperature column: {TEMP_COL}
    Columns with missing values:
{temp_missing[temp_missing["missing_count"] > 0].to_string() if (temp_missing["missing_count"] > 0).any() else "        none"}

Notes for cleaning step:
    - Confirm whether missing hourly timestamps above need forward-fill.
    - Confirm date-key granularity mismatch between hourly load data and
      temperature data before merging (temp will likely need to be
      upsampled/broadcast to hourly, or load resampled to match).
    - Review any extreme outliers visible in raw_national_demand.png.
"""

notes_path = NOTES_DIR / "observations.txt"
notes_path.write_text(observations)
print("\n" + observations)
print(f"Observations saved to: {notes_path}")