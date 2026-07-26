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
FIG_DIR.mkdir(parents=True, exist_ok=True)

LOAD_FILE = RAW_DIR / "hourlyLoadDataIndia.xlsx"
TEMP_FILE = RAW_DIR / "monthly_temp.xlsx"

# Confirmed column names from your files
DATETIME_COL = "datetime"
NATIONAL_COL = "National Hourly Demand"
REGION_COLS = [
    "Northen Region Hourly Demand",
    "Western Region Hourly Demand",
    "Eastern Region Hourly Demand",
    "Southern Region Hourly Demand",
    "North-Eastern Region Hourly Demand",
]
YEAR_COL = "Year"
MONTH_COL = "Month"
MONTHLY_LOAD_COL = "Monthly_load"
MAX_TEMP_COL = "max_temp"

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

if "seaborn-v0_8-darkgrid" in plt.style.available:
    plt.style.use("seaborn-v0_8-darkgrid")

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
load_df = pd.read_excel(LOAD_FILE)
load_df.columns = [str(c).strip() for c in load_df.columns]
load_df[DATETIME_COL] = pd.to_datetime(load_df[DATETIME_COL])
load_df = load_df.sort_values(DATETIME_COL).reset_index(drop=True)

temp_df = pd.read_excel(TEMP_FILE)
temp_df.columns = [str(c).strip() for c in temp_df.columns]

# Derived time features
load_df["hour"] = load_df[DATETIME_COL].dt.hour
load_df["day_name"] = load_df[DATETIME_COL].dt.day_name()
load_df["month_name"] = load_df[DATETIME_COL].dt.strftime("%b")
load_df["year"] = load_df[DATETIME_COL].dt.year

# ---------------------------------------------------------------------------
# Average consumption by hour of day
# ---------------------------------------------------------------------------
hourly_avg = load_df.groupby("hour")[NATIONAL_COL].mean()

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(hourly_avg.index, hourly_avg.values, marker="o", color="#1f77b4")
ax.set_title("Average National Demand by Hour of Day")
ax.set_xlabel("Hour of Day")
ax.set_ylabel("Average Demand")
ax.set_xticks(range(0, 24))
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_hourly_pattern.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Average consumption by day of week
# ---------------------------------------------------------------------------
daily_avg = load_df.groupby("day_name")[NATIONAL_COL].mean().reindex(DAY_ORDER)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(daily_avg.index, daily_avg.values, color="#2ca02c")
ax.set_title("Average National Demand by Day of Week")
ax.set_xlabel("Day of Week")
ax.set_ylabel("Average Demand")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_daily_pattern.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Average consumption by month
# ---------------------------------------------------------------------------
monthly_avg = load_df.groupby("month_name")[NATIONAL_COL].mean().reindex(MONTH_ORDER)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(monthly_avg.index, monthly_avg.values, color="#ff7f0e")
ax.set_title("Average National Demand by Month")
ax.set_xlabel("Month")
ax.set_ylabel("Average Demand")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_monthly_pattern.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Average consumption by year
# ---------------------------------------------------------------------------
yearly_avg = load_df.groupby("year")[NATIONAL_COL].mean()

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(yearly_avg.index.astype(str), yearly_avg.values, color="#9467bd")
ax.set_title("Average National Demand by Year")
ax.set_xlabel("Year")
ax.set_ylabel("Average Demand")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_yearly_pattern.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Full consumption over time, with COVID dip (April 2020) highlighted
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(load_df[DATETIME_COL], load_df[NATIONAL_COL], color="#1f77b4", linewidth=0.5)
covid_start = pd.Timestamp("2020-04-01")
covid_end = pd.Timestamp("2020-04-30")
ax.axvspan(covid_start, covid_end, color="red", alpha=0.25, label="COVID dip (Apr 2020)")
ax.set_title("National Demand Over Time — COVID Dip Highlighted")
ax.set_xlabel("Date")
ax.set_ylabel("Demand")
ax.legend(loc="upper left")
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_covid_dip.png", dpi=150)
plt.close(fig)

# Full consumption overview (no highlight) — matches folder-structure doc naming
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(load_df[DATETIME_COL], load_df[NATIONAL_COL], color="#1f77b4", linewidth=0.5)
ax.set_title("National Demand — Full Time Period")
ax.set_xlabel("Date")
ax.set_ylabel("Demand")
ax.xaxis.set_major_locator(mdates.AutoDateLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_consumption_overtime.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Temperature vs load — monthly aggregation and merge
# (load data is hourly, temp data is monthly, so aggregate load to monthly)
# ---------------------------------------------------------------------------
load_df["month_num"] = load_df[DATETIME_COL].dt.month
monthly_load_agg = (
    load_df.groupby(["year", "month_num"])[NATIONAL_COL]
    .mean()
    .reset_index()
    .rename(columns={"year": YEAR_COL, "month_num": "month_num", NATIONAL_COL: "avg_national_demand"})
)

temp_df["month_num"] = temp_df[MONTH_COL].apply(lambda m: MONTH_ORDER.index(m) + 1)
merged_monthly = pd.merge(
    monthly_load_agg,
    temp_df,
    left_on=[YEAR_COL, "month_num"],
    right_on=[YEAR_COL, "month_num"],
    how="inner",
)

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(merged_monthly[MAX_TEMP_COL], merged_monthly["avg_national_demand"],
           color="#d62728", alpha=0.7)
ax.set_title("Temperature vs Average Monthly National Demand")
ax.set_xlabel(f"Max Temperature ({MAX_TEMP_COL})")
ax.set_ylabel("Average National Demand")
fig.tight_layout()
fig.savefig(FIG_DIR / "eda_temperature_correlation.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# Correlation heatmap
# Regional loads (hourly-level) + monthly load/temp joined at monthly level
# ---------------------------------------------------------------------------
region_corr_cols = [NATIONAL_COL] + REGION_COLS
region_corr = load_df[region_corr_cols].corr()

monthly_corr_cols = ["avg_national_demand", MONTHLY_LOAD_COL, MAX_TEMP_COL]
monthly_corr = merged_monthly[monthly_corr_cols].corr()


def plot_corr_heatmap(corr_df: pd.DataFrame, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(0.9 * len(corr_df.columns) + 3, 0.9 * len(corr_df.columns) + 2))
    im = ax.imshow(corr_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_df.columns)))
    ax.set_yticks(range(len(corr_df.columns)))
    ax.set_xticklabels(corr_df.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr_df.columns)
    for i in range(len(corr_df.columns)):
        for j in range(len(corr_df.columns)):
            ax.text(j, i, f"{corr_df.values[i, j]:.2f}", ha="center", va="center",
                     color="black", fontsize=9)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / filename, dpi=150)
    plt.close(fig)


plot_corr_heatmap(region_corr, "Regional Demand Correlation (Hourly)", "eda_correlation_heatmap.png")
plot_corr_heatmap(monthly_corr, "Monthly Demand vs Temperature Correlation", "eda_temp_load_correlation_heatmap.png")

print(f"Saved EDA plots to: {FIG_DIR}")