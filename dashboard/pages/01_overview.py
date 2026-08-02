"""
dashboard/pages/01_overview.py

Page 1 — Overview. Orients the user in the dataset before they touch
predictions. Read-only display, no predictions — per spec, this page
should load once and cache the data (st.cache_data).
"""

import sys
import os
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src import load_data
from dashboard.components import charts

st.set_page_config(page_title="Overview", page_icon="📊", layout="wide")
st.title("📊 Overview")


@st.cache_data
def get_data():
    return load_data.load_clean_data()


try:
    df = get_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

available_regions = load_data.get_available_regions(df)
region = st.selectbox("Region", available_regions, index=available_regions.index(load_data.TARGET_COL)
                       if load_data.TARGET_COL in available_regions else 0)

# ---------------------------------------------------------------------------
# Key stats as number cards
# ---------------------------------------------------------------------------
series = df[region]
peak_value = series.max()
peak_date = series.idxmax()
avg_value = series.mean()
daily_totals = series.resample("D").sum()
highest_day = daily_totals.idxmax()

col1, col2, col3 = st.columns(3)
col1.metric("Peak load", f"{peak_value:,.0f}", help=f"on {peak_date}")
col2.metric("Average load", f"{avg_value:,.0f}")
col3.metric("Highest single day", str(highest_day.date()), help=f"total: {daily_totals.max():,.0f}")

st.divider()

# ---------------------------------------------------------------------------
# Full historical chart
# ---------------------------------------------------------------------------
st.subheader("Full Historical Consumption")
st.plotly_chart(
    charts.full_history_line_chart(df, region, title=f"{region} Demand — Full History"),
    use_container_width=True,
)

st.divider()

# ---------------------------------------------------------------------------
# Three small pattern charts
# ---------------------------------------------------------------------------
st.subheader("Demand Patterns")
c1, c2, c3 = st.columns(3)

with c1:
    by_hour = df.groupby(df.index.hour)[region].mean()
    st.plotly_chart(
        charts.avg_by_group_bar_chart(by_hour, "Average by Hour of Day", "Hour"),
        use_container_width=True,
    )

with c2:
    dow_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = df.groupby(df.index.dayofweek)[region].mean()
    by_day.index = [dow_labels[i] for i in by_day.index]
    st.plotly_chart(
        charts.avg_by_group_bar_chart(by_day, "Average by Day of Week", "Day"),
        use_container_width=True,
    )

with c3:
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    by_month = df.groupby(df.index.month)[region].mean()
    by_month.index = [month_labels[i - 1] for i in by_month.index]
    st.plotly_chart(
        charts.avg_by_group_bar_chart(by_month, "Average by Month", "Month"),
        use_container_width=True,
    )