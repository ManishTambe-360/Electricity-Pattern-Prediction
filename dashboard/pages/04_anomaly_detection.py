"""
dashboard/pages/04_anomaly_detection.py

Page 4 — Anomaly Detection. Uses the new src/anomaly.py module (day-of-year
deviation method, per the design spec's suggested approach).
"""

import sys
import os
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src import load_data, anomaly
from dashboard.components import charts, sidebar

st.set_page_config(page_title="Anomaly Detection", page_icon="🚨", layout="wide")
st.title("🚨 Anomaly Detection")

st.caption(
    "Method: each day is compared to the historical average for that same "
    "calendar day-of-year across all other years. Flagged if it deviates "
    "more than N standard deviations from that baseline — this is an "
    "explainable rule, not a black-box model."
)

region = sidebar.region_filter(key="anomaly_region")
n_std = st.slider("Sensitivity (standard deviations)", min_value=1.0, max_value=5.0, value=3.0, step=0.5,
                   help="Lower = flags more days as anomalous. Higher = only the most extreme days.")


@st.cache_data
def get_data():
    return load_data.load_clean_data()


try:
    df = get_data()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

if region not in df.columns:
    st.error(f"'{region}' column not found in clean_data.csv.")
    st.stop()

daily = anomaly.detect_anomalies(df, value_col=region, n_std=n_std)

st.subheader("Demand with Anomalies Highlighted")
st.plotly_chart(charts.anomaly_chart(daily, region), use_container_width=True)

st.caption(
    "Known events to look for: the COVID dip (April 2020) should appear as a "
    "cluster of red points below the line; heatwave spikes and festival "
    "surges should appear as red points above it."
)

st.subheader("Anomaly Score Over Time")
st.plotly_chart(charts.anomaly_score_chart(daily), use_container_width=True)

st.subheader("Flagged Dates")
flagged = anomaly.get_flagged_dates(daily)
if flagged.empty:
    st.info("No anomalies flagged at this sensitivity level. Try lowering the slider.")
else:
    st.dataframe(flagged, use_container_width=True)