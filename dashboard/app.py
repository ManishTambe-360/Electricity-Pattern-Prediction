"""
dashboard/app.py

Main entry point. Run with:
    streamlit run dashboard/app.py

Streamlit auto-detects every file in dashboard/pages/ and adds it to the
sidebar nav (numeric prefix controls order). This file is just the landing
page — no real logic here, per the Phase 12 golden rule.
"""

import streamlit as st

st.set_page_config(
    page_title="Electricity Pattern Prediction",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Electricity Pattern Prediction")

st.markdown(
    """
Welcome! This dashboard covers hourly electricity demand across India
(Jan 2019 – Apr 2024), using five forecasting models trained in Phases 5–10.

**Use the sidebar to navigate:**
- **Overview** — explore the historical dataset and demand patterns
- **Predict** — the core feature: pick a model, pick a date range or
  future horizon, and see a forecast
- **Model Insights** — compare all 5 models' accuracy and see why
  XGBoost/LSTM/GRU beat ARIMA/SARIMA/Prophet on short horizons (and why
  that's not the whole story for long horizons)
- **Anomaly Detection** — see flagged unusual demand days (like the
  April 2020 COVID dip)

---
⚠️ **A note on Predict's Region dropdown:** the currently trained models
only predict **National** demand. Selecting a regional option there will
show a message rather than a (wrong) number — see the Phase 12 handoff
doc's "Open Decisions" for what extending that would take.
"""
)