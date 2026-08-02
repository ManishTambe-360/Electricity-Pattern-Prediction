"""
dashboard/components/sidebar.py

Reusable filter/input widgets shared across pages, so every page's
region/model dropdowns look and behave the same way.
"""

import streamlit as st

REGIONS = ["National Hourly Demand", "Northen Region Hourly Demand", "Western Region Hourly Demand", "Eastern Region Hourly Demand", "Southern Region Hourly Demand", "North-Eastern Region Hourly Demand"]
MODELS = ["ARIMA", "SARIMA", "Prophet", "XGBoost", "LSTM", "GRU"]


def region_filter(key: str = "region_filter", default: str = "National Hourly Demand") -> str:
    return st.selectbox("Region", REGIONS, index=REGIONS.index(default), key=key)


def model_selector(key: str = "model_selector", default: str = "XGBoost") -> str:
    return st.selectbox("Model", MODELS, index=MODELS.index(default), key=key)


def mode_toggle(key: str = "mode_toggle") -> str:
    return st.radio("Mode", ["Historical (backtest)", "Future (forecast)"], key=key)