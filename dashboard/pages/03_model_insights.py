"""
dashboard/pages/03_model_insights.py
"""

import sys
import os
import glob
import pandas as pd
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(PROJECT_ROOT)
from dashboard.components import theme

FIGURES_DIR = os.path.join(PROJECT_ROOT, "results", "figures")
METRICS_DIR = os.path.join(PROJECT_ROOT, "results", "metrics")

st.set_page_config(page_title="Model Insights", page_icon="📈", layout="wide")
theme.inject_css()
theme.page_header("📈", "Model Insights", "Compare accuracy across all trained models", eyebrow="DIAGNOSTICS")

st.subheader("Model Comparison")
results_path = os.path.join(METRICS_DIR, "all_models_results.csv")
if os.path.exists(results_path):
    results_df = pd.read_csv(results_path)
    st.dataframe(results_df, use_container_width=True)
else:
    st.warning(f"Could not find {results_path}. Run Phase 10 first.")

st.write("")
st.subheader("XGBoost Feature Importance")
fi_path = os.path.join(FIGURES_DIR, "xgboost_feature_importance.png")
if os.path.exists(fi_path):
    st.image(fi_path, use_container_width=True)
else:
    st.caption("xgboost_feature_importance.png not found in results/figures/.")

st.write("")
st.subheader("LSTM / GRU Training Loss")
c1, c2 = st.columns(2)
with c1:
    lstm_path = os.path.join(FIGURES_DIR, "lstm_training_loss.png")
    if os.path.exists(lstm_path):
        st.image(lstm_path, caption="LSTM", use_container_width=True)
    else:
        st.caption("lstm_training_loss.png not found.")
with c2:
    gru_path = os.path.join(FIGURES_DIR, "gru_training_loss.png")
    if os.path.exists(gru_path):
        st.image(gru_path, caption="GRU", use_container_width=True)
    else:
        st.caption("gru_training_loss.png not found.")

st.write("")
st.subheader("ARIMA — ACF/PACF & Yearly Forecasts")
st.caption("ARIMA doesn't support live backtesting (6 separate yearly models) — this is where its results live instead.")

acf_path = os.path.join(FIGURES_DIR, "arima_acf_pacf.png")
if os.path.exists(acf_path):
    st.image(acf_path, use_container_width=True)
else:
    st.caption("arima_acf_pacf.png not found.")

yearly_charts = sorted(glob.glob(os.path.join(FIGURES_DIR, "arima_forecast_*.png")))
if yearly_charts:
    tabs = st.tabs([os.path.basename(p).replace("arima_forecast_", "").replace(".png", "")
                     for p in yearly_charts])
    for tab, path in zip(tabs, yearly_charts):
        with tab:
            st.image(path, use_container_width=True)
else:
    st.caption("No arima_forecast_*.png charts found in results/figures/.")

st.write("")
st.subheader("Recommendation")
conclusion_path = os.path.join(METRICS_DIR, "phase10_conclusion.txt")
if os.path.exists(conclusion_path):
    with open(conclusion_path, "r") as f:
        st.markdown(f.read())
else:
    st.caption(f"{conclusion_path} not found — write your Phase 10 conclusion there to have it appear here.")