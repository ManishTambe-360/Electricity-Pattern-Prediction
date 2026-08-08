"""
dashboard/pages/02_predict.py
"""

import sys
import os
from datetime import date
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src import predict, load_data
from dashboard.components import charts, sidebar, theme

st.set_page_config(page_title="Predict", page_icon="🔮", layout="wide")
theme.inject_css()
theme.page_header("🔮", "Predict", "Pick a model, pick a region, backtest history or forecast ahead", eyebrow="FORECAST ENGINE")

with st.container(border=True):
    col_a, col_b = st.columns(2)
    with col_a:
        model_name = sidebar.model_selector()
    with col_b:
        region = sidebar.region_filter()

    mode = sidebar.mode_toggle()

    if mode == "Historical (backtest)":
        st.caption("Dataset covers 2019-01-01 to 2024-04-30.")
        d1, d2 = st.columns(2)
        with d1:
            start_date = st.date_input("Start date", value=date(2024, 1, 1),
                                        min_value=date(2019, 1, 1), max_value=date(2024, 4, 30))
        with d2:
            end_date = st.date_input("End date", value=date(2024, 1, 7),
                                      min_value=date(2019, 1, 1), max_value=date(2024, 4, 30))
        horizon_hours = None
    else:
        horizon_value = st.number_input("Hours ahead", min_value=1, max_value=720, value=48, step=1)
        horizon_hours = int(horizon_value)

    check_horizon = horizon_hours if mode != "Historical (backtest)" else 24
    guardrail = predict.check_guardrail(model_name, check_horizon)
    if not guardrail["ok"]:
        st.warning(guardrail["message"])

    run = st.button("Run prediction", type="primary", use_container_width=True)

st.write("")

if run:
    if model_name == "ARIMA":
        st.info(
            "ARIMA doesn't support live prediction — it was trained as 6 separate "
            "yearly models. See the Model Insights page for its static forecast charts."
        )
    else:
        with st.spinner(f"Running {model_name}..."):
            try:
                if mode == "Historical (backtest)":
                    result = predict.predict_historical(model_name, start_date, end_date, region=region)
                    df_result = result["df"]
                    st.plotly_chart(charts.actual_vs_predicted_chart(df_result), use_container_width=True)

                    m1, m2, m3 = st.columns(3)
                    m1.metric("RMSE", result["metrics"]["RMSE"])
                    m2.metric("MAE", result["metrics"]["MAE"])
                    m3.metric("MAPE", f"{result['metrics']['MAPE']}%")

                else:
                    result = predict.predict_future(model_name, horizon_hours, region=region)
                    df_result = result["df"]
                    st.warning(result["disclaimer"], icon="⚠️")
                    st.plotly_chart(charts.actual_vs_predicted_chart(df_result), use_container_width=True)

                st.download_button(
                    "⬇ Export predictions as CSV",
                    data=df_result.to_csv(index=False),
                    file_name=f"{model_name}_{region}_predictions.csv",
                    mime="text/csv",
                )

            except NotImplementedError as e:
                st.error(str(e))
            except FileNotFoundError as e:
                st.error(str(e))