"""
dashboard/app.py

Landing page — designed as a control-room status board. The hero pulls
real numbers from the dataset itself, so it reads like a live status
panel rather than a generic product landing page.
"""

import sys
import os
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dashboard.components import theme
from src import load_data

st.set_page_config(page_title="Electricity Pattern Prediction", page_icon="⚡", layout="wide")
theme.inject_css()

stats = None
try:
    df = load_data.load_clean_data()
    series = df[load_data.TARGET_COL]
    stats = {
        "last_date": df.index.max().strftime("%d %b %Y"),
        "records": f"{len(df):,}",
        "peak": f"{series.max():,.0f}",
        "avg": f"{series.mean():,.0f}",
    }
except Exception:
    pass

st.markdown(
    f"""
    <div class="eyebrow">GRID STATUS · INDIA · NATIONAL DEMAND</div>
    <div style="font-family:'Space Grotesk',sans-serif; font-size:2.6rem; font-weight:700;
                letter-spacing:-0.02em; line-height:1.1; margin-top:4px;">
        ⚡ Electricity Pattern Prediction
    </div>
    <div style="color:{theme.MUTED}; font-family:'JetBrains Mono',monospace; font-size:0.95rem; margin-top:8px;">
        Hourly demand, 2019–2024 · 6 forecasting models · National + 5 regions
    </div>
    <div class="pulse-divider"></div>
    """,
    unsafe_allow_html=True,
)

if stats:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Last known reading", stats["last_date"])
    m2.metric("Hourly records", stats["records"])
    m3.metric("Peak demand", stats["peak"])
    m4.metric("Average demand", stats["avg"])
    st.write("")

modules = [
    ("📊", "OVERVIEW", "Historical demand patterns by hour, day, month, and region."),
    ("🔮", "PREDICT", "Backtest history or forecast ahead — pick a model and a region."),
    ("📈", "MODEL INSIGHTS", "Accuracy and trade-offs across all 6 trained models."),
    ("🚨", "ANOMALY DETECTION", "Flags unusual demand days, like the 2020 COVID dip."),
]

cols = st.columns(4)
for col, (icon, name, desc) in zip(cols, modules):
    with col:
        st.markdown(
            f"""
            <div style="background:{theme.SURFACE}; border:1px solid {theme.BORDER};
                        border-top:3px solid {theme.ACCENT}; border-radius:8px;
                        padding:18px; height:158px;">
                <div style="font-size:1.5rem;">{icon}</div>
                <div style="font-family:'JetBrains Mono',monospace; font-weight:600; font-size:0.78rem;
                            letter-spacing:0.06em; color:{theme.TEXT}; margin-top:10px;">{name}</div>
                <div style="color:{theme.MUTED}; font-size:0.82rem; margin-top:6px; line-height:1.4;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.info(
    "Future forecasts always carry a disclaimer — they continue from the dataset's "
    "last known reading, not from today's real date.",
    icon="ℹ️",
)