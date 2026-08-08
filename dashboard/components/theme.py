"""
dashboard/components/theme.py

Design identity: "control room / energy meter" — a night-shift grid
operator's dashboard, not a generic SaaS analytics template.
"""

import streamlit as st

BG = "#0A0E14"
SURFACE = "#12181F"
BORDER = "#1F2933"
ACCENT = "#F5A623"        # amber — predicted / primary
DATA_CYAN = "#22D3EE"     # actual / live values
ANOMALY_COLOR = "#EF4444"
SUCCESS_COLOR = "#22C55E"
TEXT = "#E8EDF2"
MUTED = "#7C8798"

# Back-compat aliases (used by charts.py)
PREDICTED_COLOR = ACCENT
ACTUAL_COLOR = DATA_CYAN


def inject_css():
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=JetBrains+Mono:wght@400;600&display=swap');

        .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1200px; }}

        h1, h2, h3, .eyebrow-title {{
            font-family: 'Space Grotesk', sans-serif !important;
            letter-spacing: -0.01em;
        }}
        h1 {{ font-weight: 700 !important; }}
        h2, h3 {{ font-weight: 500 !important; }}

        .eyebrow {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: {ACCENT};
            margin-bottom: 2px;
        }}
        .page-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2rem;
            font-weight: 700;
            color: {TEXT};
            line-height: 1.15;
        }}
        .page-subtitle {{
            color: {MUTED};
            font-size: 0.92rem;
            margin-top: 4px;
            font-family: 'JetBrains Mono', monospace;
        }}

        [data-testid="stMetric"] {{
            background: {SURFACE};
            border: 1px solid {BORDER};
            border-left: 3px solid {ACCENT};
            border-radius: 6px;
            padding: 14px 18px;
        }}
        [data-testid="stMetricValue"] {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 1.5rem !important;
            color: {TEXT} !important;
        }}
        [data-testid="stMetricLabel"] {{
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.68rem !important;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: {MUTED} !important;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 8px !important;
            border-color: {BORDER} !important;
            background: {SURFACE};
        }}

        .stButton > button {{
            font-family: 'JetBrains Mono', monospace;
            letter-spacing: 0.04em;
            border-radius: 6px;
            border: 1px solid {ACCENT};
        }}
        .stButton > button[kind="primary"] {{
            background: {ACCENT};
            color: #14100A;
            font-weight: 600;
        }}
        .stButton > button[kind="primary"]:hover {{
            background: #FFB84D;
            border-color: #FFB84D;
        }}

        [data-testid="stSidebar"] {{
            background: {SURFACE};
            border-right: 1px solid {BORDER};
        }}
        [data-testid="stSidebar"] * {{
            font-family: 'JetBrains Mono', monospace;
        }}

        [data-testid="stDataFrame"] {{ font-family: 'JetBrains Mono', monospace; }}

        .subtle-caption {{ color: {MUTED}; font-size: 0.85rem; font-family: 'JetBrains Mono', monospace; }}

        .pulse-divider {{
            height: 2px;
            margin: 22px 0 26px 0;
            background: linear-gradient(90deg, {ACCENT} 0%, {DATA_CYAN} 50%, transparent 100%);
            opacity: 0.6;
            border-radius: 2px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(icon: str, title: str, subtitle: str = "", eyebrow: str = "MODULE"):
    st.markdown(
        f"""
        <div class="eyebrow">{eyebrow}</div>
        <div class="page-title">{icon} {title}</div>
        {f'<div class="page-subtitle">{subtitle}</div>' if subtitle else ''}
        <div class="pulse-divider"></div>
        """,
        unsafe_allow_html=True,
    )