"""
dashboard/components/charts.py

Reusable Plotly chart builders, matching the "control room" identity in
dashboard/components/theme.py — amber for predictions, cyan for actual/live
values, red only for anomalies.
"""

import plotly.express as px
import plotly.graph_objects as go
from dashboard.components import theme

_FONT = "JetBrains Mono, monospace"

_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family=_FONT, size=12, color=theme.TEXT),
    title_font=dict(family="Space Grotesk, sans-serif", size=16, color=theme.TEXT),
    margin=dict(t=48, l=10, r=10, b=10),
    legend=dict(font=dict(family=_FONT, size=11)),
)


def full_history_line_chart(df, y_col: str, title: str = "Full Historical Consumption"):
    fig = px.line(df, x=df.index, y=y_col, title=title)
    fig.update_traces(line=dict(color=theme.DATA_CYAN, width=1.3))
    fig.update_layout(xaxis_title="Date", yaxis_title=f"{y_col}", hovermode="x unified", **_LAYOUT)
    return fig


def avg_by_group_bar_chart(series, title: str, x_title: str):
    fig = px.bar(x=series.index, y=series.values, title=title)
    fig.update_traces(marker_color=theme.ACCENT)
    fig.update_layout(xaxis_title=x_title, yaxis_title="Average demand", **_LAYOUT)
    return fig


def actual_vs_predicted_chart(df, title: str = "Actual vs. Predicted"):
    """df needs a 'datetime' column, a 'predicted' column, and optionally 'actual'."""
    fig = go.Figure()
    if "actual" in df.columns and df["actual"].notna().any():
        fig.add_trace(go.Scatter(x=df["datetime"], y=df["actual"], name="Actual",
                                  mode="lines", line=dict(color=theme.DATA_CYAN, width=1.6)))
    fig.add_trace(go.Scatter(x=df["datetime"], y=df["predicted"], name="Predicted",
                              mode="lines", line=dict(color=theme.ACCENT, width=2, dash="dash")))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Demand", hovermode="x unified", **_LAYOUT)
    return fig


def anomaly_chart(daily_df, value_col: str, title: str = "Demand with Anomalies Highlighted"):
    """daily_df needs value_col and a boolean 'is_anomaly' column."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily_df.index, y=daily_df[value_col], name="Daily avg demand",
        mode="lines", line=dict(color=theme.DATA_CYAN, width=1),
    ))
    anomalies = daily_df[daily_df["is_anomaly"]]
    fig.add_trace(go.Scatter(
        x=anomalies.index, y=anomalies[value_col], name="Anomaly",
        mode="markers", marker=dict(color=theme.ANOMALY_COLOR, size=8, symbol="circle",
                                     line=dict(color=theme.BG, width=1)),
    ))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Demand", hovermode="x unified", **_LAYOUT)
    return fig


def anomaly_score_chart(daily_df, title: str = "Anomaly Score Over Time"):
    fig = px.line(daily_df, x=daily_df.index, y="anomaly_score", title=title)
    fig.update_traces(line=dict(color=theme.ANOMALY_COLOR, width=1.2))
    fig.add_hline(y=0, line_dash="dot", line_color=theme.MUTED)
    fig.update_layout(xaxis_title="Date", yaxis_title="Anomaly score (std devs from normal)", **_LAYOUT)
    return fig