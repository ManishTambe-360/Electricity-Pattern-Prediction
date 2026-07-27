"""
dashboard/components/charts.py

Reusable Plotly chart builders. Pages call these and just st.plotly_chart()
the result — no chart-building logic should live in the pages themselves.
"""

import plotly.express as px
import plotly.graph_objects as go


def full_history_line_chart(df, y_col: str, title: str = "Full Historical Consumption"):
    fig = px.line(df, x=df.index, y=y_col, title=title)
    fig.update_layout(xaxis_title="Date", yaxis_title=f"{y_col} demand", hovermode="x unified")
    return fig


def avg_by_group_bar_chart(series, title: str, x_title: str):
    fig = px.bar(x=series.index, y=series.values, title=title)
    fig.update_layout(xaxis_title=x_title, yaxis_title="Average demand")
    return fig


def actual_vs_predicted_chart(df, title: str = "Actual vs. Predicted"):
    """df needs a 'datetime' column, a 'predicted' column, and optionally 'actual'."""
    fig = go.Figure()
    if "actual" in df.columns and df["actual"].notna().any():
        fig.add_trace(go.Scatter(x=df["datetime"], y=df["actual"], name="Actual",
                                  mode="lines", line=dict(color="steelblue")))
    fig.add_trace(go.Scatter(x=df["datetime"], y=df["predicted"], name="Predicted",
                              mode="lines", line=dict(color="orange", dash="dash")))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Demand", hovermode="x unified")
    return fig


def anomaly_chart(daily_df, value_col: str, title: str = "Demand with Anomalies Highlighted"):
    """daily_df needs value_col and a boolean 'is_anomaly' column."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily_df.index, y=daily_df[value_col], name="Daily avg demand",
        mode="lines", line=dict(color="steelblue", width=1),
    ))
    anomalies = daily_df[daily_df["is_anomaly"]]
    fig.add_trace(go.Scatter(
        x=anomalies.index, y=anomalies[value_col], name="Anomaly",
        mode="markers", marker=dict(color="red", size=7, symbol="circle"),
    ))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Demand", hovermode="x unified")
    return fig


def anomaly_score_chart(daily_df, title: str = "Anomaly Score Over Time"):
    fig = px.line(daily_df, x=daily_df.index, y="anomaly_score", title=title)
    fig.add_hline(y=0, line_dash="dot", line_color="gray")
    fig.update_layout(xaxis_title="Date", yaxis_title="Anomaly score (std devs from normal)")
    return fig