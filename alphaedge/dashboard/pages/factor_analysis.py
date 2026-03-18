"""
Factor Analysis page — SHAP-driven feature importance.
"""
from __future__ import annotations

import dash
from dash import html, dcc, callback, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from alphaedge.config import DATA_DIR

dash.register_page(__name__, path="/factors", name="Factor Analysis")


def layout():
    return html.Div([
        html.Div([
            html.H1("🔬 Factor Analysis"),
            html.P("Feature importance and which signals are driving alpha"),
        ], className="page-header"),
        html.Div([
            dcc.Graph(id="feature-importance", style={"height": "500px"}),
        ], className="card"),
        html.Div([
            dcc.Graph(id="feature-correlation", style={"height": "500px"}),
        ], className="card"),
    ])


@callback(Output("feature-importance", "figure"), Input("feature-importance", "id"))
def update_importance(_):
    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [c for c in numeric_cols if c not in
                       ("target", "fwd_return_20d", "stock_id", "price_id")]
        # Compute correlation with target as proxy for importance
        importance = df[feature_cols].corrwith(df["target"]).abs().sort_values(ascending=True)
        importance = importance.tail(20)
    except Exception:
        importance = pd.Series({"N/A": 0})

    fig = px.bar(
        x=importance.values,
        y=importance.index,
        orientation="h",
        title="Top 20 Features by |Correlation with Target|",
        labels={"x": "Absolute Correlation", "y": "Feature"},
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
    )
    fig.update_traces(marker_color="#58a6ff")
    return fig


@callback(Output("feature-correlation", "figure"), Input("feature-correlation", "id"))
def update_correlation(_):
    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        key_features = [c for c in ["rsi_14", "macd_line", "bb_width", "momentum_20d",
                        "volume_zscore", "pe_ratio", "vix", "yield_curve_spread",
                        "sentiment_proxy", "target"] if c in numeric_cols]
        corr = df[key_features].corr()
    except Exception:
        corr = pd.DataFrame()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Matrix",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
    )
    return fig
