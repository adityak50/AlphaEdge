"""
Signal Heatmap page — all stocks colored by model signal score, grouped by sector.
"""
from __future__ import annotations

import dash
from dash import html, dcc, callback, Input, Output
import plotly.express as px
import pandas as pd
from alphaedge.config import DATA_DIR

dash.register_page(__name__, path="/", name="Signal Heatmap")


def layout():
    return html.Div([
        html.Div([
            html.H1("📊 Signal Heatmap"),
            html.P("Stocks colored by today's model signal score, grouped by sector"),
        ], className="page-header"),
        dcc.Graph(id="signal-heatmap", style={"height": "700px"}),
    ])


@callback(Output("signal-heatmap", "figure"), Input("signal-heatmap", "id"))
def update_heatmap(_):
    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        if "signal" not in df.columns:
            # Use target as proxy
            df["signal"] = df.get("target", 0)
        latest = df.sort_values("date").groupby("ticker").last().reset_index()
    except Exception:
        latest = pd.DataFrame({"ticker": ["N/A"], "sector": ["N/A"], "signal": [0]})

    fig = px.treemap(
        latest,
        path=["sector", "ticker"],
        values=latest["signal"].abs() + 0.01,
        color="signal",
        color_continuous_scale="RdYlGn",
        color_continuous_midpoint=0,
        title="Signal Heatmap by Sector",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font=dict(family="Inter", color="#e6edf3"),
        margin=dict(t=60, l=10, r=10, b=10),
    )
    return fig
