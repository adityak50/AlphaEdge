"""
Risk Monitor page — VIX overlay, sector concentration, portfolio volatility.
"""
from __future__ import annotations

import dash
from dash import html, dcc, callback, Input, Output
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from alphaedge.config import DATA_DIR

dash.register_page(__name__, path="/risk", name="Risk Monitor")


def layout():
    return html.Div([
        html.Div([
            html.H1("🛡️ Risk Monitor"),
            html.P("VIX overlay, sector concentration, and portfolio volatility analysis"),
        ], className="page-header"),
        html.Div([
            dcc.Graph(id="vix-overlay", style={"height": "400px"}),
        ], className="card"),
        html.Div([
            dcc.Graph(id="sector-concentration", style={"height": "400px"}),
        ], className="card"),
        html.Div([
            dcc.Graph(id="rolling-vol", style={"height": "350px"}),
        ], className="card"),
    ])


@callback(Output("vix-overlay", "figure"), Input("vix-overlay", "id"))
def update_vix(_):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    try:
        eq = pd.read_csv(DATA_DIR / "equity_curve.csv")
        fig.add_trace(go.Scatter(
            x=eq["date"], y=eq["equity_curve"],
            name="Portfolio", line=dict(color="#58a6ff", width=2),
        ), secondary_y=False)
    except Exception:
        pass

    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        vix_data = df[["date", "vix"]].drop_duplicates("date").sort_values("date")
        fig.add_trace(go.Scatter(
            x=vix_data["date"], y=vix_data["vix"],
            name="VIX", line=dict(color="#f85149", width=1.5),
            opacity=0.7,
        ), secondary_y=True)
    except Exception:
        pass

    fig.update_layout(
        title="Portfolio Value with VIX Overlay",
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
        hovermode="x unified",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    fig.update_yaxes(title_text="Portfolio Value ($)", secondary_y=False)
    fig.update_yaxes(title_text="VIX", secondary_y=True)
    return fig


@callback(Output("sector-concentration", "figure"), Input("sector-concentration", "id"))
def update_sectors(_):
    fig = go.Figure()
    try:
        holdings = pd.read_csv(DATA_DIR / "holdings_history.csv")
        sector_alloc = (
            holdings.groupby(["date", "sector"])["weight"]
            .sum()
            .reset_index()
        )
        for sector in sector_alloc["sector"].unique():
            s = sector_alloc[sector_alloc["sector"] == sector]
            fig.add_trace(go.Scatter(
                x=s["date"], y=s["weight"],
                mode="lines", name=sector,
                stackgroup="one",
            ))
    except Exception:
        pass

    fig.update_layout(
        title="Sector Concentration Over Time",
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
        yaxis_title="Weight",
        yaxis_tickformat=".0%",
        legend=dict(orientation="h", yanchor="bottom", y=-0.3),
    )
    return fig


@callback(Output("rolling-vol", "figure"), Input("rolling-vol", "id"))
def update_vol(_):
    fig = go.Figure()
    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        vol_data = (
            df.groupby("date")["rolling_vol_20d"]
            .mean()
            .reset_index()
            .sort_values("date")
        )
        fig.add_trace(go.Scatter(
            x=vol_data["date"], y=vol_data["rolling_vol_20d"],
            fill="tozeroy", name="Avg Rolling 20d Vol",
            line=dict(color="#d29922", width=1.5),
            fillcolor="rgba(210, 153, 34, 0.15)",
        ))
    except Exception:
        pass

    fig.update_layout(
        title="Average Portfolio Rolling 20-Day Volatility",
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
        yaxis_title="Annualized Volatility",
        yaxis_tickformat=".0%",
    )
    return fig
