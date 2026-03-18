"""
Backtested Portfolio page — equity curve vs benchmark, Sharpe, drawdown.
"""
from __future__ import annotations

import json

import dash
from dash import html, dcc, callback, Input, Output
import plotly.graph_objects as go
import pandas as pd
from alphaedge.config import DATA_DIR

dash.register_page(__name__, path="/portfolio", name="Portfolio")


def layout():
    return html.Div([
        html.Div([
            html.H1("💼 Backtested Portfolio"),
            html.P("Equity curve vs benchmark, Sharpe ratio, and drawdown analysis"),
        ], className="page-header"),
        html.Div(id="metrics-row", className="metrics-grid"),
        html.Div([
            dcc.Graph(id="equity-curve", style={"height": "450px"}),
        ], className="card"),
        html.Div([
            dcc.Graph(id="drawdown-chart", style={"height": "300px"}),
        ], className="card"),
    ])


@callback(Output("metrics-row", "children"), Input("equity-curve", "id"))
def update_metrics(_):
    try:
        with open(DATA_DIR / "backtest_metrics.json") as f:
            metrics = json.load(f)
    except Exception:
        metrics = {}

    cards = []
    metric_defs = [
        ("Sharpe Ratio", "sharpe_ratio", ".2f", "neutral"),
        ("Annual Return", "annualized_return", ".1%", "positive"),
        ("Max Drawdown", "max_drawdown", ".1%", "negative"),
        ("Total Return", "total_return", ".1%", "positive"),
        ("Annual Vol", "annualized_volatility", ".1%", "neutral"),
        ("Calmar Ratio", "calmar_ratio", ".2f", "neutral"),
    ]
    for label, key, fmt, css in metric_defs:
        val = metrics.get(key, 0)
        cards.append(html.Div([
            html.Div(format(val, fmt), className=f"metric-value {css}"),
            html.Div(label, className="metric-label"),
        ], className="metric-card"))
    return cards


@callback(Output("equity-curve", "figure"), Input("equity-curve", "id"))
def update_equity(_):
    fig = go.Figure()
    try:
        eq = pd.read_csv(DATA_DIR / "equity_curve.csv")
        fig.add_trace(go.Scatter(
            x=eq["date"], y=eq["equity_curve"],
            name="Portfolio", line=dict(color="#58a6ff", width=2),
        ))
    except Exception:
        pass
    try:
        bm = pd.read_csv(DATA_DIR / "benchmark_curve.csv")
        fig.add_trace(go.Scatter(
            x=bm["date"], y=bm["bench_curve"],
            name="Benchmark", line=dict(color="#8b949e", width=1.5, dash="dot"),
        ))
    except Exception:
        pass

    fig.update_layout(
        title="Portfolio vs Benchmark Equity Curve",
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
        xaxis_title="Date",
        yaxis_title="Portfolio Value ($)",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        hovermode="x unified",
    )
    return fig


@callback(Output("drawdown-chart", "figure"), Input("drawdown-chart", "id"))
def update_drawdown(_):
    fig = go.Figure()
    try:
        eq = pd.read_csv(DATA_DIR / "equity_curve.csv")
        peak = eq["equity_curve"].cummax()
        dd = (eq["equity_curve"] - peak) / peak
        fig.add_trace(go.Scatter(
            x=eq["date"], y=dd,
            fill="tozeroy", name="Drawdown",
            line=dict(color="#f85149", width=1),
            fillcolor="rgba(248, 81, 73, 0.2)",
        ))
    except Exception:
        pass

    fig.update_layout(
        title="Portfolio Drawdown",
        template="plotly_dark",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#161b22",
        font=dict(family="Inter", color="#e6edf3"),
        xaxis_title="Date",
        yaxis_title="Drawdown",
        yaxis_tickformat=".0%",
    )
    return fig
