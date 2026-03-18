"""
AlphaEdge Dashboard — Multi-page Plotly Dash application.

Pages:
1. Signal Heatmap — stocks colored by signal score, grouped by sector
2. Factor Analysis — feature importance and correlation analysis
3. Portfolio — equity curve, Sharpe, drawdown
4. Risk Monitor — VIX overlay, sector concentration, volatility
"""
from __future__ import annotations

import dash
from dash import html, dcc
import dash_bootstrap_components as dbc

from alphaedge.config import DASH_HOST, DASH_PORT, DASH_DEBUG


def create_app() -> dash.Dash:
    """Create and configure the Dash application."""
    app = dash.Dash(
        __name__,
        use_pages=True,
        external_stylesheets=[dbc.themes.DARKLY],
        suppress_callback_exceptions=True,
        title="AlphaEdge | Alpha Generation & Risk Platform",
        meta_tags=[
            {"name": "viewport", "content": "width=device-width, initial-scale=1"},
            {"name": "description", "content": "Multi-Factor Stock Alpha Generation & Risk Platform"},
        ],
    )

    app.layout = html.Div([
        # ── Navigation ───────────────────────────────────────────────────
        html.Nav([
            html.Span("⚡ AlphaEdge", className="brand"),
            html.Div([
                dcc.Link("Signal Heatmap", href="/", className="nav-link"),
                dcc.Link("Factor Analysis", href="/factors", className="nav-link"),
                dcc.Link("Portfolio", href="/portfolio", className="nav-link"),
                dcc.Link("Risk Monitor", href="/risk", className="nav-link"),
            ], className="nav-links"),
        ], className="navbar"),

        # ── Page content ─────────────────────────────────────────────────
        html.Div(
            dash.page_container,
            className="main-container",
        ),
    ])

    return app


def main() -> None:
    """CLI entry point."""
    app = create_app()
    app.run(host=DASH_HOST, port=DASH_PORT, debug=DASH_DEBUG)


if __name__ == "__main__":
    main()
