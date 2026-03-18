"""
CSV export module for Tableau Public integration.

Generates four clean CSV files, one per dashboard page, with
human-readable column names ready for external BI tools.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphaedge.config import DATA_DIR, EXPORTS_DIR
from alphaedge.logger import get_logger

log = get_logger(__name__)


def export_all() -> list[str]:
    """
    Export all four dashboard CSVs to the ``exports/`` directory.

    Returns
    -------
    list[str]
        Paths to the exported files.
    """
    log.info("Exporting dashboard CSVs to %s …", EXPORTS_DIR)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    paths = []
    paths.append(_export_signal_heatmap())
    paths.append(_export_factor_analysis())
    paths.append(_export_portfolio_performance())
    paths.append(_export_risk_monitor())

    log.info("Exported %d CSV files", len(paths))
    return paths


def _export_signal_heatmap() -> str:
    """Export signal heatmap data."""
    path = EXPORTS_DIR / "signal_heatmap.csv"
    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        if "signal" not in df.columns:
            df["signal"] = df.get("target", 0)
        latest = df.sort_values("date").groupby("ticker").last().reset_index()
        export = latest[["ticker", "sector", "industry", "close", "signal",
                        "rsi_14", "momentum_20d", "volume_zscore"]].copy()
        export.columns = ["Ticker", "Sector", "Industry", "Last_Close",
                         "Signal_Score", "RSI_14", "Momentum_20D", "Volume_ZScore"]
    except Exception:
        export = pd.DataFrame()

    export.to_csv(path, index=False)
    log.info("  → %s (%d rows)", path, len(export))
    return str(path)


def _export_factor_analysis() -> str:
    """Export factor importance data."""
    path = EXPORTS_DIR / "factor_analysis.csv"
    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [c for c in numeric_cols if c not in ("target", "fwd_return_20d")]
        importance = df[feature_cols].corrwith(df["target"]).abs().sort_values(ascending=False)
        export = pd.DataFrame({
            "Feature": importance.index,
            "Abs_Correlation_With_Target": importance.values,
        })
    except Exception:
        export = pd.DataFrame()

    export.to_csv(path, index=False)
    log.info("  → %s (%d rows)", path, len(export))
    return str(path)


def _export_portfolio_performance() -> str:
    """Export portfolio vs benchmark equity curves + metrics."""
    path = EXPORTS_DIR / "portfolio_performance.csv"
    try:
        eq = pd.read_csv(DATA_DIR / "equity_curve.csv")
        bm = pd.read_csv(DATA_DIR / "benchmark_curve.csv")
        export = eq.merge(bm, on="date", how="outer")
        export.columns = ["Date", "Portfolio_Value", "Benchmark_Value"]
    except Exception:
        export = pd.DataFrame()

    export.to_csv(path, index=False)

    # Also export metrics
    metrics_path = EXPORTS_DIR / "portfolio_metrics.csv"
    try:
        with open(DATA_DIR / "backtest_metrics.json") as f:
            metrics = json.load(f)
        pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    except Exception:
        pass

    log.info("  → %s (%d rows)", path, len(export))
    return str(path)


def _export_risk_monitor() -> str:
    """Export risk monitoring data."""
    path = EXPORTS_DIR / "risk_monitor.csv"
    try:
        df = pd.read_parquet(DATA_DIR / "feature_matrix.parquet")
        risk = df.groupby("date").agg({
            "vix": "first",
            "yield_curve_spread": "first",
            "rolling_vol_20d": "mean",
        }).reset_index()
        risk.columns = ["Date", "VIX", "Yield_Curve_Spread", "Avg_Portfolio_Volatility"]
    except Exception:
        risk = pd.DataFrame()

    risk.to_csv(path, index=False)
    log.info("  → %s (%d rows)", path, len(risk))
    return str(path)


def main() -> None:
    """CLI entry point."""
    paths = export_all()
    print("\nExported CSVs:")
    for p in paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
