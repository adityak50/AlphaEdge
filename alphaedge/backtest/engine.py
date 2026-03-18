"""
Walk-forward backtesting engine.

Implements a monthly-rebalanced long-only decile strategy:
- Rank all stocks by model signal score each month-end
- Go long the top decile (equal-weight)
- Track equity curve, compute returns, compare to benchmark
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from alphaedge.backtest.metrics import (
    compute_all_metrics,
    max_drawdown,
    sector_concentration,
)
from alphaedge.config import BACKTEST as B
from alphaedge.logger import get_logger

log = get_logger(__name__)


def run_backtest(
    feature_matrix: pd.DataFrame,
    signal_col: str = "signal",
    price_col: str = "close",
    benchmark_ticker: Optional[str] = None,
) -> dict:
    """
    Execute the walk-forward backtest.

    Parameters
    ----------
    feature_matrix : pd.DataFrame
        Must have ``ticker``, ``date``, *signal_col*, *price_col*,
        ``sector`` columns.  Sorted by date.
    signal_col : str
        Column name containing the model's alpha signal score.
    price_col : str
        Column for constructing returns.
    benchmark_ticker : str | None
        If set, use this ticker's returns as benchmark.

    Returns
    -------
    dict
        Keys: ``equity_curve``, ``benchmark_curve``, ``portfolio_returns``,
        ``benchmark_returns``, ``metrics``, ``holdings_history``,
        ``sector_concentration``.
    """
    log.info("=" * 60)
    log.info("  WALK-FORWARD BACKTEST — START")
    log.info("=" * 60)

    df = feature_matrix.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Monthly rebalance dates
    df["month_end"] = df["date"] + pd.offsets.MonthEnd(0)
    rebal_dates = sorted(df["month_end"].unique())

    log.info("  Rebalance dates: %d months from %s to %s",
             len(rebal_dates), rebal_dates[0], rebal_dates[-1])

    # ── Build daily returns lookup ───────────────────────────────────────
    df["daily_ret"] = df.groupby("ticker")[price_col].pct_change()

    # ── Benchmark ────────────────────────────────────────────────────────
    if benchmark_ticker and benchmark_ticker in df["ticker"].unique():
        bench_df = df[df["ticker"] == benchmark_ticker][["date", "daily_ret"]].copy()
        bench_df = bench_df.rename(columns={"daily_ret": "bench_ret"}).drop_duplicates("date")
    else:
        # Equal-weight universe benchmark
        bench_df = df.groupby("date")["daily_ret"].mean().reset_index()
        bench_df = bench_df.rename(columns={"daily_ret": "bench_ret"})

    # ── Walk-forward loop ────────────────────────────────────────────────
    portfolio_daily_returns = []
    all_holdings = []

    for i, rebal_date in enumerate(rebal_dates[:-1]):
        next_rebal = rebal_dates[i + 1]

        # Stocks with a signal on this rebalance date
        candidates = df[df["month_end"] == rebal_date].drop_duplicates("ticker", keep="last")

        if signal_col not in candidates.columns or candidates[signal_col].dropna().empty:
            continue

        # Rank by signal — top decile goes long
        candidates = candidates.dropna(subset=[signal_col])
        n_select = max(1, int(len(candidates) * B.long_percentile))
        top = candidates.nlargest(n_select, signal_col)

        if top.empty:
            continue

        selected_tickers = top["ticker"].tolist()
        n_stocks = len(selected_tickers)
        weight = 1.0 / n_stocks

        # Record holdings
        for _, row in top.iterrows():
            all_holdings.append({
                "date": rebal_date,
                "ticker": row["ticker"],
                "weight": weight,
                "sector": row.get("sector", "Unknown"),
                "signal": row[signal_col],
            })

        # Daily returns for this holding period
        period_mask = (df["date"] > pd.Timestamp(rebal_date)) & (df["date"] <= pd.Timestamp(next_rebal))
        period_df = df[period_mask & df["ticker"].isin(selected_tickers)]

        period_returns = period_df.groupby("date")["daily_ret"].mean()
        for date, ret in period_returns.items():
            portfolio_daily_returns.append({"date": date, "port_ret": ret})

    # ── Assemble results ─────────────────────────────────────────────────
    port_ret_df = pd.DataFrame(portfolio_daily_returns).drop_duplicates("date")
    port_ret_df = port_ret_df.sort_values("date").set_index("date")

    # Merge with benchmark
    bench_df = bench_df.set_index("date") if "date" in bench_df.columns else bench_df
    bench_df.index = pd.to_datetime(bench_df.index)
    port_ret_df.index = pd.to_datetime(port_ret_df.index)

    combined = port_ret_df.join(bench_df, how="inner")

    # Build equity curves
    combined["equity_curve"] = B.initial_capital * (1 + combined["port_ret"]).cumprod()
    combined["bench_curve"] = B.initial_capital * (1 + combined["bench_ret"]).cumprod()

    # ── Metrics ──────────────────────────────────────────────────────────
    metrics = compute_all_metrics(
        combined["port_ret"],
        combined["equity_curve"],
        combined["bench_ret"],
    )

    holdings_df = pd.DataFrame(all_holdings)
    sect_conc = sector_concentration(holdings_df) if not holdings_df.empty else pd.Series(dtype=float)

    log.info("  Sharpe: %.3f | Max DD: %.2f%% | Total Return: %.2f%%",
             metrics["sharpe_ratio"],
             metrics["max_drawdown"] * 100,
             metrics["total_return"] * 100)
    log.info("=" * 60)
    log.info("  WALK-FORWARD BACKTEST — COMPLETE")
    log.info("=" * 60)

    return {
        "equity_curve": combined[["equity_curve"]].reset_index(),
        "benchmark_curve": combined[["bench_curve"]].reset_index(),
        "portfolio_returns": combined[["port_ret"]].reset_index(),
        "benchmark_returns": combined[["bench_ret"]].reset_index(),
        "metrics": metrics,
        "holdings_history": holdings_df,
        "sector_concentration": sect_conc.reset_index() if not sect_conc.empty else pd.DataFrame(),
    }
