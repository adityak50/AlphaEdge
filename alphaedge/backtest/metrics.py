"""
Backtesting metrics module.

Provides standard portfolio performance metrics:
- Annualized Sharpe ratio
- Maximum drawdown
- Calmar ratio
- Sector concentration (HHI)
- Portfolio turnover
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaedge.logger import get_logger

log = get_logger(__name__)


def annualized_sharpe(returns: pd.Series, risk_free: float = 0.0) -> float:
    """Annualized Sharpe ratio (assuming daily returns)."""
    excess = returns - risk_free / 252
    if excess.std() == 0:
        return 0.0
    return float(np.sqrt(252) * excess.mean() / excess.std())


def max_drawdown(equity_curve: pd.Series) -> float:
    """Maximum drawdown as a negative fraction."""
    peak = equity_curve.cummax()
    dd = (equity_curve - peak) / peak
    return float(dd.min())


def calmar_ratio(returns: pd.Series, equity_curve: pd.Series) -> float:
    """Calmar ratio = annualised return / |max drawdown|."""
    ann_return = (1 + returns.mean()) ** 252 - 1
    mdd = abs(max_drawdown(equity_curve))
    if mdd == 0:
        return 0.0
    return float(ann_return / mdd)


def sector_concentration(
    holdings: pd.DataFrame,
    sector_col: str = "sector",
) -> pd.Series:
    """
    Compute Herfindahl-Hirschman Index of sector concentration per date.

    Parameters
    ----------
    holdings : pd.DataFrame
        Must have ``date``, ``sector``, and ``weight`` columns.

    Returns
    -------
    pd.Series
        HHI per date (1.0 = perfectly concentrated, 0 = perfectly diversified).
    """
    if holdings.empty:
        return pd.Series(dtype=float)

    def _hhi(group: pd.DataFrame) -> float:
        weights = group["weight"] / group["weight"].sum()
        sector_weights = weights.groupby(group[sector_col]).sum()
        return float((sector_weights ** 2).sum())

    return holdings.groupby("date").apply(_hhi)


def portfolio_turnover(
    old_weights: pd.DataFrame,
    new_weights: pd.DataFrame,
) -> float:
    """
    One-way portfolio turnover between two rebalance periods.

    Parameters
    ----------
    old_weights, new_weights : pd.DataFrame
        With ``ticker`` and ``weight`` columns.

    Returns
    -------
    float
        Turnover as fraction of portfolio value.
    """
    merged = pd.merge(
        old_weights[["ticker", "weight"]],
        new_weights[["ticker", "weight"]],
        on="ticker",
        how="outer",
        suffixes=("_old", "_new"),
    ).fillna(0)
    return float(0.5 * (merged["weight_new"] - merged["weight_old"]).abs().sum())


def compute_all_metrics(
    portfolio_returns: pd.Series,
    equity_curve: pd.Series,
    benchmark_returns: pd.Series | None = None,
) -> dict:
    """
    Compute a full suite of portfolio metrics.

    Returns
    -------
    dict
        Keys: sharpe, max_drawdown, calmar, annualized_return,
        annualized_vol, total_return, and optionally
        information_ratio, tracking_error.
    """
    ann_ret = (1 + portfolio_returns.mean()) ** 252 - 1
    ann_vol = portfolio_returns.std() * np.sqrt(252)
    total_ret = equity_curve.iloc[-1] / equity_curve.iloc[0] - 1

    metrics = {
        "annualized_return": float(ann_ret),
        "annualized_volatility": float(ann_vol),
        "sharpe_ratio": annualized_sharpe(portfolio_returns),
        "max_drawdown": max_drawdown(equity_curve),
        "calmar_ratio": calmar_ratio(portfolio_returns, equity_curve),
        "total_return": float(total_ret),
    }

    if benchmark_returns is not None:
        active = portfolio_returns - benchmark_returns
        te = active.std() * np.sqrt(252)
        ir = active.mean() * np.sqrt(252) / te if te > 0 else 0.0
        metrics["information_ratio"] = float(ir)
        metrics["tracking_error"] = float(te)

    return metrics
