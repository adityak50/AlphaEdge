"""
Macro / sentiment feature engineering module.

Computes market-wide features:
- VIX level
- Yield curve slope (10Y-2Y spread)
- Sentiment proxy (VIX-inverse rolling average)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaedge.config import MACRO as M
from alphaedge.logger import get_logger

log = get_logger(__name__)


def compute_macro_features(
    prices: pd.DataFrame,
    macro: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge macro data onto daily prices and compute derived features.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily price DataFrame with ``date`` column.
    macro : pd.DataFrame
        Macro DataFrame with ``date``, ``vix``, ``cpi``,
        ``yield_curve_spread``.

    Returns
    -------
    pd.DataFrame
        Prices with added macro feature columns.
    """
    log.info("Computing macro/sentiment features …")

    prices = prices.copy()
    macro = macro.copy()

    prices["date"] = pd.to_datetime(prices["date"]).astype("datetime64[ns]")
    macro["date"] = pd.to_datetime(macro["date"]).astype("datetime64[ns]")

    # Sort for merge_asof — keys must be globally sorted by 'on' column
    prices = prices.sort_values("date").reset_index(drop=True)
    macro = macro.sort_values("date").reset_index(drop=True)

    # ── Asof merge ───────────────────────────────────────────────────────
    merged = pd.merge_asof(
        prices,
        macro[["date", "vix", "cpi", "yield_curve_spread"]],
        on="date",
        direction="backward",
        suffixes=("", "_macro"),
    )

    # Re-sort by ticker,date for rolling calculations
    merged = merged.sort_values(["ticker", "date"]).reset_index(drop=True)

    # ── VIX level (already present) ──────────────────────────────────────
    # vix column already merged

    # ── Yield curve slope — use as-is ────────────────────────────────────
    # yield_curve_spread already merged

    # ── Sentiment proxy: inverse-VIX rolling average ─────────────────────
    # Higher VIX → lower sentiment. Normalise to [0, 1] range.
    merged["sentiment_proxy"] = (
        (1.0 / merged["vix"].replace(0, np.nan))
        .rolling(M.sentiment_proxy_window, min_periods=1)
        .mean()
    )
    # Scale to more interpretable range
    s_min = merged["sentiment_proxy"].min()
    s_max = merged["sentiment_proxy"].max()
    if s_max > s_min:
        merged["sentiment_proxy"] = (
            (merged["sentiment_proxy"] - s_min) / (s_max - s_min)
        )

    # ── VIX regime (categorical) ─────────────────────────────────────────
    merged["vix_regime"] = pd.cut(
        merged["vix"],
        bins=[0, 15, 20, 25, 35, 100],
        labels=["very_low", "low", "moderate", "high", "extreme"],
    )

    # ── CPI month-over-month change ──────────────────────────────────────
    merged["cpi_mom"] = merged.groupby("ticker")["cpi"].pct_change(periods=21)

    merged["date"] = merged["date"].dt.date
    log.info("  Macro features complete — shape %s", merged.shape)
    return merged
