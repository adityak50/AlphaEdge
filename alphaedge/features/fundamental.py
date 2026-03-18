"""
Fundamental feature engineering module.

Computes features from quarterly data (forward-filled to daily):
- Earnings surprise magnitude
- P/E relative to sector median
- Revenue growth QoQ
- Debt-to-equity trend (slope over trailing 4 quarters)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaedge.config import FUNDAMENTAL as F
from alphaedge.logger import get_logger

log = get_logger(__name__)


def compute_fundamental_features(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge fundamentals (asof) onto daily prices and compute derived features.

    Parameters
    ----------
    prices : pd.DataFrame
        Daily price DataFrame with ``ticker``, ``date`` columns.
    fundamentals : pd.DataFrame
        Quarterly fundamental DataFrame with ``ticker``, ``date``,
        ``pe_ratio``, ``earnings_surprise_pct``, ``revenue_growth_qoq``,
        ``debt_to_equity``, ``is_synthetic``.

    Returns
    -------
    pd.DataFrame
        Original prices columns + fundamental features.
    """
    log.info("Computing fundamental features …")

    prices = prices.copy()
    fundamentals = fundamentals.copy()

    prices["date"] = pd.to_datetime(prices["date"]).astype("datetime64[ns]")
    fundamentals["date"] = pd.to_datetime(fundamentals["date"]).astype("datetime64[ns]")

    # Sort for merge_asof — must be sorted by the 'on' key (date) globally
    prices = prices.sort_values("date").reset_index(drop=True)
    fundamentals = fundamentals.sort_values("date").reset_index(drop=True)

    # Map sector for sector-relative P/E
    if "sector" not in prices.columns:
        log.warning("No 'sector' column in prices — sector-relative P/E will be NaN")

    # ── Asof merge: carry forward most recent quarterly data ─────────────
    fund_cols = ["ticker", "date", "pe_ratio", "forward_pe",
                 "earnings_surprise_pct", "revenue_growth_qoq",
                 "debt_to_equity", "is_synthetic"]
    fund_subset = fundamentals[[c for c in fund_cols if c in fundamentals.columns]].copy()
    fund_subset = fund_subset.sort_values("date").reset_index(drop=True)

    merged = pd.merge_asof(
        prices,
        fund_subset,
        on="date",
        by="ticker",
        direction="backward",
        suffixes=("", "_fund"),
    )

    # ── Earnings surprise magnitude (absolute) ───────────────────────────
    merged["earnings_surprise_mag"] = merged["earnings_surprise_pct"].abs()

    # ── P/E relative to sector median ────────────────────────────────────
    if "sector" in merged.columns:
        sector_median_pe = merged.groupby(["sector", "date"])["pe_ratio"].transform("median")
        merged["pe_sector_relative"] = merged["pe_ratio"] / sector_median_pe.replace(0, np.nan)
    else:
        merged["pe_sector_relative"] = np.nan

    # ── D/E trend (slope over recent quarters) ───────────────────────────
    merged["de_trend"] = (
        merged.groupby("ticker")["debt_to_equity"]
        .transform(lambda s: s.rolling(F.de_trend_quarters * 63, min_periods=63)
                   .apply(_linear_slope, raw=True))
    )

    merged["date"] = merged["date"].dt.date
    log.info("  Fundamental features complete — shape %s", merged.shape)
    return merged


def _linear_slope(values: np.ndarray) -> float:
    """Compute OLS slope of values against integer index."""
    n = len(values)
    if n < 2:
        return np.nan
    x = np.arange(n, dtype=float)
    valid = ~np.isnan(values)
    if valid.sum() < 2:
        return np.nan
    x_v, y_v = x[valid], values[valid]
    slope = np.polyfit(x_v, y_v, 1)[0]
    return slope
