"""
Target variable construction.

Computes the forward 20-day risk-adjusted return per ticker:

   target = forward_20d_return / rolling_20d_volatility

This is a regression target, not raw price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alphaedge.config import TARGET as T
from alphaedge.logger import get_logger

log = get_logger(__name__)


def compute_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the forward 20-day risk-adjusted return target.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain ``ticker``, ``date``, ``close`` columns,
        sorted by ``(ticker, date)``.

    Returns
    -------
    pd.DataFrame
        Original + ``fwd_return_20d``, ``rolling_vol_20d``, ``target``
        columns.
    """
    log.info("Computing target variable (forward %d-day risk-adjusted return) …",
             T.forward_return_days)

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # ── Forward 20-day simple return ─────────────────────────────────────
    df["fwd_return_20d"] = df.groupby("ticker")["close"].transform(
        lambda s: s.shift(-T.forward_return_days) / s - 1
    )

    # ── Rolling 20-day realised volatility ───────────────────────────────
    df["rolling_vol_20d"] = df.groupby("ticker")["daily_return"].transform(
        lambda s: s.rolling(T.rolling_vol_window, min_periods=10).std() * np.sqrt(252)
    )

    # ── Risk-adjusted return target ──────────────────────────────────────
    df["target"] = df["fwd_return_20d"] / df["rolling_vol_20d"].replace(0, np.nan)

    # ── Winsorise extreme targets ────────────────────────────────────────
    lo, hi = df["target"].quantile(0.01), df["target"].quantile(0.99)
    df["target"] = df["target"].clip(lo, hi)

    n_valid = df["target"].notna().sum()
    log.info("  Target computed — %d valid values out of %d rows (%.1f%%)",
             n_valid, len(df), 100 * n_valid / max(len(df), 1))

    df["date"] = df["date"].dt.date
    return df
