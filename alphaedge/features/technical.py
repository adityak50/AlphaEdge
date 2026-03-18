"""
Technical feature engineering module.

Computes per-ticker technical indicators from daily OHLCV data:
- RSI (14)
- MACD (12, 26, 9) — line, signal, histogram
- Bollinger Band width (20, 2σ)
- Volume z-score (20-day)
- Price momentum (5, 20, 60 day)
- Distance from 52-week high

Uses the ``ta`` library where possible; custom implementations for
features not directly available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import ta

from alphaedge.config import TECHNICAL as T
from alphaedge.logger import get_logger

log = get_logger(__name__)


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all technical features per ticker.

    Expects a DataFrame sorted by ``(ticker, date)`` with columns
    ``close``, ``high``, ``low``, ``volume``.

    Parameters
    ----------
    df : pd.DataFrame
        Price DataFrame with ``ticker``, ``date``, ``close``, ``high``,
        ``low``, ``volume`` columns.

    Returns
    -------
    pd.DataFrame
        Original columns + all computed technical features.
    """
    log.info("Computing technical features for %d tickers …", df["ticker"].nunique())
    df = df.copy().sort_values(["ticker", "date"]).reset_index(drop=True)

    frames = []
    for ticker, grp in df.groupby("ticker", sort=False):
        grp = grp.copy()
        grp = _add_rsi(grp)
        grp = _add_macd(grp)
        grp = _add_bollinger_band_width(grp)
        grp = _add_volume_zscore(grp)
        grp = _add_momentum(grp)
        grp = _add_distance_from_52w_high(grp)
        frames.append(grp)

    result = pd.concat(frames, ignore_index=True)
    log.info("  Technical features complete — shape %s", result.shape)
    return result


# ── Individual feature functions ─────────────────────────────────────────────

def _add_rsi(df: pd.DataFrame) -> pd.DataFrame:
    """RSI-14 via smoothed Wilder method."""
    df["rsi_14"] = ta.momentum.RSIIndicator(
        close=df["close"], window=T.rsi_window,
    ).rsi()
    return df


def _add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """MACD line, signal, histogram."""
    macd = ta.trend.MACD(
        close=df["close"],
        window_slow=T.macd_slow,
        window_fast=T.macd_fast,
        window_sign=T.macd_signal,
    )
    df["macd_line"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_histogram"] = macd.macd_diff()
    return df


def _add_bollinger_band_width(df: pd.DataFrame) -> pd.DataFrame:
    """Bollinger Band width = (upper - lower) / middle."""
    bb = ta.volatility.BollingerBands(
        close=df["close"],
        window=T.bb_window,
        window_dev=T.bb_std,
    )
    upper = bb.bollinger_hband()
    lower = bb.bollinger_lband()
    middle = bb.bollinger_mavg()
    df["bb_width"] = (upper - lower) / middle.replace(0, np.nan)
    return df


def _add_volume_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """20-day rolling z-score of volume."""
    rolling_mean = df["volume"].rolling(T.volume_zscore_window).mean()
    rolling_std = df["volume"].rolling(T.volume_zscore_window).std()
    df["volume_zscore"] = (df["volume"] - rolling_mean) / rolling_std.replace(0, np.nan)
    return df


def _add_momentum(df: pd.DataFrame) -> pd.DataFrame:
    """Simple price momentum over 5, 20, 60 day windows."""
    for w in T.momentum_windows:
        df[f"momentum_{w}d"] = df["close"].pct_change(w)
    return df


def _add_distance_from_52w_high(df: pd.DataFrame) -> pd.DataFrame:
    """Distance from rolling 252-day high, as a fraction."""
    high_52w = df["high"].rolling(T.high_52w_window, min_periods=1).max()
    df["dist_52w_high"] = (df["close"] - high_52w) / high_52w.replace(0, np.nan)
    return df
