"""
ETL — **Transform** layer.

Receives raw DataFrames from :mod:`alphaedge.etl.extract` and produces
clean, analysis-ready tables aligned to the star-schema.  Key
responsibilities:

- Type coercion and date normalisation.
- Missing-value imputation (forward-fill for macro; drop for prices with
  >50 % NaN rows).
- Deduplication.
- Derived columns: ``daily_return``, ``log_return``.
- Merge logic between OHLCV and fundamentals on ``(ticker, date)``.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from alphaedge.logger import get_logger

log = get_logger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
#  Price data
# ═════════════════════════════════════════════════════════════════════════════

def transform_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and enrich the raw OHLCV DataFrame.

    Steps
    -----
    1. Coerce ``date`` to ``datetime``, then ``.dt.date``.
    2. Drop rows where ``close`` is NaN (unrecoverable).
    3. Sort by ``(ticker, date)`` and remove exact duplicates.
    4. Compute ``daily_return`` and ``log_return`` per ticker.

    Parameters
    ----------
    df : pd.DataFrame
        Raw output from :func:`extract_ohlcv`.

    Returns
    -------
    pd.DataFrame
    """
    log.info("Transforming price data (%d rows) …", len(df))

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # ── Drop invalid rows ────────────────────────────────────────────────
    before = len(df)
    df = df.dropna(subset=["close"])
    log.info("  Dropped %d rows with NaN close", before - len(df))

    # ── Dedup ────────────────────────────────────────────────────────────
    df = df.drop_duplicates(subset=["ticker", "date"], keep="last")

    # ── Sort ─────────────────────────────────────────────────────────────
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # ── Derived returns ──────────────────────────────────────────────────
    df["daily_return"] = df.groupby("ticker")["close"].pct_change()
    df["log_return"] = np.log1p(df["daily_return"])

    # ── Ensure adj_close exists ──────────────────────────────────────────
    if "adj_close" not in df.columns:
        df["adj_close"] = df["close"]

    # ── Convert date to date object ──────────────────────────────────────
    df["date"] = df["date"].dt.date

    log.info("  Price transform complete: %d rows, %d tickers",
             len(df), df["ticker"].nunique())
    return df


# ═════════════════════════════════════════════════════════════════════════════
#  Macro data
# ═════════════════════════════════════════════════════════════════════════════

def transform_macro(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and forward-fill the raw FRED macro DataFrame.

    Steps
    -----
    1. Coerce ``date``.
    2. Sort by date, deduplicate.
    3. Reindex to full business-day calendar and forward-fill gaps.
    4. Backfill any leading NaNs.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    log.info("Transforming macro data (%d rows) …", len(df))

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    df = df.set_index("date")

    # ── Reindex to business days and fill ─────────────────────────────────
    full_idx = pd.bdate_range(df.index.min(), df.index.max(), name="date")
    df = df.reindex(full_idx)
    df = df.ffill().bfill()

    df = df.reset_index()
    df["date"] = df["date"].dt.date

    log.info("  Macro transform complete: %d rows", len(df))
    return df


# ═════════════════════════════════════════════════════════════════════════════
#  Fundamentals
# ═════════════════════════════════════════════════════════════════════════════

def transform_fundamentals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the fundamentals DataFrame.

    Steps
    -----
    1. Coerce ``date``.
    2. Deduplicate on ``(ticker, date)``.
    3. Clip extreme outliers per metric (winsorise at 1st/99th pctile).
    4. Ensure ``is_synthetic`` column exists.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    log.info("Transforming fundamentals data (%d rows) …", len(df))

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["ticker", "date"], keep="last")

    # ── Winsorise numeric columns ────────────────────────────────────────
    numeric_cols = ["pe_ratio", "forward_pe", "earnings_surprise_pct",
                    "revenue_growth_qoq", "debt_to_equity"]
    for col in numeric_cols:
        if col in df.columns:
            lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    if "is_synthetic" not in df.columns:
        df["is_synthetic"] = True
        log.warning("  is_synthetic column was missing — set all to True")

    df["date"] = df["date"].dt.date
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    n_synth = df["is_synthetic"].sum()
    log.info(
        "  Fundamentals transform complete: %d rows (%.1f%% synthetic)",
        len(df), 100 * n_synth / max(len(df), 1),
    )
    return df


# ═════════════════════════════════════════════════════════════════════════════
#  Unified merge (optional — used for feature engineering)
# ═════════════════════════════════════════════════════════════════════════════

def merge_all(
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    macro: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge prices, fundamentals (asof quarterly), and macro into one wide
    DataFrame keyed on ``(ticker, date)``.

    Fundamentals are forward-filled to daily frequency via ``pd.merge_asof``
    so each trading day carries the most-recent quarterly values.

    Parameters
    ----------
    prices : pd.DataFrame
    fundamentals : pd.DataFrame
    macro : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Unified dataset with all columns.
    """
    log.info("Merging prices (%d), fundamentals (%d), macro (%d) …",
             len(prices), len(fundamentals), len(macro))

    # Ensure dates are datetime for merge_asof
    prices = prices.copy()
    fundamentals = fundamentals.copy()
    macro = macro.copy()

    prices["date"] = pd.to_datetime(prices["date"])
    fundamentals["date"] = pd.to_datetime(fundamentals["date"])
    macro["date"] = pd.to_datetime(macro["date"])

    # ── 1. Merge fundamentals → prices (asof by ticker) ──────────────────
    prices = prices.sort_values(["ticker", "date"])
    fundamentals = fundamentals.sort_values(["ticker", "date"])

    merged = pd.merge_asof(
        prices,
        fundamentals.drop(columns=["is_synthetic"], errors="ignore"),
        on="date",
        by="ticker",
        direction="backward",
    )

    # Carry forward the is_synthetic flag
    synth_map = fundamentals.set_index(["ticker", "date"])["is_synthetic"]
    merged = pd.merge_asof(
        merged.sort_values(["ticker", "date"]),
        fundamentals[["ticker", "date", "is_synthetic"]].sort_values(["ticker", "date"]),
        on="date",
        by="ticker",
        direction="backward",
    )

    # ── 2. Merge macro → combined ────────────────────────────────────────
    macro = macro.sort_values("date")
    merged = pd.merge_asof(
        merged.sort_values("date"),
        macro,
        on="date",
        direction="backward",
    )

    merged["date"] = merged["date"].dt.date
    log.info("  Merged dataset: %d rows × %d columns", *merged.shape)
    return merged
