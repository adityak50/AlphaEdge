"""
ETL — **Load** layer.

Bulk-inserts cleaned DataFrames into the SQLite star-schema tables defined
in :mod:`alphaedge.db.models`.  Uses SQLAlchemy Core ``insert`` with
``INSERT OR IGNORE`` semantics for idempotent re-runs.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List

import pandas as pd
from sqlalchemy import inspect

from alphaedge.db.models import DimStock, FactFundamental, FactMacro, FactPrice
from alphaedge.db.session import get_engine, get_session, init_db
from alphaedge.logger import get_logger

log = get_logger(__name__)


# ── Batch size for bulk inserts ──────────────────────────────────────────────
_BATCH_SIZE = 5_000


def load_all(
    stock_meta: pd.DataFrame,
    prices: pd.DataFrame,
    fundamentals: pd.DataFrame,
    macro: pd.DataFrame,
) -> Dict[str, int]:
    """
    Orchestrate loading into all four tables.

    Parameters
    ----------
    stock_meta : pd.DataFrame
        Columns: ``ticker, company_name, sector, industry``.
    prices : pd.DataFrame
        Cleaned OHLCV with ``daily_return``, ``log_return``.
    fundamentals : pd.DataFrame
        Cleaned fundamentals with ``is_synthetic``.
    macro : pd.DataFrame
        Cleaned macro data.

    Returns
    -------
    dict[str, int]
        Row counts loaded per table.
    """
    init_db()

    counts: Dict[str, int] = {}
    counts["dim_stocks"] = _load_dim_stocks(stock_meta)

    # Build ticker → stock_id mapping for FK resolution
    ticker_to_id = _get_ticker_id_map()

    counts["fact_prices"] = _load_fact_prices(prices, ticker_to_id)
    counts["fact_fundamentals"] = _load_fact_fundamentals(fundamentals, ticker_to_id)
    counts["fact_macro"] = _load_fact_macro(macro)

    log.info("Load complete — row counts: %s", counts)
    return counts


# ═════════════════════════════════════════════════════════════════════════════
#  dim_stocks
# ═════════════════════════════════════════════════════════════════════════════

def _load_dim_stocks(df: pd.DataFrame) -> int:
    """Insert or update dimension table for stock metadata."""
    log.info("Loading dim_stocks (%d rows) …", len(df))

    with get_session() as session:
        existing = {s.ticker: s for s in session.query(DimStock).all()}

        new_count = 0
        for _, row in df.iterrows():
            ticker = row["ticker"]
            if ticker in existing:
                # Update mutable fields
                stock = existing[ticker]
                stock.company_name = row.get("company_name") or stock.company_name
                stock.sector = row.get("sector") or stock.sector
                stock.industry = row.get("industry") or stock.industry
            else:
                session.add(DimStock(
                    ticker=ticker,
                    company_name=row.get("company_name"),
                    sector=row.get("sector"),
                    industry=row.get("industry"),
                ))
                new_count += 1

        log.info("  dim_stocks: %d new, %d updated", new_count, len(existing))
    return len(df)


# ═════════════════════════════════════════════════════════════════════════════
#  fact_prices
# ═════════════════════════════════════════════════════════════════════════════

def _load_fact_prices(df: pd.DataFrame, ticker_to_id: Dict[str, int]) -> int:
    """Bulk-insert price data rows, skipping duplicates."""
    log.info("Loading fact_prices (%d rows) …", len(df))
    loaded = 0

    rows = []
    for _, r in df.iterrows():
        sid = ticker_to_id.get(r["ticker"])
        if sid is None:
            continue
        rows.append({
            "stock_id": sid,
            "date": _to_date(r["date"]),
            "open": _safe_float(r.get("open")),
            "high": _safe_float(r.get("high")),
            "low": _safe_float(r.get("low")),
            "close": _safe_float(r.get("close")),
            "adj_close": _safe_float(r.get("adj_close")),
            "volume": _safe_float(r.get("volume")),
            "daily_return": _safe_float(r.get("daily_return")),
            "log_return": _safe_float(r.get("log_return")),
        })

    loaded = _bulk_insert_ignore(FactPrice, rows)
    log.info("  fact_prices: %d rows loaded", loaded)
    return loaded


# ═════════════════════════════════════════════════════════════════════════════
#  fact_fundamentals
# ═════════════════════════════════════════════════════════════════════════════

def _load_fact_fundamentals(
    df: pd.DataFrame, ticker_to_id: Dict[str, int],
) -> int:
    """Bulk-insert fundamentals rows."""
    log.info("Loading fact_fundamentals (%d rows) …", len(df))

    rows = []
    for _, r in df.iterrows():
        sid = ticker_to_id.get(r["ticker"])
        if sid is None:
            continue
        rows.append({
            "stock_id": sid,
            "date": _to_date(r["date"]),
            "pe_ratio": _safe_float(r.get("pe_ratio")),
            "forward_pe": _safe_float(r.get("forward_pe")),
            "earnings_surprise_pct": _safe_float(r.get("earnings_surprise_pct")),
            "revenue_growth_qoq": _safe_float(r.get("revenue_growth_qoq")),
            "debt_to_equity": _safe_float(r.get("debt_to_equity")),
            "is_synthetic": bool(r.get("is_synthetic", True)),
        })

    loaded = _bulk_insert_ignore(FactFundamental, rows)
    log.info("  fact_fundamentals: %d rows loaded", loaded)
    return loaded


# ═════════════════════════════════════════════════════════════════════════════
#  fact_macro
# ═════════════════════════════════════════════════════════════════════════════

def _load_fact_macro(df: pd.DataFrame) -> int:
    """Bulk-insert macro-economic data."""
    log.info("Loading fact_macro (%d rows) …", len(df))

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "date": _to_date(r["date"]),
            "vix": _safe_float(r.get("vix")),
            "cpi": _safe_float(r.get("cpi")),
            "yield_curve_spread": _safe_float(r.get("yield_curve_spread")),
        })

    loaded = _bulk_insert_ignore(FactMacro, rows)
    log.info("  fact_macro: %d rows loaded", loaded)
    return loaded


# ═════════════════════════════════════════════════════════════════════════════
#  Helpers
# ═════════════════════════════════════════════════════════════════════════════

def _get_ticker_id_map() -> Dict[str, int]:
    """Return a ``{ticker: stock_id}`` dict from dim_stocks."""
    with get_session() as session:
        return {
            s.ticker: s.stock_id
            for s in session.query(DimStock).all()
        }


def _bulk_insert_ignore(model, rows: List[dict]) -> int:
    """
    Insert rows in batches, using INSERT OR IGNORE to skip duplicates.

    Returns the total number of rows inserted.
    """
    if not rows:
        return 0

    engine = get_engine()
    table = model.__table__
    inserted_total = 0

    for i in range(0, len(rows), _BATCH_SIZE):
        batch = rows[i: i + _BATCH_SIZE]
        stmt = table.insert().prefix_with("OR IGNORE")
        with engine.begin() as conn:
            conn.execute(stmt, batch)
        inserted_total += len(batch)

    return inserted_total


def _safe_float(val) -> float | None:
    """Convert to float, returning None for NaN / unparseable values."""
    if val is None:
        return None
    try:
        import math
        f = float(val)
        return None if math.isnan(f) else f
    except (ValueError, TypeError):
        return None


def _to_date(val) -> dt.date:
    """Coerce various date representations to ``datetime.date``."""
    if isinstance(val, dt.date):
        return val
    if isinstance(val, dt.datetime):
        return val.date()
    return pd.Timestamp(val).date()
