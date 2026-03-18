
"""
ETL — **Pipeline** orchestrator.

Runs the full Extract → Transform → Load pipeline as a single
idempotent operation.  Designed to be invoked as::

    python -m alphaedge.etl.pipeline

or programmatically via :func:`run_etl_pipeline`.
"""

from __future__ import annotations

import time
from typing import Dict

from alphaedge.etl.extract import (
    extract_fred_data,
    extract_fundamentals,
    extract_ohlcv,
    extract_sp500_tickers,
)
from alphaedge.etl.load import load_all
from alphaedge.etl.transform import (
    transform_fundamentals,
    transform_macro,
    transform_prices,
)
from alphaedge.logger import get_logger

log = get_logger(__name__)


def run_etl_pipeline() -> Dict[str, int]:
    """
    Execute the full ETL pipeline end-to-end.

    Returns
    -------
    dict[str, int]
        Row counts per table after loading.
    """
    t0 = time.perf_counter()
    log.info("=" * 72)
    log.info("  ALPHAEDGE ETL PIPELINE — START")
    log.info("=" * 72)

    # ── EXTRACT ──────────────────────────────────────────────────────────
    log.info("Phase 1/3: EXTRACT")
    t_extract = time.perf_counter()

    stock_meta = extract_sp500_tickers()
    tickers = stock_meta["ticker"].tolist()
    sectors = dict(zip(stock_meta["ticker"], stock_meta["sector"]))

    raw_prices = extract_ohlcv(tickers)
    raw_macro = extract_fred_data()
    raw_fundamentals = extract_fundamentals(tickers, sectors=sectors)

    log.info(
        "  EXTRACT complete in %.1fs — prices=%d, macro=%d, fundamentals=%d",
        time.perf_counter() - t_extract,
        len(raw_prices), len(raw_macro), len(raw_fundamentals),
    )

    # ── TRANSFORM ────────────────────────────────────────────────────────
    log.info("Phase 2/3: TRANSFORM")
    t_transform = time.perf_counter()

    clean_prices = transform_prices(raw_prices)
    clean_macro = transform_macro(raw_macro)
    clean_fundamentals = transform_fundamentals(raw_fundamentals)

    log.info(
        "  TRANSFORM complete in %.1fs — prices=%d, macro=%d, fundamentals=%d",
        time.perf_counter() - t_transform,
        len(clean_prices), len(clean_macro), len(clean_fundamentals),
    )

    # ── LOAD ─────────────────────────────────────────────────────────────
    log.info("Phase 3/3: LOAD")
    t_load = time.perf_counter()

    counts = load_all(
        stock_meta=stock_meta,
        prices=clean_prices,
        fundamentals=clean_fundamentals,
        macro=clean_macro,
    )

    log.info("  LOAD complete in %.1fs", time.perf_counter() - t_load)

    # ── Summary ──────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    log.info("=" * 72)
    log.info("  ALPHAEDGE ETL PIPELINE — DONE  (%.1fs total)", elapsed)
    log.info("  Table row counts: %s", counts)
    log.info("=" * 72)

    return counts


def main() -> None:
    """CLI entry point."""
    run_etl_pipeline()


if __name__ == "__main__":
    main()
