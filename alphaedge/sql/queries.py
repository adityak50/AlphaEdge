"""
SQL analytical queries and executors.

Provides three production-grade analytical queries that demonstrate
advanced SQL window-function usage on the AlphaEdge star schema:

1. **Sector-relative performance rankings** — ``RANK() OVER (PARTITION BY …)``.
2. **Rolling 30/90-day returns** — ``LAG()`` window function.
3. **Stock screener** — composite filter on technical + fundamental signals.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text

from alphaedge.db.session import get_engine
from alphaedge.logger import get_logger

log = get_logger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# 1.  SECTOR-RELATIVE PERFORMANCE RANKING
# ═════════════════════════════════════════════════════════════════════════════

SECTOR_RANK_QUERY = text("""
WITH recent_returns AS (
    SELECT
        d.ticker,
        d.company_name,
        d.sector,
        d.industry,
        p.date,
        p.close,
        p.daily_return,
        -- 30-day cumulative return via LAG
        (p.close / NULLIF(LAG(p.close, 30) OVER (
            PARTITION BY d.stock_id ORDER BY p.date
        ), 0) - 1) AS return_30d,
        -- 90-day cumulative return via LAG
        (p.close / NULLIF(LAG(p.close, 90) OVER (
            PARTITION BY d.stock_id ORDER BY p.date
        ), 0) - 1) AS return_90d
    FROM fact_prices p
    JOIN dim_stocks d ON p.stock_id = d.stock_id
),
latest AS (
    SELECT *,
        ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
    FROM recent_returns
)
SELECT
    ticker,
    company_name,
    sector,
    industry,
    date,
    close,
    return_30d,
    return_90d,
    RANK() OVER (
        PARTITION BY sector
        ORDER BY return_30d DESC
    ) AS sector_rank_30d,
    RANK() OVER (
        PARTITION BY sector
        ORDER BY return_90d DESC
    ) AS sector_rank_90d,
    COUNT(*) OVER (PARTITION BY sector) AS sector_count
FROM latest
WHERE rn = 1 AND return_30d IS NOT NULL
ORDER BY sector, sector_rank_30d;
""")


# ═════════════════════════════════════════════════════════════════════════════
# 2.  ROLLING 30/90 DAY RETURNS
# ═════════════════════════════════════════════════════════════════════════════

ROLLING_RETURNS_QUERY = text("""
SELECT
    d.ticker,
    d.sector,
    p.date,
    p.close,
    LAG(p.close, 30)  OVER w AS close_30d_ago,
    LAG(p.close, 90)  OVER w AS close_90d_ago,
    LAG(p.close, 252) OVER w AS close_252d_ago,
    (p.close / NULLIF(LAG(p.close, 30) OVER w, 0) - 1)  AS return_30d,
    (p.close / NULLIF(LAG(p.close, 90) OVER w, 0) - 1)  AS return_90d,
    (p.close / NULLIF(LAG(p.close, 252) OVER w, 0) - 1) AS return_252d
FROM fact_prices p
JOIN dim_stocks d ON p.stock_id = d.stock_id
WINDOW w AS (PARTITION BY d.stock_id ORDER BY p.date)
ORDER BY d.ticker, p.date;
""")


# ═════════════════════════════════════════════════════════════════════════════
# 3.  STOCK SCREENER: RSI < threshold AND earnings surprise > threshold
# ═════════════════════════════════════════════════════════════════════════════

STOCK_SCREENER_QUERY = text("""
WITH price_changes AS (
    SELECT
        p.stock_id,
        p.date,
        p.close,
        p.close - LAG(p.close, 1) OVER (
            PARTITION BY p.stock_id ORDER BY p.date
        ) AS price_change
    FROM fact_prices p
),
rsi_calc AS (
    SELECT
        stock_id,
        date,
        close,
        AVG(CASE WHEN price_change > 0 THEN price_change ELSE 0 END)
            OVER (PARTITION BY stock_id ORDER BY date
                  ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) AS avg_gain,
        AVG(CASE WHEN price_change < 0 THEN ABS(price_change) ELSE 0 END)
            OVER (PARTITION BY stock_id ORDER BY date
                  ROWS BETWEEN 13 PRECEDING AND CURRENT ROW) AS avg_loss
    FROM price_changes
),
rsi AS (
    SELECT
        stock_id,
        date,
        close,
        CASE
            WHEN avg_loss = 0 THEN 100
            ELSE 100 - (100.0 / (1.0 + avg_gain / avg_loss))
        END AS rsi_14
    FROM rsi_calc
),
latest_rsi AS (
    SELECT *,
        ROW_NUMBER() OVER (PARTITION BY stock_id ORDER BY date DESC) AS rn
    FROM rsi
),
latest_fundamentals AS (
    SELECT
        stock_id,
        earnings_surprise_pct,
        pe_ratio,
        debt_to_equity,
        is_synthetic,
        ROW_NUMBER() OVER (
            PARTITION BY stock_id ORDER BY date DESC
        ) AS rn
    FROM fact_fundamentals
)
SELECT
    d.ticker,
    d.company_name,
    d.sector,
    lr.date AS price_date,
    lr.close,
    lr.rsi_14,
    lf.earnings_surprise_pct,
    lf.pe_ratio,
    lf.debt_to_equity,
    lf.is_synthetic AS fundamentals_synthetic
FROM latest_rsi lr
JOIN dim_stocks d ON lr.stock_id = d.stock_id
JOIN latest_fundamentals lf ON lr.stock_id = lf.stock_id AND lf.rn = 1
WHERE lr.rn = 1
    AND lr.rsi_14 < :rsi_threshold
    AND lf.earnings_surprise_pct > :surprise_threshold
ORDER BY lr.rsi_14 ASC;
""")


# ═════════════════════════════════════════════════════════════════════════════
# EXECUTOR FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def get_sector_rankings() -> pd.DataFrame:
    """
    Execute the sector-relative performance ranking query.

    Returns
    -------
    pd.DataFrame
        One row per stock, ranked within sector by 30-day return.
    """
    log.info("Executing sector-relative performance ranking query …")
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(SECTOR_RANK_QUERY, conn)
    log.info("  Returned %d rows", len(df))
    return df


def get_rolling_returns() -> pd.DataFrame:
    """
    Execute the rolling 30/90/252-day returns query.

    Returns
    -------
    pd.DataFrame
        Full time-series of lagged returns per ticker.
    """
    log.info("Executing rolling returns query …")
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(ROLLING_RETURNS_QUERY, conn)
    log.info("  Returned %d rows", len(df))
    return df


def screen_stocks(
    rsi_threshold: float = 30.0,
    surprise_threshold: float = 5.0,
) -> pd.DataFrame:
    """
    Execute the multi-factor stock screener query.

    Parameters
    ----------
    rsi_threshold : float
        Maximum RSI-14 value (stocks must be *below* this).
    surprise_threshold : float
        Minimum earnings surprise % (stocks must be *above* this).

    Returns
    -------
    pd.DataFrame
        Qualifying stocks with fundamental + technical metrics.
    """
    log.info(
        "Screening: RSI < %.1f AND earnings_surprise > %.1f%% …",
        rsi_threshold, surprise_threshold,
    )
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(
            STOCK_SCREENER_QUERY,
            conn,
            params={
                "rsi_threshold": rsi_threshold,
                "surprise_threshold": surprise_threshold,
            },
        )
    log.info("  Screener returned %d stocks", len(df))
    return df


def run_all_queries() -> dict[str, pd.DataFrame]:
    """Execute all three analytical queries and return as a dict."""
    return {
        "sector_rankings": get_sector_rankings(),
        "rolling_returns": get_rolling_returns(),
        "screened_stocks": screen_stocks(),
    }


def main() -> None:
    """CLI entry point for running SQL analytics."""
    results = run_all_queries()
    for name, df in results.items():
        print(f"\n{'=' * 60}")
        print(f"  {name.upper()}: {len(df)} rows")
        print(f"{'=' * 60}")
        print(df.head(10).to_string())


if __name__ == "__main__":
    main()
