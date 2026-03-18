"""
ETL — **Extract** layer.

Responsible for pulling raw data from three external sources:

1. **yfinance** — S&P 500 daily OHLCV.
2. **FRED / pandas-datareader** — VIX, CPI, 10Y-2Y yield-curve spread.
3. **yfinance .info + synthetic fallback** — quarterly fundamentals.

Every public function returns a ``pandas.DataFrame`` ready for the
transform step.  Network errors are retried with exponential back-off
where practical.
"""

from __future__ import annotations

import datetime as dt
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from alphaedge.config import (
    DATA_END_DATE,
    DATA_START_DATE,
    FRED_API_KEY,
    FRED_SERIES,
    MAX_TICKERS,
    SP500_WIKI_URL,
)
from alphaedge.logger import get_logger

log = get_logger(__name__)

# ── Fix macOS SSL certificate issues ─────────────────────────────────────────
import ssl
import certifi
import urllib.request

ssl_context = ssl.create_default_context(cafile=certifi.where())
# Monkey-patch urllib so pd.read_html and requests both work
_orig_urlopen = urllib.request.urlopen

def _patched_urlopen(*args, **kwargs):
    if "context" not in kwargs:
        kwargs["context"] = ssl_context
    return _orig_urlopen(*args, **kwargs)

urllib.request.urlopen = _patched_urlopen


# ═════════════════════════════════════════════════════════════════════════════
# 1.  S&P 500 TICKER LIST
# ═════════════════════════════════════════════════════════════════════════════

def extract_sp500_tickers() -> pd.DataFrame:
    """
    Scrape the current S&P 500 constituent list from Wikipedia.

    Falls back to a hardcoded top-constituent list if scraping fails
    (e.g. SSL issues, network outage).

    Returns
    -------
    pd.DataFrame
        Columns: ``ticker``, ``company_name``, ``sector``, ``industry``.
    """
    log.info("Fetching S&P 500 constituents from Wikipedia …")
    try:
        tables = pd.read_html(
            SP500_WIKI_URL,
            header=0,
            storage_options={"User-Agent": "Mozilla/5.0"},
        )
        df = tables[0]

        # Normalise column names (Wikipedia changes these occasionally)
        rename_map: Dict[str, str] = {}
        for col in df.columns:
            cl = col.lower()
            if "symbol" in cl or "ticker" in cl:
                rename_map[col] = "ticker"
            elif "security" in cl or "company" in cl:
                rename_map[col] = "company_name"
            elif cl.startswith("gics sector") or cl == "sector":
                rename_map[col] = "sector"
            elif "sub" in cl and "industry" in cl:
                rename_map[col] = "industry"
        df = df.rename(columns=rename_map)

        required = {"ticker", "company_name", "sector", "industry"}
        missing = required - set(df.columns)
        if missing:
            log.warning("Missing columns after rename: %s — filling with NA", missing)
            for m in missing:
                df[m] = pd.NA

        df = df[["ticker", "company_name", "sector", "industry"]].copy()

        # yfinance uses dashes instead of dots for tickers like BRK-B
        df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)

    except Exception as exc:
        log.warning("Wikipedia scrape failed (%s) — using hardcoded S&P 500 fallback", exc)
        df = _hardcoded_sp500_fallback()

    if MAX_TICKERS is not None:
        df = df.head(MAX_TICKERS)
        log.info("MAX_TICKERS=%d → using only %d tickers", MAX_TICKERS, len(df))

    log.info("Extracted %d S&P 500 tickers", len(df))
    return df


def _hardcoded_sp500_fallback() -> pd.DataFrame:
    """Hardcoded top S&P 500 constituents — network-free fallback."""
    data = [
        ("AAPL", "Apple Inc.", "Information Technology", "Technology Hardware"),
        ("MSFT", "Microsoft Corp.", "Information Technology", "Systems Software"),
        ("AMZN", "Amazon.com Inc.", "Consumer Discretionary", "Internet & Direct Marketing Retail"),
        ("NVDA", "NVIDIA Corp.", "Information Technology", "Semiconductors"),
        ("GOOGL", "Alphabet Inc. Class A", "Communication Services", "Interactive Media"),
        ("META", "Meta Platforms Inc.", "Communication Services", "Interactive Media"),
        ("BRK-B", "Berkshire Hathaway Inc.", "Financials", "Multi-Sector Holdings"),
        ("LLY", "Eli Lilly and Co.", "Health Care", "Pharmaceuticals"),
        ("TSLA", "Tesla Inc.", "Consumer Discretionary", "Automobile Manufacturers"),
        ("UNH", "UnitedHealth Group Inc.", "Health Care", "Managed Health Care"),
        ("JPM", "JPMorgan Chase & Co.", "Financials", "Diversified Banks"),
        ("V", "Visa Inc.", "Financials", "Transaction & Payment Processing"),
        ("XOM", "Exxon Mobil Corp.", "Energy", "Integrated Oil & Gas"),
        ("AVGO", "Broadcom Inc.", "Information Technology", "Semiconductors"),
        ("JNJ", "Johnson & Johnson", "Health Care", "Pharmaceuticals"),
        ("MA", "Mastercard Inc.", "Financials", "Transaction & Payment Processing"),
        ("PG", "Procter & Gamble Co.", "Consumer Staples", "Personal Products"),
        ("HD", "Home Depot Inc.", "Consumer Discretionary", "Home Improvement Retail"),
        ("COST", "Costco Wholesale Corp.", "Consumer Staples", "Hypermarkets"),
        ("ABBV", "AbbVie Inc.", "Health Care", "Biotechnology"),
        ("MRK", "Merck & Co. Inc.", "Health Care", "Pharmaceuticals"),
        ("KO", "Coca-Cola Co.", "Consumer Staples", "Soft Drinks"),
        ("CVX", "Chevron Corp.", "Energy", "Integrated Oil & Gas"),
        ("CRM", "Salesforce Inc.", "Information Technology", "Application Software"),
        ("PEP", "PepsiCo Inc.", "Consumer Staples", "Soft Drinks"),
        ("BAC", "Bank of America Corp.", "Financials", "Diversified Banks"),
        ("ADBE", "Adobe Inc.", "Information Technology", "Application Software"),
        ("TMO", "Thermo Fisher Scientific", "Health Care", "Life Sciences Tools"),
        ("AMD", "Advanced Micro Devices", "Information Technology", "Semiconductors"),
        ("WMT", "Walmart Inc.", "Consumer Staples", "Hypermarkets"),
        ("NFLX", "Netflix Inc.", "Communication Services", "Movies & Entertainment"),
        ("LIN", "Linde plc", "Materials", "Industrial Gases"),
        ("ACN", "Accenture plc", "Information Technology", "IT Consulting"),
        ("CSCO", "Cisco Systems Inc.", "Information Technology", "Communications Equipment"),
        ("ABT", "Abbott Laboratories", "Health Care", "Health Care Equipment"),
        ("ORCL", "Oracle Corp.", "Information Technology", "Application Software"),
        ("WFC", "Wells Fargo & Co.", "Financials", "Diversified Banks"),
        ("DIS", "Walt Disney Co.", "Communication Services", "Movies & Entertainment"),
        ("DHR", "Danaher Corp.", "Health Care", "Health Care Equipment"),
        ("PM", "Philip Morris International", "Consumer Staples", "Tobacco"),
        ("INTC", "Intel Corp.", "Information Technology", "Semiconductors"),
        ("QCOM", "Qualcomm Inc.", "Information Technology", "Semiconductors"),
        ("VZ", "Verizon Communications", "Communication Services", "Integrated Telecom"),
        ("INTU", "Intuit Inc.", "Information Technology", "Application Software"),
        ("TXN", "Texas Instruments Inc.", "Information Technology", "Semiconductors"),
        ("NEE", "NextEra Energy Inc.", "Utilities", "Electric Utilities"),
        ("UNP", "Union Pacific Corp.", "Industrials", "Railroads"),
        ("CMCSA", "Comcast Corp.", "Communication Services", "Cable & Satellite"),
        ("RTX", "RTX Corp.", "Industrials", "Aerospace & Defense"),
        ("SPGI", "S&P Global Inc.", "Financials", "Financial Exchanges & Data"),
    ]
    return pd.DataFrame(data, columns=["ticker", "company_name", "sector", "industry"])


# ═════════════════════════════════════════════════════════════════════════════
# 2.  OHLCV PRICE DATA — yfinance
# ═════════════════════════════════════════════════════════════════════════════

def extract_ohlcv(
    tickers: List[str],
    start: str = DATA_START_DATE,
    end: str = DATA_END_DATE,
    batch_size: int = 100,
    max_retries: int = 3,
) -> pd.DataFrame:
    """
    Download daily OHLCV from yfinance in batches with retry logic.

    Parameters
    ----------
    tickers : list[str]
        Equity ticker symbols.
    start, end : str
        ISO date strings for the download window.
    batch_size : int
        Number of tickers per yfinance batch request.
    max_retries : int
        Number of retries per batch on failure.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with columns:
        ``ticker, date, open, high, low, close, adj_close, volume``.
    """
    log.info(
        "Downloading OHLCV for %d tickers [%s → %s] …",
        len(tickers), start, end,
    )
    frames: list[pd.DataFrame] = []
    batches = [tickers[i: i + batch_size] for i in range(0, len(tickers), batch_size)]

    for batch_idx, batch in enumerate(batches, 1):
        for attempt in range(1, max_retries + 1):
            try:
                log.info(
                    "  Batch %d/%d (%d tickers) — attempt %d",
                    batch_idx, len(batches), len(batch), attempt,
                )
                raw = yf.download(
                    batch,
                    start=start,
                    end=end,
                    group_by="ticker",
                    auto_adjust=False,
                    threads=True,
                    progress=False,
                )
                if raw.empty:
                    log.warning("  Empty response for batch %d", batch_idx)
                    break

                df_batch = _reshape_yf_batch(raw, batch)
                frames.append(df_batch)
                break
            except Exception as exc:
                log.error(
                    "  Batch %d attempt %d failed: %s", batch_idx, attempt, exc,
                )
                if attempt < max_retries:
                    time.sleep(2 ** attempt)
                else:
                    log.error("  Giving up on batch %d", batch_idx)

    if not frames:
        log.error("No OHLCV data extracted!")
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    log.info("Extracted %d OHLCV rows across %d tickers", len(result), result["ticker"].nunique())
    return result


def _reshape_yf_batch(raw: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Reshape yfinance multi-ticker wide output into long format."""
    frames = []

    if len(tickers) == 1:
        # Single ticker — columns are just OHLCV names
        ticker = tickers[0]
        df = raw.copy()
        df = df.reset_index()
        # Normalize column names
        col_map = {}
        for c in df.columns:
            cl = str(c).lower().replace(" ", "_")
            col_map[c] = cl
        df = df.rename(columns=col_map)
        df["ticker"] = ticker
        frames.append(df)
    else:
        # Multi-level columns: (Ticker, Field) or (Field, Ticker)
        if isinstance(raw.columns, pd.MultiIndex):
            # Try to detect the layout
            level_0_sample = str(raw.columns.get_level_values(0)[0]).lower()
            if level_0_sample in ("open", "high", "low", "close", "adj close", "volume"):
                # (Field, Ticker) layout
                for ticker in tickers:
                    try:
                        df = raw.xs(ticker, level=1, axis=1).copy()
                    except KeyError:
                        continue
                    df = df.reset_index()
                    col_map = {}
                    for c in df.columns:
                        cl = str(c).lower().replace(" ", "_")
                        col_map[c] = cl
                    df = df.rename(columns=col_map)
                    df["ticker"] = ticker
                    frames.append(df)
            else:
                # (Ticker, Field) layout
                for ticker in tickers:
                    try:
                        df = raw[ticker].copy()
                    except KeyError:
                        continue
                    df = df.reset_index()
                    col_map = {}
                    for c in df.columns:
                        cl = str(c).lower().replace(" ", "_")
                        col_map[c] = cl
                    df = df.rename(columns=col_map)
                    df["ticker"] = ticker
                    frames.append(df)
        else:
            # Flat columns — single ticker returned without MultiIndex
            df = raw.reset_index()
            col_map = {c: str(c).lower().replace(" ", "_") for c in df.columns}
            df = df.rename(columns=col_map)
            df["ticker"] = tickers[0]
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)

    # Standardise column names
    col_renames = {
        "adj_close": "adj_close",
        "adj close": "adj_close",
    }
    result = result.rename(columns=col_renames)

    keep = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume"]
    existing = [c for c in keep if c in result.columns]
    return result[existing]


# ═════════════════════════════════════════════════════════════════════════════
# 3.  MACRO DATA — FRED (via pandas-datareader or fredapi)
# ═════════════════════════════════════════════════════════════════════════════

def extract_fred_data(
    start: str = DATA_START_DATE,
    end: str = DATA_END_DATE,
) -> pd.DataFrame:
    """
    Fetch VIX, CPI, and 10Y-2Y yield-curve spread from FRED.

    Uses ``fredapi`` if a key is configured, otherwise falls back to
    ``pandas-datareader`` (slower but no key required for some series).

    Returns
    -------
    pd.DataFrame
        Columns: ``date``, ``vix``, ``cpi``, ``yield_curve_spread``.
    """
    log.info("Fetching FRED macro data [%s → %s] …", start, end)

    if FRED_API_KEY:
        return _extract_fred_via_api(start, end)
    else:
        log.info("No FRED_API_KEY set — using pandas-datareader fallback")
        return _extract_fred_via_pdr(start, end)


def _extract_fred_via_api(start: str, end: str) -> pd.DataFrame:
    """Use ``fredapi`` for FRED extraction (requires API key)."""
    from fredapi import Fred  # type: ignore[import-untyped]

    fred = Fred(api_key=FRED_API_KEY)
    frames: Dict[str, pd.Series] = {}

    for series_id, col_name in FRED_SERIES.items():
        log.info("  FRED API → %s (%s)", series_id, col_name)
        try:
            s = fred.get_series(series_id, observation_start=start, observation_end=end)
            frames[col_name] = s
        except Exception as exc:
            log.error("  Failed to fetch %s: %s", series_id, exc)
            frames[col_name] = pd.Series(dtype=float)

    df = pd.DataFrame(frames)
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])
    log.info("Extracted %d FRED rows via API", len(df))
    return df


def _extract_fred_via_pdr(start: str, end: str) -> pd.DataFrame:
    """Fallback: use ``pandas-datareader`` for FRED series."""
    try:
        import pandas_datareader.data as web  # type: ignore[import-untyped]
    except (ImportError, TypeError) as exc:
        log.warning("pandas-datareader not available (%s) — using synthetic macro", exc)
        return _generate_synthetic_macro(start, end)

    series_ids = list(FRED_SERIES.keys())
    col_names = list(FRED_SERIES.values())

    try:
        df = web.DataReader(series_ids, "fred", start, end)
        df.columns = col_names
        df.index.name = "date"
        df = df.reset_index()
        df["date"] = pd.to_datetime(df["date"])
        log.info("Extracted %d FRED rows via pandas-datareader", len(df))
        return df
    except Exception as exc:
        log.error("pandas-datareader FRED fetch failed: %s — generating synthetic macro", exc)
        return _generate_synthetic_macro(start, end)


def _generate_synthetic_macro(start: str, end: str) -> pd.DataFrame:
    """
    Generate realistic synthetic macro data as last-resort fallback.

    Uses random walks calibrated to historical VIX, CPI, and yield-curve
    distributions so downstream pipeline stages can still execute.
    """
    log.warning("Generating SYNTHETIC macro data as fallback")
    dates = pd.bdate_range(start, end, name="date")
    rng = np.random.default_rng(42)

    n = len(dates)
    vix = np.clip(20 + np.cumsum(rng.normal(0, 0.5, n)), 9, 80)
    cpi = np.clip(250 + np.cumsum(rng.normal(0.02, 0.1, n)), 220, 320)
    spread = np.clip(0.5 + np.cumsum(rng.normal(0, 0.02, n)), -1.0, 3.5)

    df = pd.DataFrame({
        "date": dates,
        "vix": vix,
        "cpi": cpi,
        "yield_curve_spread": spread,
    }).reset_index(drop=True)
    log.info("Generated %d synthetic macro rows", len(df))
    return df


# ═════════════════════════════════════════════════════════════════════════════
# 4.  FUNDAMENTALS — yfinance .info + synthetic fallback
# ═════════════════════════════════════════════════════════════════════════════

def extract_fundamentals(
    tickers: List[str],
    sectors: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Extract quarterly fundamental data for each ticker.

    Attempts to pull real data from yfinance ``.info``.  Where live data
    is unavailable (common for many tickers), generates synthetic values
    drawn from sector-specific distributions.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols.
    sectors : dict[str, str] | None
        Mapping of ticker → sector for synthetic generation.

    Returns
    -------
    pd.DataFrame
        Columns: ``ticker, date, pe_ratio, forward_pe,
        earnings_surprise_pct, revenue_growth_qoq,
        debt_to_equity, is_synthetic``.
    """
    log.info("Extracting fundamentals for %d tickers …", len(tickers))

    # Sector-level distribution parameters for synthetic fallback
    sector_params = _build_sector_distributions(sectors or {})

    quarter_ends = pd.date_range(DATA_START_DATE, DATA_END_DATE, freq="QE")
    rows: list[dict] = []

    for i, ticker in enumerate(tickers):
        if (i + 1) % 50 == 0:
            log.info("  Processing fundamental %d/%d", i + 1, len(tickers))

        live = _try_live_fundamentals(ticker)
        sector = (sectors or {}).get(ticker, "Unknown")

        for qdate in quarter_ends:
            if live is not None:
                row = {
                    "ticker": ticker,
                    "date": qdate.date(),
                    "pe_ratio": live.get("trailingPE"),
                    "forward_pe": live.get("forwardPE"),
                    "earnings_surprise_pct": live.get("earningsQuarterlyGrowth"),
                    "revenue_growth_qoq": live.get("revenueGrowth"),
                    "debt_to_equity": live.get("debtToEquity"),
                    "is_synthetic": False,
                }
                # If any critical field is missing, fill synthetically and flag
                if any(v is None for k, v in row.items() if k not in ("ticker", "date", "is_synthetic")):
                    row = _synthetic_fundamental_row(
                        ticker, qdate.date(), sector, sector_params,
                    )
            else:
                row = _synthetic_fundamental_row(
                    ticker, qdate.date(), sector, sector_params,
                )
            rows.append(row)

    df = pd.DataFrame(rows)
    n_synth = df["is_synthetic"].sum()
    log.info(
        "Extracted %d fundamental rows (%d real, %d synthetic, %.1f%% synthetic)",
        len(df), len(df) - n_synth, n_synth, 100 * n_synth / max(len(df), 1),
    )
    return df


def _try_live_fundamentals(ticker: str) -> Optional[dict]:
    """
    Attempt to fetch live fundamental data from yfinance .info.

    Returns the info dict on success, ``None`` on failure.
    """
    try:
        info = yf.Ticker(ticker).info
        # Verify we got meaningful data
        if info and info.get("trailingPE") is not None:
            return info
    except Exception:
        pass
    return None


def _build_sector_distributions(
    sectors: Dict[str, str],
) -> Dict[str, Dict[str, tuple]]:
    """
    Build (mean, std) tuples per sector for each fundamental metric.

    These are based on historical S&P 500 sector medians (hardcoded
    from empirical data) to generate realistic synthetic values.
    """
    defaults = {
        "pe_ratio": (22.0, 10.0),
        "forward_pe": (18.0, 8.0),
        "earnings_surprise_pct": (3.0, 8.0),
        "revenue_growth_qoq": (0.05, 0.10),
        "debt_to_equity": (80.0, 60.0),
    }
    sector_adjustments: Dict[str, Dict[str, tuple]] = {
        "Information Technology": {"pe_ratio": (30, 12), "revenue_growth_qoq": (0.08, 0.12)},
        "Health Care": {"pe_ratio": (25, 15), "debt_to_equity": (60, 40)},
        "Financials": {"pe_ratio": (14, 6), "debt_to_equity": (200, 100)},
        "Energy": {"pe_ratio": (15, 10), "revenue_growth_qoq": (0.02, 0.15)},
        "Utilities": {"pe_ratio": (18, 5), "revenue_growth_qoq": (0.02, 0.05)},
        "Consumer Discretionary": {"pe_ratio": (24, 10), "revenue_growth_qoq": (0.06, 0.10)},
        "Consumer Staples": {"pe_ratio": (22, 6), "revenue_growth_qoq": (0.03, 0.06)},
        "Industrials": {"pe_ratio": (20, 8), "debt_to_equity": (100, 50)},
        "Materials": {"pe_ratio": (18, 8), "debt_to_equity": (70, 40)},
        "Real Estate": {"pe_ratio": (35, 15), "debt_to_equity": (150, 80)},
        "Communication Services": {"pe_ratio": (22, 12), "revenue_growth_qoq": (0.06, 0.10)},
    }

    unique_sectors = set(sectors.values()) | set(sector_adjustments.keys())
    params: Dict[str, Dict[str, tuple]] = {}
    for s in unique_sectors:
        base = dict(defaults)
        if s in sector_adjustments:
            base.update(sector_adjustments[s])
        params[s] = base

    # Fallback for unknown sectors
    params["Unknown"] = defaults
    return params


def _synthetic_fundamental_row(
    ticker: str,
    date: dt.date,
    sector: str,
    sector_params: Dict[str, Dict[str, tuple]],
) -> dict:
    """Generate a single synthetic fundamental row for *ticker* on *date*."""
    rng = np.random.default_rng(hash((ticker, str(date))) % (2**31))
    params = sector_params.get(sector, sector_params["Unknown"])

    return {
        "ticker": ticker,
        "date": date,
        "pe_ratio": max(1, rng.normal(*params["pe_ratio"])),
        "forward_pe": max(1, rng.normal(*params["forward_pe"])),
        "earnings_surprise_pct": rng.normal(*params["earnings_surprise_pct"]),
        "revenue_growth_qoq": rng.normal(*params["revenue_growth_qoq"]),
        "debt_to_equity": max(0, rng.normal(*params["debt_to_equity"])),
        "is_synthetic": True,
    }
