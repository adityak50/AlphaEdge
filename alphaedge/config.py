"""
Centralized configuration for the AlphaEdge platform.

All tuneable parameters, file paths, API settings, and feature engineering
constants are defined here to ensure a single source of truth across the
entire pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


# ── Project Paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "alphaedge.db"
EXPORTS_DIR = PROJECT_ROOT / "exports"
LOG_DIR = PROJECT_ROOT / "logs"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Ensure directories exist
for _dir in (DATA_DIR, EXPORTS_DIR, LOG_DIR, MODELS_DIR, NOTEBOOKS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# ── Database ─────────────────────────────────────────────────────────────────
SQLALCHEMY_DATABASE_URL = f"sqlite:///{DB_PATH}"
SQLALCHEMY_ECHO = False  # Set True to log all SQL statements


# ── Date Range ───────────────────────────────────────────────────────────────
DATA_START_DATE = "2020-01-01"
DATA_END_DATE = "2025-01-01"


# ── FRED API ─────────────────────────────────────────────────────────────────
FRED_API_KEY: str | None = os.environ.get("FRED_API_KEY", None)

FRED_SERIES: Dict[str, str] = {
    "VIXCLS": "vix",
    "CPIAUCSL": "cpi",
    "T10Y2Y": "yield_curve_spread",
}


# ── S&P 500 ──────────────────────────────────────────────────────────────────
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
MAX_TICKERS: int | None = None  # Set to e.g. 50 for faster dev runs


# ── Feature Engineering ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class TechnicalParams:
    """Parameters for technical indicator computation."""
    rsi_window: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_window: int = 20
    bb_std: float = 2.0
    volume_zscore_window: int = 20
    momentum_windows: List[int] = field(default_factory=lambda: [5, 20, 60])
    high_52w_window: int = 252


@dataclass(frozen=True)
class FundamentalParams:
    """Parameters for fundamental feature computation."""
    pe_sector_median_min_peers: int = 5
    de_trend_quarters: int = 4


@dataclass(frozen=True)
class MacroParams:
    """Parameters for macro / sentiment features."""
    sentiment_proxy_window: int = 20  # rolling window for VIX-based proxy


@dataclass(frozen=True)
class TargetParams:
    """Parameters for target variable construction."""
    forward_return_days: int = 20
    rolling_vol_window: int = 20


TECHNICAL = TechnicalParams()
FUNDAMENTAL = FundamentalParams()
MACRO = MacroParams()
TARGET = TargetParams()


# ── Backtesting ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class BacktestParams:
    """Parameters for the walk-forward backtester."""
    rebalance_freq: str = "M"  # Monthly
    long_percentile: float = 0.10  # Top decile
    initial_capital: float = 1_000_000.0
    transaction_cost_bps: float = 10.0  # 10 bps per trade


BACKTEST = BacktestParams()


# ── Logging ──────────────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s | %(name)-28s | %(levelname)-8s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_LEVEL = "INFO"
LOG_FILE = LOG_DIR / "alphaedge.log"
LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
LOG_BACKUP_COUNT = 5


# ── Dashboard ────────────────────────────────────────────────────────────────
DASH_HOST = "127.0.0.1"
DASH_PORT = 8050
DASH_DEBUG = True
