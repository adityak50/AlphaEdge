# AlphaEdge: Multi-Factor Stock Alpha Generation & Risk Platform

A quantitative finance platform I built to perform end-to-end alpha signal generation, risk analysis, and portfolio construction. It leverages multi-factor models augmented by machine learning to score equities and utilizes SHAP values for model explainability.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Architecture

```
AlphaEdge/
├── alphaedge/                    # Core Python package
│   ├── config.py                 # Centralized configuration
│   ├── logger.py                 # Structured logging setup
│   ├── export.py                 # Tableau CSV export
│   ├── db/
│   │   ├── models.py             # SQLAlchemy ORM (star schema)
│   │   └── session.py            # Engine + session factory
│   ├── etl/
│   │   ├── extract.py            # yfinance, FRED, fundamentals
│   │   ├── transform.py          # Clean, merge, derive returns
│   │   ├── load.py               # Bulk insert into SQLite
│   │   └── pipeline.py           # ETL orchestrator
│   ├── sql/
│   │   └── queries.py            # Window function analytics
│   ├── features/
│   │   ├── technical.py          # RSI, MACD, Bollinger, momentum
│   │   ├── fundamental.py        # P/E, earnings surprise, D/E trend
│   │   ├── macro.py              # VIX, yield curve, sentiment proxy
│   │   ├── target.py             # Forward risk-adjusted return
│   │   └── builder.py            # Feature matrix orchestrator
│   ├── backtest/
│   │   ├── engine.py             # Walk-forward backtester
│   │   ├── metrics.py            # Sharpe, drawdown, Calmar
│   │   └── runner.py             # Signal gen + backtest runner
│   └── dashboard/
│       ├── app.py                # Multi-page Dash app
│       ├── assets/style.css      # Premium dark theme
│       └── pages/
│           ├── signal_heatmap.py
│           ├── factor_analysis.py
│           ├── portfolio.py
│           └── risk_monitor.py
├── notebooks/
│   ├── 01_eda_feature_engineering.py
│   ├── 02_baseline_models.py
│   └── 03_advanced_models_shap.py
├── scripts/
│   └── run_all.py                # Master pipeline runner
├── data/                         # Generated data (gitignored)
├── exports/                      # Tableau-ready CSVs
├── logs/                         # Rotating log files
└── models/                       # Saved model artifacts
```

## Quick Start

### Prerequisites
- Python 3.10+
- ~4 GB disk space for data

### Installation
```bash
git clone <repo-url>
cd AlphaEdge
pip install -r requirements.txt
pip install -e .
```

### Run the Full Pipeline
```bash
python scripts/run_all.py
```

This executes: **ETL → Feature Engineering → Model Training → Backtesting → CSV Export** in one command (~5-10 minutes depending on network speed and ticker count).

### Run Individual Steps
```bash
# ETL only
python -m alphaedge.etl.pipeline

# Feature engineering only
python -m alphaedge.features.builder

# Backtest only
python -m alphaedge.backtest.runner

# Export CSVs
python -m alphaedge.export

# Launch dashboard
python -m alphaedge.dashboard.app
```

## Data Pipeline

### Sources
| Source | Data | Period | Method |
|--------|------|--------|--------|
| **yfinance** | S&P 500 daily OHLCV | 5 years | Batch download with retry |
| **FRED** | VIX, CPI, 10Y-2Y spread | 5 years | API / pandas-datareader |
| **yfinance .info** | P/E, earnings, revenue, D/E | Quarterly | Live + synthetic fallback |

### Star Schema (SQLite)
- **dim_stocks** — Ticker, company name, GICS sector/industry
- **fact_prices** — Daily OHLCV, adjusted close, returns
- **fact_fundamentals** — Quarterly metrics + `is_synthetic` flag
- **fact_macro** — Daily VIX, CPI, yield curve spread

### SQL Analytics
- **Sector ranking**: `RANK() OVER (PARTITION BY sector ORDER BY return_30d DESC)`
- **Rolling returns**: `LAG(close, 30/90/252)` window calculations
- **Stock screener**: RSI < threshold AND earnings surprise > threshold

## Feature Engineering (40 Features)

| Category | Features |
|----------|----------|
| **Technical** | RSI(14), MACD(12,26,9), Bollinger width, volume z-score, momentum(5/20/60d), distance from 52w high |
| **Fundamental** | Earnings surprise magnitude, sector-relative P/E, revenue QoQ, D/E trend slope |
| **Macro** | VIX level/regime, yield curve spread, sentiment proxy, CPI MoM |
| **Target** | Forward 20-day risk-adjusted return (return / rolling volatility) |

## Models

| Model | CV Method | Role |
|-------|-----------|------|
| **Ridge Regression** | Walk-forward expanding | Baseline |
| **Random Forest** | Walk-forward expanding | Baseline + feature importance |
| **LightGBM** | Walk-forward expanding | Primary signal generator |
| **XGBoost** | Walk-forward expanding | Comparison + SHAP explainability |

> Note: All models use **walk-forward expanding window** cross-validation (NOT random train/test split) to prevent look-ahead bias.

## Backtesting

- **Strategy**: Long top-decile by model signal, equal-weight, monthly rebalance
- **Metrics**: Sharpe ratio, max drawdown, Calmar ratio, information ratio
- **Benchmark**: Equal-weight universe
- **Output**: Equity curve, drawdown chart, sector concentration over time

## Dashboard (Plotly Dash)

Four-page interactive web app with a dark theme:

1. **Signal Heatmap** — Treemap of stocks colored by signal score, grouped by sector
2. **Factor Analysis** — Feature importance bar chart + correlation heatmap
3. **Portfolio** — Equity curve vs benchmark, metrics cards, drawdown chart
4. **Risk Monitor** — VIX overlay, sector concentration, rolling volatility

```bash
python -m alphaedge.dashboard.app
# → http://127.0.0.1:8050
```

## Synthetic Data Disclaimer

Some fundamental data is synthetically generated using sector-calibrated statistical distributions. The `is_synthetic` column in `fact_fundamentals` flags these rows. The synthetic generation is necessary because free tier APIs provide limited fundamental coverage for many S&P 500 constituents.

## Configuration

Key parameters are centralized in `alphaedge/config.py`:

```python
MAX_TICKERS = None       # Set to e.g. 50 for faster dev runs
DATA_START_DATE = "2020-01-01"
DATA_END_DATE = "2025-01-01"
```

Set `FRED_API_KEY` environment variable if extracting fresh economic data:
```bash
export FRED_API_KEY="your_key_here"
```

## Tableau Export

After running the pipeline, find Tableau-ready CSVs in `exports/`:
- `signal_heatmap.csv`
- `factor_analysis.csv`
- `portfolio_performance.csv`
- `risk_monitor.csv`
