"""
Feature builder — orchestrates the full feature matrix assembly.

Loads data from the SQLite database, computes all feature categories
(technical, fundamental, macro), constructs the target variable,
and outputs the final feature matrix ready for modelling.
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import text

from alphaedge.db.session import get_engine
from alphaedge.features.fundamental import compute_fundamental_features
from alphaedge.features.macro import compute_macro_features
from alphaedge.features.target import compute_target
from alphaedge.features.technical import compute_technical_features
from alphaedge.logger import get_logger

log = get_logger(__name__)


def build_feature_matrix() -> pd.DataFrame:
    """
    Assemble the full feature matrix from the SQLite database.

    Steps
    -----
    1. Load prices, fundamentals, and macro from DB.
    2. Add sector column to prices via dim_stocks join.
    3. Compute technical features (per-ticker).
    4. Compute fundamental features (asof merge + derived).
    5. Compute macro features (market-wide merge + derived).
    6. Compute target variable.
    7. Drop rows with NaN target (look-ahead period + warm-up).

    Returns
    -------
    pd.DataFrame
        Feature matrix with all features + target.
    """
    log.info("=" * 60)
    log.info("  BUILDING FEATURE MATRIX")
    log.info("=" * 60)

    engine = get_engine()

    # ── Load from DB ─────────────────────────────────────────────────────
    log.info("Loading data from database …")

    prices = pd.read_sql(text("""
        SELECT p.*, d.ticker, d.sector, d.industry
        FROM fact_prices p
        JOIN dim_stocks d ON p.stock_id = d.stock_id
        ORDER BY d.ticker, p.date
    """), engine)

    fundamentals = pd.read_sql(text("""
        SELECT f.*, d.ticker
        FROM fact_fundamentals f
        JOIN dim_stocks d ON f.stock_id = d.stock_id
        ORDER BY d.ticker, f.date
    """), engine)

    macro = pd.read_sql(text("SELECT * FROM fact_macro ORDER BY date"), engine)

    log.info("  Loaded: prices=%d, fundamentals=%d, macro=%d",
             len(prices), len(fundamentals), len(macro))

    # ── 1. Technical features ────────────────────────────────────────────
    log.info("Step 1/4: Technical features")
    df = compute_technical_features(prices)

    # ── 2. Fundamental features ──────────────────────────────────────────
    log.info("Step 2/4: Fundamental features")
    df = compute_fundamental_features(df, fundamentals)

    # ── 3. Macro features ────────────────────────────────────────────────
    log.info("Step 3/4: Macro features")
    df = compute_macro_features(df, macro)

    # ── 4. Target variable ───────────────────────────────────────────────
    log.info("Step 4/4: Target variable")
    df = compute_target(df)

    # ── Final cleanup ────────────────────────────────────────────────────
    initial_rows = len(df)
    df = df.dropna(subset=["target"])
    log.info("  Dropped %d rows with NaN target", initial_rows - len(df))

    # Drop utility columns
    drop_cols = ["stock_id", "price_id", "fundamental_id", "macro_id"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    log.info("=" * 60)
    log.info("  FEATURE MATRIX COMPLETE: %d rows × %d columns", *df.shape)
    log.info("  Tickers: %d | Date range: %s to %s",
             df["ticker"].nunique(), df["date"].min(), df["date"].max())
    log.info("=" * 60)

    return df


def save_feature_matrix(df: pd.DataFrame, path: str | None = None) -> str:
    """Save feature matrix to parquet for fast downstream access."""
    from alphaedge.config import DATA_DIR

    if path is None:
        path = str(DATA_DIR / "feature_matrix.parquet")

    df.to_parquet(path, index=False)
    log.info("Feature matrix saved to %s", path)
    return path


def main() -> None:
    """CLI entry point."""
    df = build_feature_matrix()
    path = save_feature_matrix(df)
    print(f"\nFeature matrix: {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Saved to: {path}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nSample:\n{df.head(3).to_string()}")


if __name__ == "__main__":
    main()
