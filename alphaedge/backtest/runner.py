"""
Backtest runner — end-to-end orchestrator.

Loads the feature matrix, trains a LightGBM model to generate signals,
then runs the walk-forward backtest.
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from alphaedge.backtest.engine import run_backtest
from alphaedge.config import DATA_DIR
from alphaedge.logger import get_logger

log = get_logger(__name__)

# Features used for signal generation
FEATURE_COLS = [
    "rsi_14", "macd_line", "macd_signal", "macd_histogram",
    "bb_width", "volume_zscore", "momentum_5d", "momentum_20d", "momentum_60d",
    "dist_52w_high", "pe_ratio", "forward_pe", "earnings_surprise_pct",
    "earnings_surprise_mag", "pe_sector_relative", "revenue_growth_qoq",
    "debt_to_equity", "de_trend", "vix", "yield_curve_spread",
    "sentiment_proxy", "cpi_mom", "daily_return", "log_return",
    "rolling_vol_20d",
]


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Train a LightGBM model with walk-forward expanding window
    and generate signal scores for the backtest.

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix with ``target`` and feature columns.

    Returns
    -------
    pd.DataFrame
        Input with added ``signal`` column.
    """
    try:
        import lightgbm as lgb
    except ImportError:
        log.warning("LightGBM not available — using simple momentum-based signal")
        return _fallback_signal(df)

    log.info("Generating signals via LightGBM walk-forward …")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    available_features = [c for c in FEATURE_COLS if c in df.columns]
    df["signal"] = np.nan

    # Walk-forward: train on expanding window, predict next month
    df["month"] = df["date"].dt.to_period("M")
    months = sorted(df["month"].unique())

    min_train_months = 12  # Need at least 1 year of training data

    for i in range(min_train_months, len(months)):
        train_months = months[:i]
        test_month = months[i]

        train_mask = df["month"].isin(train_months)
        test_mask = df["month"] == test_month

        X_train = df.loc[train_mask, available_features].copy()
        y_train = df.loc[train_mask, "target"].copy()
        X_test = df.loc[test_mask, available_features].copy()

        # Drop NaN
        valid_train = X_train.notna().all(axis=1) & y_train.notna()
        X_train = X_train[valid_train]
        y_train = y_train[valid_train]

        valid_test = X_test.notna().all(axis=1)

        if len(X_train) < 100 or valid_test.sum() == 0:
            continue

        model = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test[valid_test])
        df.loc[X_test[valid_test].index, "signal"] = predictions

    df = df.drop(columns=["month"], errors="ignore")
    n_signals = df["signal"].notna().sum()
    log.info("  Generated %d signals (%d unique dates)",
             n_signals, df.loc[df["signal"].notna(), "date"].nunique())

    return df


def _fallback_signal(df: pd.DataFrame) -> pd.DataFrame:
    """Simple composite signal when LightGBM is unavailable."""
    df = df.copy()
    mom = df.get("momentum_20d", 0)
    rsi = df.get("rsi_14", 50)
    vol_z = df.get("volume_zscore", 0)

    # Composite: high momentum + oversold RSI + high volume = bullish
    df["signal"] = (
        pd.to_numeric(mom, errors="coerce").fillna(0) * 0.5 +
        (50 - pd.to_numeric(rsi, errors="coerce").fillna(50)) / 100 * 0.3 +
        pd.to_numeric(vol_z, errors="coerce").fillna(0) * 0.2
    )
    return df


def run_full_backtest() -> dict:
    """Load feature matrix and run the complete backtest pipeline."""
    log.info("Loading feature matrix …")

    parquet_path = DATA_DIR / "feature_matrix.parquet"
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    else:
        from alphaedge.features.builder import build_feature_matrix
        df = build_feature_matrix()

    df = generate_signals(df)
    results = run_backtest(df, signal_col="signal")

    # Save results for dashboard
    results["equity_curve"].to_csv(DATA_DIR / "equity_curve.csv", index=False)
    results["benchmark_curve"].to_csv(DATA_DIR / "benchmark_curve.csv", index=False)
    results["holdings_history"].to_csv(DATA_DIR / "holdings_history.csv", index=False)

    import json
    with open(DATA_DIR / "backtest_metrics.json", "w") as f:
        json.dump(results["metrics"], f, indent=2)

    log.info("Backtest results saved to %s", DATA_DIR)
    return results


def main() -> None:
    """CLI entry point."""
    results = run_full_backtest()
    print("\n" + "=" * 60)
    print("  BACKTEST RESULTS")
    print("=" * 60)
    for k, v in results["metrics"].items():
        print(f"  {k:30s}: {v:>10.4f}")


if __name__ == "__main__":
    main()
