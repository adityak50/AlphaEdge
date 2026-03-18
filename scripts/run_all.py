#!/usr/bin/env python3
"""
AlphaEdge — Master Pipeline Runner.

Runs the full pipeline end-to-end in a single command:

    python scripts/run_all.py

Pipeline stages:
1. ETL: Extract → Transform → Load into SQLite
2. Feature Engineering: Build full feature matrix
3. Model Training + Signal Generation (LightGBM walk-forward)
4. Backtesting: Walk-forward long top-decile, monthly rebalance
5. Export: Generate Tableau-ready CSVs

Each stage is timed and logged.  The pipeline is idempotent —
safe to re-run without duplicating data.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Ensure project root is on sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from alphaedge.logger import get_logger

log = get_logger("alphaedge.run_all")


def run_stage(name: str, func, *args, **kwargs):
    """Run a pipeline stage with timing and error handling."""
    log.info("━" * 60)
    log.info("  STAGE: %s", name)
    log.info("━" * 60)
    t0 = time.perf_counter()
    try:
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        log.info("  ✅ %s completed in %.1fs", name, elapsed)
        return result
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        log.error("  ❌ %s failed after %.1fs: %s", name, elapsed, exc)
        raise


def main() -> None:
    """Execute the full AlphaEdge pipeline."""
    t_total = time.perf_counter()

    log.info("=" * 60)
    log.info("  ALPHAEDGE MASTER PIPELINE — START")
    log.info("=" * 60)

    # ── Stage 1: ETL ─────────────────────────────────────────────────────
    from alphaedge.etl.pipeline import run_etl_pipeline
    run_stage("ETL Pipeline (Extract → Transform → Load)", run_etl_pipeline)

    # ── Stage 2: Feature Engineering ─────────────────────────────────────
    from alphaedge.features.builder import build_feature_matrix, save_feature_matrix
    df = run_stage("Feature Engineering", build_feature_matrix)
    save_feature_matrix(df)

    # ── Stage 3+4: Signal Generation + Backtest ──────────────────────────
    from alphaedge.backtest.runner import run_full_backtest
    results = run_stage("Model Training + Backtesting", run_full_backtest)

    # ── Stage 5: Export ──────────────────────────────────────────────────
    from alphaedge.export import export_all
    run_stage("CSV Export for Tableau", export_all)

    # ── Summary ──────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_total
    log.info("=" * 60)
    log.info("  ALPHAEDGE MASTER PIPELINE — COMPLETE")
    log.info("  Total elapsed time: %.1fs", elapsed)
    log.info("=" * 60)

    if "metrics" in results:
        log.info("  Backtest Results:")
        for k, v in results["metrics"].items():
            log.info("    %-30s: %.4f", k, v)

    print(f"\n✅ Pipeline complete in {elapsed:.1f}s")
    print("   Dashboard:  python -m alphaedge.dashboard.app")
    print("   Exports:    exports/")


if __name__ == "__main__":
    main()
