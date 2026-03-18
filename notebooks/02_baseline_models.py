# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Notebook 2: Baseline Models
#
# ## Walk-Forward Expanding Window Cross-Validation
#
# **Important**: We use walk-forward (expanding window) cross-validation,
# NOT random train/test split. This is time-series data — random splitting
# would introduce look-ahead bias and invalidate the results.
#
# Models:
# 1. Linear Regression (Ridge)
# 2. Random Forest Regressor

# %%
import sys
sys.path.insert(0, "..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")

plt.style.use("dark_background")
plt.rcParams.update({"font.family": "sans-serif", "font.size": 12, "figure.figsize": (14, 8)})

# %%
df = pd.read_parquet("../data/feature_matrix.parquet")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

FEATURE_COLS = [
    "rsi_14", "macd_line", "macd_signal", "macd_histogram",
    "bb_width", "volume_zscore", "momentum_5d", "momentum_20d", "momentum_60d",
    "dist_52w_high", "pe_ratio", "forward_pe", "earnings_surprise_pct",
    "earnings_surprise_mag", "pe_sector_relative", "revenue_growth_qoq",
    "debt_to_equity", "vix", "yield_curve_spread",
    "sentiment_proxy", "daily_return", "rolling_vol_20d",
]
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]
TARGET = "target"

print(f"Features: {len(FEATURE_COLS)}")
print(f"Rows: {len(df):,}")

# %% [markdown]
# ## Walk-Forward Expanding Window CV

# %%
def walk_forward_cv(df, model_class, model_params, feature_cols, target_col,
                    min_train_months=12):
    """Walk-forward expanding window cross-validation."""
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")
    months = sorted(df["month"].unique())

    results = []

    for i in range(min_train_months, len(months)):
        train_months = months[:i]
        test_month = months[i]

        train_mask = df["month"].isin(train_months)
        test_mask = df["month"] == test_month

        X_train = df.loc[train_mask, feature_cols].copy()
        y_train = df.loc[train_mask, target_col].copy()
        X_test = df.loc[test_mask, feature_cols].copy()
        y_test = df.loc[test_mask, target_col].copy()

        # Drop NaN
        valid_train = X_train.notna().all(axis=1) & y_train.notna()
        valid_test = X_test.notna().all(axis=1) & y_test.notna()

        X_train, y_train = X_train[valid_train], y_train[valid_train]
        X_test, y_test = X_test[valid_test], y_test[valid_test]

        if len(X_train) < 50 or len(X_test) < 5:
            continue

        model = model_class(**model_params)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        ic, _ = spearmanr(y_test, preds)

        results.append({
            "month": str(test_month),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "rmse": rmse,
            "mae": mae,
            "rank_ic": ic,
            "model": model,
        })

    return results


# %%
# Ridge Regression
print("=" * 60)
print("  Model 1: Ridge Regression")
print("=" * 60)
ridge_results = walk_forward_cv(
    df, Ridge, {"alpha": 1.0}, FEATURE_COLS, TARGET
)
ridge_metrics = pd.DataFrame([{k: v for k, v in r.items() if k != "model"} for r in ridge_results])
print(f"\nMonths tested: {len(ridge_metrics)}")
print(f"Avg RMSE: {ridge_metrics['rmse'].mean():.4f}")
print(f"Avg MAE:  {ridge_metrics['mae'].mean():.4f}")
print(f"Avg Rank IC: {ridge_metrics['rank_ic'].mean():.4f}")

# %%
# Random Forest
print("=" * 60)
print("  Model 2: Random Forest")
print("=" * 60)
rf_results = walk_forward_cv(
    df, RandomForestRegressor,
    {"n_estimators": 100, "max_depth": 8, "random_state": 42, "n_jobs": -1},
    FEATURE_COLS, TARGET
)
rf_metrics = pd.DataFrame([{k: v for k, v in r.items() if k != "model"} for r in rf_results])
print(f"\nMonths tested: {len(rf_metrics)}")
print(f"Avg RMSE: {rf_metrics['rmse'].mean():.4f}")
print(f"Avg MAE:  {rf_metrics['mae'].mean():.4f}")
print(f"Avg Rank IC: {rf_metrics['rank_ic'].mean():.4f}")

# %% [markdown]
# ## Model Comparison

# %%
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

# RMSE over time
axes[0].plot(ridge_metrics["month"], ridge_metrics["rmse"], label="Ridge", alpha=0.8)
axes[0].plot(rf_metrics["month"], rf_metrics["rmse"], label="Random Forest", alpha=0.8)
axes[0].set_title("RMSE Over Time (Walk-Forward)", fontweight="bold")
axes[0].legend()
axes[0].tick_params(axis="x", rotation=45)

# MAE over time
axes[1].plot(ridge_metrics["month"], ridge_metrics["mae"], label="Ridge", alpha=0.8)
axes[1].plot(rf_metrics["month"], rf_metrics["mae"], label="Random Forest", alpha=0.8)
axes[1].set_title("MAE Over Time", fontweight="bold")
axes[1].legend()
axes[1].tick_params(axis="x", rotation=45)

# Rank IC over time
axes[2].plot(ridge_metrics["month"], ridge_metrics["rank_ic"], label="Ridge", alpha=0.8)
axes[2].plot(rf_metrics["month"], rf_metrics["rank_ic"], label="Random Forest", alpha=0.8)
axes[2].axhline(0, color="red", linestyle="--", alpha=0.5)
axes[2].set_title("Rank IC Over Time", fontweight="bold")
axes[2].legend()
axes[2].tick_params(axis="x", rotation=45)

plt.suptitle("Baseline Model Comparison — Walk-Forward CV", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/baseline_model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Feature Importance (Random Forest)

# %%
# Feature importance from last RF model
last_rf = rf_results[-1]["model"]
importances = pd.Series(last_rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
importances.tail(20).plot.barh(ax=ax, color="#58a6ff", edgecolor="none")
ax.set_title("Random Forest Feature Importance (Top 20)", fontsize=14, fontweight="bold")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("../data/rf_feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Summary table
summary = pd.DataFrame({
    "Model": ["Ridge Regression", "Random Forest"],
    "Avg RMSE": [ridge_metrics["rmse"].mean(), rf_metrics["rmse"].mean()],
    "Avg MAE": [ridge_metrics["mae"].mean(), rf_metrics["mae"].mean()],
    "Avg Rank IC": [ridge_metrics["rank_ic"].mean(), rf_metrics["rank_ic"].mean()],
    "CV Method": ["Walk-Forward Expanding", "Walk-Forward Expanding"],
})
print("\n✅ Model Comparison Summary:")
print(summary.to_string(index=False))
