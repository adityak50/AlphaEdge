# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Notebook 3: Advanced Models + SHAP Explainability
#
# ## LightGBM (Primary) + XGBoost Comparison with SHAP
#
# Walk-forward expanding window CV for both models, followed by
# comprehensive SHAP analysis for model explainability.

# %%
import sys
sys.path.insert(0, "..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
import xgboost as xgb
import shap
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings("ignore")

plt.style.use("dark_background")
plt.rcParams.update({"font.family": "sans-serif", "font.size": 12})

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

# %% [markdown]
# ## Walk-Forward CV for LightGBM and XGBoost

# %%
def walk_forward_advanced(df, feature_cols, target_col, min_train_months=12):
    """Walk-forward CV for LightGBM and XGBoost simultaneously."""
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")
    months = sorted(df["month"].unique())

    lgb_results, xgb_results = [], []
    last_lgb, last_xgb = None, None
    last_X_test, last_y_test = None, None

    for i in range(min_train_months, len(months)):
        train_months = months[:i]
        test_month = months[i]

        train_mask = df["month"].isin(train_months)
        test_mask = df["month"] == test_month

        X_train = df.loc[train_mask, feature_cols].copy()
        y_train = df.loc[train_mask, target_col].copy()
        X_test = df.loc[test_mask, feature_cols].copy()
        y_test = df.loc[test_mask, target_col].copy()

        valid_train = X_train.notna().all(axis=1) & y_train.notna()
        valid_test = X_test.notna().all(axis=1) & y_test.notna()

        X_train, y_train = X_train[valid_train], y_train[valid_train]
        X_test, y_test = X_test[valid_test], y_test[valid_test]

        if len(X_train) < 50 or len(X_test) < 5:
            continue

        # LightGBM
        lgb_model = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            num_leaves=31, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.1, random_state=42, verbose=-1
        )
        lgb_model.fit(X_train, y_train)
        lgb_preds = lgb_model.predict(X_test)

        # XGBoost
        xgb_model = xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.1, random_state=42, verbosity=0
        )
        xgb_model.fit(X_train, y_train)
        xgb_preds = xgb_model.predict(X_test)

        for preds, results, model_name in [
            (lgb_preds, lgb_results, "LightGBM"),
            (xgb_preds, xgb_results, "XGBoost"),
        ]:
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            mae = mean_absolute_error(y_test, preds)
            ic, _ = spearmanr(y_test, preds)
            results.append({"month": str(test_month), "rmse": rmse, "mae": mae, "rank_ic": ic})

        last_lgb, last_xgb = lgb_model, xgb_model
        last_X_test, last_y_test = X_test, y_test

    return lgb_results, xgb_results, last_lgb, last_xgb, last_X_test, last_y_test

lgb_results, xgb_results, lgb_model, xgb_model, X_test, y_test = walk_forward_advanced(
    df, FEATURE_COLS, TARGET
)

lgb_df = pd.DataFrame(lgb_results)
xgb_df = pd.DataFrame(xgb_results)

print("LightGBM — Avg RMSE: {:.4f}, Avg Rank IC: {:.4f}".format(
    lgb_df["rmse"].mean(), lgb_df["rank_ic"].mean()))
print("XGBoost  — Avg RMSE: {:.4f}, Avg Rank IC: {:.4f}".format(
    xgb_df["rmse"].mean(), xgb_df["rank_ic"].mean()))

# %% [markdown]
# ## Model Comparison Table

# %%
comparison = pd.DataFrame({
    "Model": ["LightGBM", "XGBoost"],
    "Avg RMSE": [lgb_df["rmse"].mean(), xgb_df["rmse"].mean()],
    "Avg MAE": [lgb_df["mae"].mean(), xgb_df["mae"].mean()],
    "Avg Rank IC": [lgb_df["rank_ic"].mean(), xgb_df["rank_ic"].mean()],
    "Best RMSE": [lgb_df["rmse"].min(), xgb_df["rmse"].min()],
    "Best Rank IC": [lgb_df["rank_ic"].max(), xgb_df["rank_ic"].max()],
    "CV Method": ["Walk-Forward Expanding"] * 2,
})
print("\n📊 Full Model Comparison:")
print(comparison.to_string(index=False))

# %% [markdown]
# ## SHAP Explainability Analysis

# %%
# SHAP Summary Plot (LightGBM)
print("Computing SHAP values for LightGBM …")
explainer = shap.TreeExplainer(lgb_model)
X_sample = X_test.head(500) if len(X_test) > 500 else X_test
shap_values = explainer.shap_values(X_sample)

fig, ax = plt.subplots(figsize=(12, 8))
shap.summary_plot(shap_values, X_sample, show=False, max_display=20)
plt.title("SHAP Summary Plot — LightGBM", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/shap_summary_lgb.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# SHAP Bar Plot (global feature importance)
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, max_display=20)
plt.title("SHAP Feature Importance (Bar) — LightGBM", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/shap_bar_lgb.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## SHAP Force Plots — Individual Predictions

# %%
# Force plot for the prediction with highest signal
idx_max = np.argmax(lgb_model.predict(X_sample))
print(f"Analysing prediction #{idx_max} (highest predicted signal)")
print(f"Predicted: {lgb_model.predict(X_sample)[idx_max]:.4f}")
print(f"Actual:    {y_test.iloc[idx_max] if idx_max < len(y_test) else 'N/A'}")

shap.initjs()
force_plot = shap.force_plot(
    explainer.expected_value,
    shap_values[idx_max],
    X_sample.iloc[idx_max],
    matplotlib=True,
    show=False,
)
plt.title(f"SHAP Force Plot — Highest Signal Prediction", fontsize=12)
plt.tight_layout()
plt.savefig("../data/shap_force_max.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Force plot for the prediction with lowest signal
idx_min = np.argmin(lgb_model.predict(X_sample))
print(f"Analysing prediction #{idx_min} (lowest predicted signal)")

force_plot = shap.force_plot(
    explainer.expected_value,
    shap_values[idx_min],
    X_sample.iloc[idx_min],
    matplotlib=True,
    show=False,
)
plt.title(f"SHAP Force Plot — Lowest Signal Prediction", fontsize=12)
plt.tight_layout()
plt.savefig("../data/shap_force_min.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
print("\n✅ Advanced models notebook complete.")
print(comparison.to_string(index=False))
