# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # Notebook 1: EDA & Feature Engineering
#
# ## AlphaEdge: Multi-Factor Stock Alpha Generation & Risk Platform
#
# This notebook performs exploratory data analysis on the AlphaEdge
# feature matrix and visualises the full feature construction pipeline.
#
# ### ⚠️ Synthetic Data Disclaimer
#
# **Important**: Some fundamental data rows in this dataset are **synthetic**.
# The `is_synthetic` column in `fact_fundamentals` (and carried forward into
# the feature matrix) indicates which rows were generated using
# sector-specific statistical distributions rather than sourced from live
# financial data feeds. This is necessary because yfinance's `.info` endpoint
# provides limited fundamental coverage.
#
# **How to interpret:**
# - `is_synthetic = False` → Real data from yfinance
# - `is_synthetic = True`  → Generated from sector-calibrated distributions
#
# All downstream models and analyses should be aware of this distinction.
# Filter on `is_synthetic == False` for analyses requiring only real data.

# %%
import sys
sys.path.insert(0, "..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

plt.style.use("dark_background")
sns.set_palette("husl")
plt.rcParams.update({"font.family": "sans-serif", "font.size": 12, "figure.figsize": (14, 8)})

# %%
# Load the feature matrix
df = pd.read_parquet("../data/feature_matrix.parquet")
print(f"Feature matrix: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Tickers: {df['ticker'].nunique()}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"\nColumns:\n{sorted(df.columns.tolist())}")

# %%
# Synthetic data breakdown
if "is_synthetic" in df.columns:
    synth_counts = df["is_synthetic"].value_counts()
    print("\nSynthetic vs Real fundamental data:")
    print(synth_counts)
    print(f"Synthetic %: {synth_counts.get(True, 0) / len(df) * 100:.1f}%")

# %% [markdown]
# ## 1. Distribution Analysis

# %%
# Distribution of key features
fig, axes = plt.subplots(3, 4, figsize=(20, 12))
features = ["rsi_14", "macd_line", "bb_width", "volume_zscore",
            "momentum_5d", "momentum_20d", "momentum_60d", "dist_52w_high",
            "pe_ratio", "vix", "yield_curve_spread", "target"]

for ax, feat in zip(axes.flat, features):
    if feat in df.columns:
        df[feat].dropna().hist(bins=50, ax=ax, alpha=0.8, edgecolor="none")
        ax.set_title(feat, fontsize=11, fontweight="bold")
        ax.axvline(df[feat].median(), color="red", linestyle="--", alpha=0.7)
plt.suptitle("Feature Distributions (red line = median)", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("../data/eda_distributions.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Correlation Heatmap

# %%
# Correlation heatmap of key features with target
numeric_cols = df.select_dtypes(include=[np.number]).columns
key_features = [c for c in ["rsi_14", "macd_line", "macd_histogram", "bb_width",
                "volume_zscore", "momentum_5d", "momentum_20d", "momentum_60d",
                "dist_52w_high", "pe_ratio", "pe_sector_relative",
                "earnings_surprise_pct", "vix", "yield_curve_spread",
                "sentiment_proxy", "rolling_vol_20d", "target"]
                if c in numeric_cols]

corr = df[key_features].corr()

fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig("../data/eda_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Outlier Detection

# %%
# IQR-based outlier detection
outlier_summary = []
for col in key_features:
    if col == "target":
        continue
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_summary.append({
        "feature": col,
        "Q1": Q1, "Q3": Q3, "IQR": IQR,
        "n_outliers": n_outliers,
        "pct_outliers": n_outliers / len(df) * 100,
    })

outlier_df = pd.DataFrame(outlier_summary).sort_values("pct_outliers", ascending=False)
print("Outlier Detection (IQR method):")
print(outlier_df.to_string(index=False))

# %%
# Box plots for outlier visualization
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
box_features = ["rsi_14", "momentum_20d", "volume_zscore", "bb_width",
                "pe_ratio", "vix", "dist_52w_high", "target"]
for ax, feat in zip(axes.flat, box_features):
    if feat in df.columns:
        df[feat].dropna().plot.box(ax=ax, patch_artist=True,
                                    boxprops=dict(facecolor="#58a6ff", alpha=0.6))
        ax.set_title(feat, fontsize=11, fontweight="bold")
plt.suptitle("Box Plots — Outlier Visualization", fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("../data/eda_boxplots.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Target Variable Analysis

# %%
# Target distribution and time-series behavior
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

df["target"].dropna().hist(bins=80, ax=axes[0], alpha=0.8, color="#58a6ff")
axes[0].set_title("Target Distribution", fontweight="bold")
axes[0].axvline(0, color="red", linestyle="--")

# Target over time (average)
df_time = df.groupby("date")["target"].mean()
axes[1].plot(df_time.index, df_time.values, alpha=0.7, color="#3fb950", linewidth=0.8)
axes[1].set_title("Average Target Over Time", fontweight="bold")
axes[1].tick_params(axis="x", rotation=45)

# Target by sector
if "sector" in df.columns:
    df.boxplot(column="target", by="sector", ax=axes[2], rot=45)
    axes[2].set_title("Target by Sector", fontweight="bold")
    plt.suptitle("")

plt.tight_layout()
plt.savefig("../data/eda_target_analysis.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
print("\n✅ EDA notebook complete. Key findings:")
print(f"  - Feature matrix: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"  - Target (fwd 20d risk-adj return) mean: {df['target'].mean():.4f}")
print(f"  - Target std: {df['target'].std():.4f}")
if "is_synthetic" in df.columns:
    print(f"  - Synthetic fundamental rows: {df['is_synthetic'].sum():,}")
