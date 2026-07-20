#!/usr/bin/env python3
"""
Step 7: 国家个案深度分析 - EWS时间序列可视化

选择:
  1. 前瞻性高风险国家 (训练期EWS高, 测试期加速)
  2. 低风险国家 (训练期EWS低, 测试期稳定)
  3. "假阳性" (训练期EWS高, 但测试期未加速)
  4. "假阴性" (训练期EWS低, 但测试期意外加速)
"""

import pandas as pd
import numpy as np
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
except:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
RESULTS_DIR = os.path.join(os.path.dirname(BASE_DIR), "results")

panel = pd.read_csv(os.path.join(DATA_DIR, "panel_obesity.csv"))

def rolling_variance(s, w=5): return s.rolling(window=w, min_periods=3).var()
def rolling_autocorr(s, w=5, lag=1):
    results = []
    values = s.values
    for i in range(len(values)):
        if i < w-1: results.append(np.nan); continue
        wd = values[i-w+1:i+1]
        v = ~np.isnan(wd)
        if v.sum() < 4: results.append(np.nan); continue
        wc = wd[v]
        if len(wc) > lag:
            results.append(np.corrcoef(wc[:-lag], wc[lag:])[0,1])
        else: results.append(np.nan)
    return pd.Series(results, index=s.index)
def rolling_skewness(s, w=5): return s.rolling(window=w, min_periods=3).skew()
def rolling_cv(s, w=5):
    return s.rolling(window=w, min_periods=3).std() / s.rolling(window=w, min_periods=3).mean()

# 选择代表性国家
# 用BMI25前瞻性分析来选
# 训练期EWS + 测试期变化
countries_to_plot = {
    "BRA": {"title": "Brazil", "reason": "High EWS → Accelerated", "color": "#e74c3c"},
    "IDN": {"title": "Indonesia", "reason": "High EWS → Accelerated", "color": "#e67e22"},
    "USA": {"title": "United States", "reason": "Moderate EWS → Plateau", "color": "#3498db"},
    "GBR": {"title": "United Kingdom", "reason": "Moderate EWS → Plateau", "color": "#2ecc71"},
}

fig, axes = plt.subplots(len(countries_to_plot), 2, figsize=(16, 4*len(countries_to_plot)))

for idx, (ccode, info) in enumerate(countries_to_plot.items()):
    cdata = panel[panel["country_code"] == ccode].sort_values("year").copy()

    if len(cdata) < 10:
        continue

    bmi = cdata["bmi25_pct"].copy()
    var = rolling_variance(bmi, 5)
    ac = rolling_autocorr(bmi, 5)
    skew = rolling_skewness(bmi, 5)
    cv = rolling_cv(bmi, 5)

    years = cdata["year"].values

    # Left panel: BMI trend + variance EWS
    ax1 = axes[idx, 0]
    ax1b = ax1.twinx()

    ax1.plot(years, bmi.values, color="#2c3e50", linewidth=2.5, label="BMI>=25%", zorder=3)
    ax1.set_ylabel("BMI>=25 Prevalence (%)", color="#2c3e50", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="#2c3e50")

    # Variance EWS
    valid_var = ~np.isnan(var.values)
    ax1b.fill_between(years[valid_var], 0, var.values[valid_var],
                      alpha=0.3, color="#e74c3c", label="Variance")
    ax1b.set_ylabel("Variance (EWS)", color="#e74c3c", fontsize=11)
    ax1b.tick_params(axis="y", labelcolor="#e74c3c")

    # Split line
    ax1.axvline(x=2014.5, color="gray", linestyle="--", alpha=0.7, linewidth=1.5)
    ax1.text(2014.5, ax1.get_ylim()[1]*0.95, "Train | Test", ha="center", fontsize=9, color="gray")

    ax1.set_xlabel("Year", fontsize=11)
    ax1.set_title(f"{info['title']} ({ccode}): {info['reason']}", fontsize=12, fontweight="bold")

    # Legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

    # Right panel: Multiple EWS indicators
    ax2 = axes[idx, 1]

    # Normalize each EWS to 0-1 for comparison
    def normalize(s):
        vmin, vmax = s.min(), s.max()
        if vmax > vmin:
            return (s - vmin) / (vmax - vmin)
        return s * 0

    norm_var = normalize(var)
    norm_ac = normalize(ac)
    norm_skew = normalize(skew)
    norm_cv = normalize(cv)

    ax2.plot(years, norm_var.values, color="#e74c3c", linewidth=1.5, alpha=0.8, label="Variance")
    ax2.plot(years, norm_ac.values, color="#3498db", linewidth=1.5, alpha=0.8, label="Autocorrelation")
    ax2.plot(years, norm_skew.values, color="#2ecc71", linewidth=1.5, alpha=0.8, label="Skewness")
    ax2.plot(years, norm_cv.values, color="#9b59b6", linewidth=1.5, alpha=0.8, label="CV")

    ax2.axvline(x=2014.5, color="gray", linestyle="--", alpha=0.7, linewidth=1.5)
    ax2.set_xlabel("Year", fontsize=11)
    ax2.set_ylabel("Normalized EWS (0-1)", fontsize=11)
    ax2.set_title(f"EWS Indicators Over Time", fontsize=12)
    ax2.legend(fontsize=9, loc="upper left")
    ax2.set_ylim(-0.05, 1.05)

plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig5_country_case_studies.png"), dpi=300, bbox_inches="tight")
plt.close()
print("fig5_country_case_studies.png saved")

# 打印关键国家的前瞻性数据
print("\nKey country prospective data:")
for ccode in ["BRA", "IDN", "USA", "GBR", "ZWE", "UKR", "NGA", "CHN"]:
    cd = panel[panel["country_code"]==ccode].sort_values("year")
    bmi = cd["bmi25_pct"]
    var = rolling_variance(bmi, 5)

    # 训练期
    train = cd[cd["year"] <= 2014]
    test = cd[cd["year"] > 2014]

    train_bmi = train["bmi25_pct"]
    test_bmi = test["bmi25_pct"]

    train_var = var[:len(train)]
    from scipy import stats as st
    var_tau = st.kendalltau(np.arange(len(train_var.dropna())), train_var.dropna().values)[0] if len(train_var.dropna()) > 4 else np.nan

    train_change = train_bmi.iloc[-1] - train_bmi.iloc[0]
    test_change = test_bmi.iloc[-1] - test_bmi.iloc[0] if len(test_bmi) > 1 else 0
    total_change = bmi.iloc[-1] - bmi.iloc[0]

    print(f"  {ccode}: Train BMI change={train_change:+.1f}, Test change={test_change:+.1f}, "
          f"Total={total_change:+.1f}, Var_tau={var_tau:.3f if not np.isnan(var_tau) else 'N/A'}")
