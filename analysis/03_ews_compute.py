#!/usr/bin/env python3
"""
Step 3: 计算早期预警信号 (Early Warning Signals, EWS)

基于复杂系统理论，计算以下指标（滚动窗口法）：
  1. 方差 (Variance) - 系统波动增大 = 恢复力下降
  2. 自相关 AC(1) (Autocorrelation) - 记忆效应增强 = 临界减速
  3. 偏度 (Skewness) - 分布不对称 = 即将跨越阈值
  4. 变异系数 CV - 标准化波动
  5. 趋势 (Kendall's tau) - 单调上升/下降

对每个国家的BMI时间序列计算上述指标的滚动值。
如果EWS指标持续上升（Kendall τ > 0），表明国家接近临界点。

输出: data/ews_indicators.csv
"""

import pandas as pd
import numpy as np
from scipy import stats
import os
import json
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")

print("=" * 60)
print("Step 3: 计算早期预警信号 (EWS)")
print("=" * 60)


# ========================================
# 1. 加载面板数据
# ========================================

panel = pd.read_csv(os.path.join(DATA_DIR, "panel_obesity.csv"))
print(f"\n加载面板: {len(panel)} 行, "
      f"{panel['country_code'].nunique()} 国家")


# ========================================
# 2. 定义EWS计算函数
# ========================================

def rolling_variance(series, window=5):
    """滚动方差"""
    return series.rolling(window=window, min_periods=3).var()

def rolling_autocorrelation(series, window=5, lag=1):
    """滚动一阶自相关系数"""
    results = []
    values = series.values
    for i in range(len(values)):
        if i < window - 1:
            results.append(np.nan)
            continue
        window_data = values[i-window+1:i+1]
        valid = ~np.isnan(window_data)
        if valid.sum() < 4:
            results.append(np.nan)
            continue
        window_clean = window_data[valid]
        if len(window_clean) < 4:
            results.append(np.nan)
            continue
        # 计算lag-1自相关
        if len(window_clean) > lag:
            ac = np.corrcoef(window_clean[:-lag], window_clean[lag:])[0, 1]
            results.append(ac)
        else:
            results.append(np.nan)
    return pd.Series(results, index=series.index)

def rolling_skewness(series, window=5):
    """滚动偏度"""
    return series.rolling(window=window, min_periods=3).skew()

def rolling_cv(series, window=5):
    """滚动变异系数 (CV = SD / Mean)"""
    roll_mean = series.rolling(window=window, min_periods=3).mean()
    roll_std = series.rolling(window=window, min_periods=3).std()
    return roll_std / roll_mean

def kendall_trend(series):
    """Kendall趋势检验 - 返回tau统计量"""
    valid = series.dropna()
    if len(valid) < 4:
        return np.nan
    x = np.arange(len(valid))
    tau, p_value = stats.kendalltau(x, valid.values)
    return tau


# ========================================
# 3. 对每个国家计算EWS
# ========================================

print("\n--- 计算各国EWS指标 ---")

WINDOW = 5  # 滚动窗口大小

all_ews = []

countries = sorted(panel["country_code"].unique())
print(f"  处理 {len(countries)} 个国家...")

for idx, ccode in enumerate(countries):
    if (idx + 1) % 20 == 0:
        print(f"    已处理 {idx+1}/{len(countries)}...")

    country_data = panel[panel["country_code"] == ccode].sort_values("year").copy()

    if len(country_data) < 5:
        continue

    bmi = country_data["bmi25_pct"].copy()
    bmi30 = country_data.get("bmi30_pct", pd.Series(dtype=float)).copy()

    # 计算EWS指标
    ews = pd.DataFrame({
        "country_code": country_data["country_code"].values,
        "country_name": country_data["country_name"].values,
        "who_region": country_data["who_region"].values,
        "year": country_data["year"].values,
        "bmi25_pct": bmi.values,
        "bmi30_pct": bmi30.values if len(bmi30) > 0 else np.nan,
        "ews_variance": rolling_variance(bmi, WINDOW).values,
        "ews_autocorr": rolling_autocorrelation(bmi, WINDOW).values,
        "ews_skewness": rolling_skewness(bmi, WINDOW).values,
        "ews_cv": rolling_cv(bmi, WINDOW).values,
    })

    all_ews.append(ews)


# 合并所有国家的EWS
ews_all = pd.concat(all_ews, ignore_index=True)
print(f"\n  EWS数据: {len(ews_all)} 行, "
      f"{ews_all['country_code'].nunique()} 国家")


# ========================================
# 4. 计算EWS趋势（关键步骤）
# ========================================

print("\n--- 计算EWS趋势 (Kendall τ) ---")

ews_trends = []

for ccode in countries:
    country_ews = ews_all[ews_all["country_code"] == ccode].copy()

    if len(country_ews) < 5:
        continue

    # 对每个EWS指标计算Kendall趋势
    trend_row = {
        "country_code": ccode,
        "country_name": country_ews["country_name"].iloc[0],
        "who_region": country_ews["who_region"].iloc[0],
        "n_years": len(country_ews),
        "bmi25_start": country_ews["bmi25_pct"].iloc[0],
        "bmi25_end": country_ews["bmi25_pct"].iloc[-1],
        "bmi25_total_change": country_ews["bmi25_pct"].iloc[-1] - country_ews["bmi25_pct"].iloc[0],
    }

    for ews_col in ["ews_variance", "ews_autocorr", "ews_skewness", "ews_cv"]:
        tau = kendall_trend(country_ews[ews_col].dropna())
        trend_row[f"{ews_col}_tau"] = tau

        # 判断是否显著上升（τ > 0.3 视为"强上升信号"）
        trend_row[f"{ews_col}_rising"] = 1 if (tau is not None and tau > 0.3) else 0

    # 综合EWS得分：计算EWS指标中"上升"的数量
    rising_count = sum(1 for col in ["ews_variance", "ews_autocorr",
                                     "ews_skewness", "ews_cv"]
                       if trend_row.get(f"{col}_rising", 0) == 1)
    trend_row["ews_composite_score"] = rising_count  # 0-4
    trend_row["high_ews_risk"] = 1 if rising_count >= 3 else 0  # ≥3个EWS上升 = 高风险

    ews_trends.append(trend_row)

ews_trends_df = pd.DataFrame(ews_trends)

print(f"\n  国家EWS趋势汇总:")
print(f"    总国家数: {len(ews_trends_df)}")
print(f"    EWS综合得分分布:")
for score in range(5):
    n = (ews_trends_df["ews_composite_score"] == score).sum()
    pct = n / len(ews_trends_df) * 100
    print(f"      得分={score}: {n} 国家 ({pct:.1f}%)")

print(f"\n    高风险国家 (≥3个EWS上升): {ews_trends_df['high_ews_risk'].sum()}")

# 高风险国家列表
high_risk = ews_trends_df[ews_trends_df["high_ews_risk"] == 1].sort_values(
    "bmi25_total_change", ascending=False
)
print(f"\n--- 高风险国家列表 (前20) ---")
for _, row in high_risk.head(20).iterrows():
    print(f"  {row['country_code']} ({row['country_name'][:20]:20s}) | "
          f"BMI25: {row['bmi25_start']:.1f}→{row['bmi25_end']:.1f}% | "
          f"EWS得分: {row['ews_composite_score']}/4 | "
          f"Region: {row['who_region']}")


# ========================================
# 5. 保存EWS结果
# ========================================

print("\n--- 保存EWS结果 ---")

# 保存滚动EWS数据
ews_path = os.path.join(DATA_DIR, "ews_indicators.csv")
ews_all.to_csv(ews_path, index=False, encoding="utf-8")
print(f"  滚动EWS: {ews_path} ({len(ews_all)} 行)")

# 保存EWS趋势汇总
trends_path = os.path.join(DATA_DIR, "ews_trends.csv")
ews_trends_df.to_csv(trends_path, index=False, encoding="utf-8")
print(f"  EWS趋势: {trends_path} ({len(ews_trends_df)} 行)")


# ========================================
# 6. 关键统计
# ========================================

print("\n--- EWS关键统计 ---")

# EWS与BMI总变化的相关性
valid = ews_trends_df.dropna(subset=["ews_variance_tau", "bmi25_total_change"])
if len(valid) > 10:
    r_var, p_var = stats.pearsonr(valid["ews_variance_tau"], valid["bmi25_total_change"])
    r_ac, p_ac = stats.pearsonr(valid["ews_autocorr_tau"], valid["bmi25_total_change"])
    r_comp, p_comp = stats.pearsonr(valid["ews_composite_score"], valid["bmi25_total_change"])

    print(f"  方差趋势τ vs BMI总变化: r={r_var:.3f}, p={p_var:.4f}")
    print(f"  自相关趋势τ vs BMI总变化: r={r_ac:.3f}, p={p_ac:.4f}")
    print(f"  综合EWS得分 vs BMI总变化: r={r_comp:.3f}, p={p_comp:.4f}")

# WHO区域分布
print(f"\n  高风险国家按WHO区域分布:")
region_dist = high_risk.groupby("who_region").size().sort_values(ascending=False)
for region, count in region_dist.items():
    print(f"    {region}: {count} 国家")

print(f"\n{'='*60}")
print("Step 3 完成!")
print(f"{'='*60}")
