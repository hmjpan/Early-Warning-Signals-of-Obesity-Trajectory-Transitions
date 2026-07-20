#!/usr/bin/env python3
"""
Step 4: 统计分析与可视化

功能：
  1. EWS指标的描述统计
  2. EWS与BMI变化的相关性分析
  3. 高风险国家的空间分布图
  4. 典型国家的EWS时间序列图
  5. 面板回归（EWS与社会经济因素的关系）
  6. 稳健性检验

输出: results/ 目录下的图片和表格
"""

import pandas as pd
import numpy as np
from scipy import stats
import os
import json
import warnings
warnings.filterwarnings("ignore")

# 设置中文字体（matplotlib）
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# 尝试设置中文字体
try:
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
except:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
RESULTS_DIR = os.path.join(os.path.dirname(BASE_DIR), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 60)
print("Step 4: 统计分析与可视化")
print("=" * 60)


# ========================================
# 1. 加载数据
# ========================================

ews_trends = pd.read_csv(os.path.join(DATA_DIR, "ews_trends.csv"))
ews_indicators = pd.read_csv(os.path.join(DATA_DIR, "ews_indicators.csv"))
panel = pd.read_csv(os.path.join(DATA_DIR, "panel_obesity.csv"))

print(f"\n加载数据:")
print(f"  EWS趋势: {len(ews_trends)} 国家")
print(f"  EWS指标: {len(ews_indicators)} 观测")
print(f"  面板数据: {len(panel)} 观测")


# ========================================
# 2. 描述统计
# ========================================

print("\n--- 2. 描述统计 ---")

# EWS趋势的描述统计
ews_cols = ["ews_variance_tau", "ews_autocorr_tau", "ews_skewness_tau",
            "ews_cv_tau", "ews_composite_score"]
desc = ews_trends[ews_cols].describe()
print("\nEWS Kendall τ 统计:")
print(desc.round(3).to_string())

print(f"\nBMI变化统计:")
print(f"  BMI≥25 总变化: 均值={ews_trends['bmi25_total_change'].mean():.1f}, "
      f"SD={ews_trends['bmi25_total_change'].std():.1f}")

# 按WHO区域分组
print(f"\n按WHO区域分组统计:")
for region in sorted(ews_trends["who_region"].dropna().unique()):
    subset = ews_trends[ews_trends["who_region"] == region]
    print(f"  {region}: n={len(subset)}, "
          f"BMI25变化={subset['bmi25_total_change'].mean():.1f}, "
          f"EWS得分={subset['ews_composite_score'].mean():.1f}")


# ========================================
# 3. 相关性分析
# ========================================

print("\n--- 3. 相关性分析 ---")

valid = ews_trends.dropna(subset=["ews_composite_score", "bmi25_total_change"])
print(f"  有效样本: {len(valid)} 国家")

# Pearson相关
r_pearson, p_pearson = stats.pearsonr(valid["ews_composite_score"],
                                       valid["bmi25_total_change"])
print(f"  Pearson: EWS综合得分 vs BMI变化: r={r_pearson:.3f}, p={p_pearson:.4f}")

# Spearman相关
r_spearman, p_spearman = stats.spearmanr(valid["ews_composite_score"],
                                          valid["bmi25_total_change"])
print(f"  Spearman: EWS综合得分 vs BMI变化: ρ={r_spearman:.3f}, p={p_spearman:.4f}")

# 各EWS分项与BMI变化的相关
for col in ["ews_variance_tau", "ews_autocorr_tau", "ews_skewness_tau", "ews_cv_tau"]:
    sub = valid.dropna(subset=[col, "bmi25_total_change"])
    r, p = stats.spearmanr(sub[col], sub["bmi25_total_change"])
    print(f"  {col}: ρ={r:.3f}, p={p:.4f} (n={len(sub)})")


# ========================================
# 4. 图1: EWS综合得分分布图
# ========================================

print("\n--- 4. 生成图表 ---")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 4a. EWS综合得分分布
ax = axes[0, 0]
score_dist = ews_trends["ews_composite_score"].value_counts().sort_index()
colors = ["#2ecc71", "#f39c12", "#e74c3c", "#8e44ad", "#c0392b"]
bars = ax.bar(score_dist.index, score_dist.values, color=colors[:len(score_dist)])
ax.set_xlabel("EWS Composite Score (0-4)")
ax.set_ylabel("Number of Countries")
ax.set_title("A. Distribution of EWS Composite Scores\nacross Countries")
for bar, val in zip(bars, score_dist.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            str(val), ha="center", fontsize=10)

# 4b. EWS得分 vs BMI总变化散点图
ax = axes[0, 1]
valid_plot = ews_trends.dropna(subset=["ews_composite_score", "bmi25_total_change"])
region_colors = {
    "AFR": "#e74c3c", "AMR": "#3498db", "EMR": "#f39c12",
    "EUR": "#2ecc71", "SEAR": "#9b59b6", "WPR": "#1abc9c"
}
for region, color in region_colors.items():
    mask = valid_plot["who_region"] == region
    if mask.any():
        ax.scatter(valid_plot.loc[mask, "ews_composite_score"],
                   valid_plot.loc[mask, "bmi25_total_change"],
                   c=color, label=region, alpha=0.6, s=30)
ax.set_xlabel("EWS Composite Score")
ax.set_ylabel("Total BMI≥25 Change (percentage points, 1980-2024)")
ax.set_title("B. EWS Score vs Obesity Change by WHO Region")
ax.legend(fontsize=8)
# 添加回归线
z = np.polyfit(valid_plot["ews_composite_score"], valid_plot["bmi25_total_change"], 1)
p = np.poly1d(z)
x_line = np.linspace(0, 4, 100)
ax.plot(x_line, p(x_line), "k--", alpha=0.5, linewidth=2)

# 4c. BMI变化轨迹（按EWS风险分组）
ax = axes[1, 0]
high_risk_codes = ews_trends[ews_trends["high_ews_risk"] == 1]["country_code"]
low_risk_codes = ews_trends[ews_trends["high_ews_risk"] == 0]["country_code"]

for label, codes, color in [("High EWS Risk", high_risk_codes, "#e74c3c"),
                             ("Low EWS Risk", low_risk_codes, "#2ecc71")]:
    subset = panel[panel["country_code"].isin(codes)]
    yearly = subset.groupby("year")["bmi25_pct"].mean()
    ax.plot(yearly.index, yearly.values, label=label, color=color, linewidth=2)
    # 添加置信带
    yearly_se = subset.groupby("year")["bmi25_pct"].sem()
    ax.fill_between(yearly.index,
                    yearly.values - 1.96*yearly_se,
                    yearly.values + 1.96*yearly_se,
                    alpha=0.15, color=color)

ax.set_xlabel("Year")
ax.set_ylabel("Global Mean BMI≥25 (%)")
ax.set_title("C. Obesity Trajectories: High vs Low EWS Risk Countries")
ax.legend()

# 4d. WHO区域风险热力图
ax = axes[1, 1]
region_risk = ews_trends.groupby("who_region").agg({
    "high_ews_risk": "mean",
    "ews_composite_score": "mean",
    "bmi25_total_change": "mean",
    "country_code": "count"
}).rename(columns={"country_code": "n_countries"})
region_risk = region_risk.sort_values("high_ews_risk", ascending=True)

y_pos = range(len(region_risk))
bars = ax.barh(y_pos, region_risk["high_ews_risk"] * 100,
               color=[region_colors.get(r, "#333") for r in region_risk.index])
ax.set_yticks(y_pos)
ax.set_yticklabels([f"{r} (n={region_risk.loc[r, 'n_countries']})"
                     for r in region_risk.index])
ax.set_xlabel("Proportion of High-Risk Countries (%)")
ax.set_title("D. Proportion of High EWS Risk Countries\nby WHO Region")
for bar, val in zip(bars, region_risk["high_ews_risk"] * 100):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
            f"{val:.1f}%", va="center", fontsize=9)

plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig1_ews_overview.png"), dpi=300, bbox_inches="tight")
plt.close()
print("  图1已保存: fig1_ews_overview.png")


# ========================================
# 5. 图2: 典型国家EWS时间序列
# ========================================

# 选择代表性国家：高EWS风险 + 不同区域
high_risk_countries = ews_trends[ews_trends["high_ews_risk"] == 1].sort_values(
    "bmi25_total_change", ascending=False
)

# 选择4个典型国家
selected_codes = []
for region in ["AFR", "SEAR", "AMR", "WPR"]:
    region_high = high_risk_countries[high_risk_countries["who_region"] == region]
    if len(region_high) > 0:
        selected_codes.append(region_high.iloc[0]["country_code"])
    else:
        # 如果没有高风险国家，选该地区BMI变化最大的
        region_all = ews_trends[ews_trends["who_region"] == region].sort_values(
            "bmi25_total_change", ascending=False
        )
        if len(region_all) > 0:
            selected_codes.append(region_all.iloc[0]["country_code"])

# 如果选不够4个，补充
if len(selected_codes) < 4:
    remaining = ews_trends.nlargest(4 - len(selected_codes), "ews_composite_score")
    for _, row in remaining.iterrows():
        if row["country_code"] not in selected_codes:
            selected_codes.append(row["country_code"])
            if len(selected_codes) >= 4:
                break

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, (ccode, ax) in enumerate(zip(selected_codes[:4], axes.flatten())):
    country_ews = ews_indicators[ews_indicators["country_code"] == ccode].sort_values("year")
    country_name = country_ews["country_name"].iloc[0] if len(country_ews) > 0 else ccode

    # 上：BMI趋势
    ax1 = ax.twinx()
    color_bmi = "#2c3e50"
    color_var = "#e74c3c"

    ax.plot(country_ews["year"], country_ews["bmi25_pct"],
            color=color_bmi, linewidth=2, marker="o", markersize=3, label="BMI≥25%")
    ax.set_ylabel("BMI≥25 (%)", color=color_bmi)
    ax.tick_params(axis="y", labelcolor=color_bmi)

    # 下：方差EWS
    valid_var = country_ews.dropna(subset=["ews_variance"])
    if len(valid_var) > 0:
        ax1.fill_between(valid_var["year"], 0, valid_var["ews_variance"],
                         alpha=0.3, color=color_var, label="Variance")
        ax1.set_ylabel("Variance (EWS)", color=color_var)
        ax1.tick_params(axis="y", labelcolor=color_var)

    ax.set_xlabel("Year")
    risk_label = "HIGH RISK" if ccode in high_risk_countries["country_code"].values else "LOW RISK"
    ax.set_title(f"{country_name} ({ccode}) - {risk_label}")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax1.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig2_country_examples.png"), dpi=300, bbox_inches="tight")
plt.close()
print("  图2已保存: fig2_country_examples.png")


# ========================================
# 6. 图3: 全球EWS风险地图（文本版）
# ========================================

print("\n--- 生成全球风险地图数据 ---")

risk_map = ews_trends[["country_code", "country_name", "who_region",
                        "ews_composite_score", "high_ews_risk",
                        "bmi25_start", "bmi25_end", "bmi25_total_change"]].copy()
risk_map = risk_map.sort_values(["who_region", "ews_composite_score"], ascending=[True, False])
risk_map.to_csv(os.path.join(RESULTS_DIR, "global_risk_map.csv"), index=False)

print(f"  高风险国家列表:")
high = risk_map[risk_map["high_ews_risk"] == 1]
for _, row in high.iterrows():
    print(f"    {row['country_code']:5s} {row['country_name'][:25]:25s} "
          f"BMI: {row['bmi25_start']:.1f}→{row['bmi25_end']:.1f}% "
          f"(Δ={row['bmi25_total_change']:.1f}) "
          f"EWS={row['ews_composite_score']}/4")

print(f"\n  高风险国家总数: {len(high)}")


# ========================================
# 7. 表1: 基线特征比较（高vs低EWS风险国家）
# ========================================

print("\n--- 7. 表1: 高vs低EWS风险国家比较 ---")

# 合并面板数据中的WB指标
latest_wb = panel.dropna(subset=["gdp_pc"]).groupby("country_code").last().reset_index()
latest_wb = latest_wb[["country_code", "gdp_pc", "urbanization_pct",
                        "health_exp_pct_gdp", "pop65plus_pct"]]

compare = ews_trends.merge(latest_wb, on="country_code", how="left")

high_risk_group = compare[compare["high_ews_risk"] == 1]
low_risk_group = compare[compare["high_ews_risk"] == 0]

print(f"\n{'变量':<25s} {'高风险(n=%d)' % len(high_risk_group):<20s} "
      f"{'低风险(n=%d)' % len(low_risk_group):<20s} {'p值':<10s}")
print("-" * 75)

for col, label in [("bmi25_total_change", "BMI≥25 Total Change"),
                   ("bmi25_start", "BMI≥25 Baseline"),
                   ("gdp_pc", "GDP per capita (USD)"),
                   ("urbanization_pct", "Urbanization (%)"),
                   ("health_exp_pct_gdp", "Health Exp (% GDP)"),
                   ("pop65plus_pct", "Population 65+ (%)")]:
    h = high_risk_group[col].dropna()
    l = low_risk_group[col].dropna()
    if len(h) > 2 and len(l) > 2:
        h_mean, h_std = h.mean(), h.std()
        l_mean, l_std = l.mean(), l.std()
        # t-test
        t_stat, p_val = stats.ttest_ind(h, l, equal_var=False)
        print(f"{label:<25s} {h_mean:>8.1f} (±{h_std:.1f})   "
              f"{l_mean:>8.1f} (±{l_std:.1f})   {p_val:.4f}")


# ========================================
# 8. 补充分析: BMI加速事件的时序特征
# ========================================

print("\n--- 8. BMI加速事件时序特征 ---")

# 在面板数据中识别加速事件
panel_sorted = panel.sort_values(["country_code", "year"])
panel_sorted["dbmi25"] = panel_sorted.groupby("country_code")["bmi25_pct"].diff()
panel_sorted["dt"] = panel_sorted.groupby("country_code")["year"].diff()
panel_sorted["dbmi25_rate"] = panel_sorted["dbmi25"] / panel_sorted["dt"]

# 定义加速事件：年变化率 > 75th percentile
valid_rates = panel_sorted["dbmi25_rate"].dropna()
accel_threshold = valid_rates.quantile(0.75)
panel_sorted["accel_event"] = (panel_sorted["dbmi25_rate"] > accel_threshold).astype(int)

print(f"  加速阈值: {accel_threshold:.3f} 百分点/年 (75th percentile)")
print(f"  加速事件数: {panel_sorted['accel_event'].sum()}")

# 加速事件前的EWS信号
# 对于每个加速事件，检查前2-3个时间点的EWS值
accel_events = panel_sorted[panel_sorted["accel_event"] == 1].copy()
print(f"  有加速事件的国家: {accel_events['country_code'].nunique()}")

# 保存
panel_sorted.to_csv(os.path.join(DATA_DIR, "panel_with_accel.csv"), index=False)
print(f"  已保存带加速标记的面板: panel_with_accel.csv")


# ========================================
# 9. 汇总统计输出
# ========================================

print("\n" + "=" * 60)
print("分析结果汇总")
print("=" * 60)

print(f"\n研究样本:")
print(f"  国家数: {ews_trends['country_code'].nunique()}")
print(f"  年份跨度: {panel['year'].min():.0f} - {panel['year'].max():.0f}")
print(f"  总观测数: {len(panel)}")

print(f"\n主要发现:")
print(f"  高风险国家数: {ews_trends['high_ews_risk'].sum()}")
print(f"  EWS综合得分与BMI变化的Spearman相关: ρ={r_spearman:.3f}, p={p_spearman:.4f}")

print(f"\n输出文件:")
for f in os.listdir(RESULTS_DIR):
    filepath = os.path.join(RESULTS_DIR, f)
    size = os.path.getsize(filepath)
    print(f"  {f}: {size/1024:.1f} KB")

print(f"\n{'='*60}")
print("Step 4 完成!")
print(f"{'='*60}")
