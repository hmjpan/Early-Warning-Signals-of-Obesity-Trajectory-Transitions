#!/usr/bin/env python3
"""
Step 2: 数据清洗与面板构建
功能：
  1. 清洗WHO BMI数据，提取both-sex和分性别时间序列
  2. 计算BMI年度变化率 (ΔBMI/Δt)
  3. 合并World Bank指标
  4. 构建最终面板数据集 (country × year)
输出：data/panel_obesity.csv
"""

import pandas as pd
import numpy as np
import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")

print("=" * 60)
print("Step 2: 数据清洗与面板构建")
print("=" * 60)


# ========================================
# 1. 加载原始数据
# ========================================

print("\n--- 1. 加载原始数据 ---")

# WHO BMI ≥25
bmi25 = pd.read_csv(os.path.join(DATA_DIR, "raw_who_bmi25.csv"))
print(f"WHO BMI≥25: {len(bmi25)} 条, {bmi25['country_code'].nunique()} 国家")

# WHO BMI ≥30
bmi30 = pd.read_csv(os.path.join(DATA_DIR, "raw_who_bmi30.csv"))
print(f"WHO BMI≥30: {len(bmi30)} 条, {bmi30['country_code'].nunique()} 国家")

# WHO Life Expectancy
le = pd.read_csv(os.path.join(DATA_DIR, "raw_who_life_expectancy.csv"))
print(f"WHO Life Expectancy: {len(le)} 条, {le['country_code'].nunique()} 国家")

# World Bank indicators
wb = pd.read_csv(os.path.join(DATA_DIR, "raw_wb_indicators.csv"))
print(f"World Bank: {len(wb)} 条, {wb['indicator_code'].nunique()} 个指标")


# ========================================
# 2. 清洗WHO BMI数据
# ========================================

print("\n--- 2. 清洗WHO BMI数据 ---")

def clean_who_bmi(df, indicator_label):
    """清洗WHO BMI数据"""
    # 只保留有数值的记录
    df = df.dropna(subset=["value"])
    df = df[df["value"] > 0]  # 排除异常值

    # 确保类型正确
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    # 按国家和性别筛选
    both_sex = df[df["sex"] == "SEX_BTSX"].copy()
    male = df[df["sex"] == "SEX_MLE"].copy()
    female = df[df["sex"] == "SEX_FMLE"].copy()

    print(f"  {indicator_label}:")
    print(f"    双性别: {len(both_sex)} 条, {both_sex['country_code'].nunique()} 国家")
    print(f"    男性:   {len(male)} 条")
    print(f"    女性:   {len(female)} 条")

    return both_sex, male, female


bmi25_both, bmi25_m, bmi25_f = clean_who_bmi(bmi25, "BMI≥25")
bmi30_both, bmi30_m, bmi30_f = clean_who_bmi(bmi30, "BMI≥30")


# ========================================
# 3. 构建BMI面板
# ========================================

print("\n--- 3. 构建BMI面板数据 ---")

def build_country_panel(bmi_both_df, bmi30_both_df):
    """构建国家-年份面板"""

    # 以BMI25为基础
    panel = bmi_both_df[["country_code", "country_name", "who_region",
                         "year", "value"]].copy()
    panel.columns = ["country_code", "country_name", "who_region",
                     "year", "bmi25_pct"]

    # 合并BMI30
    bmi30_slim = bmi30_both_df[["country_code", "year", "value"]].copy()
    bmi30_slim.columns = ["country_code", "year", "bmi30_pct"]
    panel = panel.merge(bmi30_slim, on=["country_code", "year"], how="left")

    # 排序
    panel = panel.sort_values(["country_code", "year"]).reset_index(drop=True)

    print(f"  面板大小: {len(panel)} 行 × {panel['country_code'].nunique()} 国家")
    print(f"  年份范围: {panel['year'].min():.0f} - {panel['year'].max():.0f}")

    return panel


panel = build_country_panel(bmi25_both, bmi30_both)


# ========================================
# 4. 计算BMI变化率（关键变量）
# ========================================

print("\n--- 4. 计算BMI变化率 ---")

def compute_change_rates(panel_df):
    """计算每个国家的BMI变化率"""

    panel_df = panel_df.sort_values(["country_code", "year"])

    # 时间差（年）
    panel_df["dt"] = panel_df.groupby("country_code")["year"].diff()

    # BMI25变化量
    panel_df["dbmi25"] = panel_df.groupby("country_code")["bmi25_pct"].diff()

    # BMI25年变化率（百分点/年）
    panel_df["dbmi25_per_year"] = panel_df["dbmi25"] / panel_df["dt"]

    # BMI30变化率
    panel_df["dbmi30"] = panel_df.groupby("country_code")["bmi30_pct"].diff()
    panel_df["dbmi30_per_year"] = panel_df["dbmi30"] / panel_df["dt"]

    # 标记加速事件（年变化率 > 中位数 + 1SD 视为"加速"）
    valid_rates = panel_df["dbmi25_per_year"].dropna()
    threshold_accel = valid_rates.mean() + valid_rates.std()
    panel_df["acceleration_event"] = (panel_df["dbmi25_per_year"] > threshold_accel).astype(int)

    print(f"  BMI25年变化率统计:")
    print(f"    均值: {valid_rates.mean():.3f} 百分点/年")
    print(f"    标准差: {valid_rates.std():.3f}")
    print(f"    中位数: {valid_rates.median():.3f}")
    print(f"    加速阈值: {threshold_accel:.3f} 百分点/年")
    print(f"    加速事件数: {panel_df['acceleration_event'].sum()}")

    return panel_df, threshold_accel


panel, accel_threshold = compute_change_rates(panel)


# ========================================
# 5. 合并World Bank指标
# ========================================

print("\n--- 5. 合并World Bank指标 ---")

# 将WB数据转为宽表格式
wb_pivot = wb.pivot_table(
    index=["country_code", "year"],
    columns="indicator_code",
    values="value",
    aggfunc="first"
).reset_index()

# 标准化列名
col_map = {
    "NY.GDP.PCAP.CD": "gdp_pc",
    "SP.URB.TOTL.IN.ZS": "urbanization_pct",
    "SH.XPD.CHEX.GD.ZS": "health_exp_pct_gdp",
    "SP.POP.65UP.TO.ZS": "pop65plus_pct",
    "SL.UEM.TOTL.ZS": "unemployment_pct",
    "SE.XPD.TOTL.GD.ZS": "edu_exp_pct_gdp",
    "SH.IMM.MEAS": "immunization_measles_pct",
    "SP.DYN.IMRT.IN": "infant_mortality",
    "AG.PRD.FOOD.XD": "food_production_idx",
}
wb_pivot = wb_pivot.rename(columns=col_map)

# 合并到主面板
# 先确保year是整数
panel["year"] = panel["year"].astype(int)
wb_pivot["year"] = wb_pivot["year"].astype(int)

panel_merged = panel.merge(wb_pivot, on=["country_code", "year"], how="left")

print(f"  合并后: {len(panel_merged)} 行")
wb_cols = [c for c in col_map.values() if c in panel_merged.columns]
for col in wb_cols:
    non_null = panel_merged[col].notna().sum()
    print(f"    {col}: {non_null} 非空 ({non_null/len(panel_merged)*100:.1f}%)")


# ========================================
# 6. 合并Life Expectancy
# ========================================

print("\n--- 6. 合并Life Expectancy ---")

le_slim = le[le["sex"] == "SEX_BTSX"][["country_code", "year", "value"]].copy()
le_slim.columns = ["country_code", "year", "life_expectancy"]
le_slim["year"] = pd.to_numeric(le_slim["year"], errors="coerce").astype(int)

panel_merged = panel_merged.merge(le_slim, on=["country_code", "year"], how="left")
non_null_le = panel_merged["life_expectancy"].notna().sum()
print(f"  Life Expectancy: {non_null_le} 非空 ({non_null_le/len(panel_merged)*100:.1f}%)")


# ========================================
# 7. 最终数据质量报告
# ========================================

print("\n--- 7. 数据质量报告 ---")

# 每个国家有多少时间点
timepoints = panel_merged.groupby("country_code")["year"].count()
print(f"  国家数: {panel_merged['country_code'].nunique()}")
print(f"  总观测数: {len(panel_merged)}")
print(f"  每国时间点数:")
print(f"    中位数: {timepoints.median():.0f}")
print(f"    均值:   {timepoints.mean():.1f}")
print(f"    最少:   {timepoints.min()}")
print(f"    最多:   {timepoints.max()}")

# 数据完整性
print(f"\n  BMI≥25 非空率: {panel_merged['bmi25_pct'].notna().mean()*100:.1f}%")
print(f"  BMI≥30 非空率: {panel_merged['bmi30_pct'].notna().mean()*100:.1f}%")
print(f"  GDP 非空率:    {panel_merged['gdp_pc'].notna().mean()*100:.1f}%")
print(f"  城市化 非空率: {panel_merged['urbanization_pct'].notna().mean()*100:.1f}%")

# 排除时间点数太少的国家
min_timepoints = 5
valid_countries = timepoints[timepoints >= min_timepoints].index
panel_final = panel_merged[panel_merged["country_code"].isin(valid_countries)].copy()

print(f"\n  排除时间点数<{min_timepoints}的国家后:")
print(f"    保留: {panel_final['country_code'].nunique()} 国家, {len(panel_final)} 观测")


# ========================================
# 8. 保存面板数据
# ========================================

print("\n--- 8. 保存面板数据 ---")

output_path = os.path.join(DATA_DIR, "panel_obesity.csv")
panel_final.to_csv(output_path, index=False, encoding="utf-8")
print(f"  已保存: {output_path}")

# 保存加速阈值供后续使用
meta = {
    "acceleration_threshold": accel_threshold,
    "n_countries": int(panel_final["country_code"].nunique()),
    "n_observations": len(panel_final),
    "year_range": [int(panel_final["year"].min()), int(panel_final["year"].max())],
    "min_timepoints_per_country": min_timepoints,
}
meta_path = os.path.join(DATA_DIR, "panel_metadata.json")
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)
print(f"  元数据: {meta_path}")

# 打印前5行样本
print(f"\n--- 样本数据（前5行）---")
print(panel_final.head().to_string(index=False))

print(f"\n{'='*60}")
print("Step 2 完成!")
print(f"{'='*60}")
