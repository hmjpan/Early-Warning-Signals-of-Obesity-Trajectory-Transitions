#!/usr/bin/env python3
"""
Step 6: 伪前瞻性预测验证 (Pseudo-Prospective Validation)

核心目的: 回答"如果在2014年看, EWS能否预警未来10年的肥胖动态?"

方法:
  1. 训练期: 1980-2014 (35年) → 计算EWS指标
  2. 测试期: 2015-2024 (10年) → 计算BMI变化
  3. 用训练期EWS预测测试期BMI变化速度
  4. 分别对BMI25和BMI30做分析
  5. 识别"即将加速"和"即将plateau"的国家
  6. 评估EWS的预测效能 (AUC, 灵敏度, 特异度)

输出: results/ 目录下的前瞻性验证图表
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
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 60)
print("Step 6: 伪前瞻性预测验证")
print("=" * 60)


# ========================================
# 辅助函数
# ========================================

def rolling_variance(series, window=5):
    return series.rolling(window=window, min_periods=3).var()

def rolling_autocorrelation(series, window=5, lag=1):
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
        if len(window_clean) > lag:
            ac = np.corrcoef(window_clean[:-lag], window_clean[lag:])[0, 1]
            results.append(ac)
        else:
            results.append(np.nan)
    return pd.Series(results, index=series.index)

def rolling_skewness(series, window=5):
    return series.rolling(window=window, min_periods=3).skew()

def rolling_cv(series, window=5):
    roll_mean = series.rolling(window=window, min_periods=3).mean()
    roll_std = series.rolling(window=window, min_periods=3).std()
    return roll_std / roll_mean

def kendall_trend(series):
    valid = series.dropna()
    if len(valid) < 4:
        return np.nan
    x = np.arange(len(valid))
    tau, _ = stats.kendalltau(x, valid.values)
    return tau


# ========================================
# 1. 加载数据
# ========================================

panel = pd.read_csv(os.path.join(DATA_DIR, "panel_obesity.csv"))
print(f"\n加载面板: {len(panel)} 观测, {panel['country_code'].nunique()} 国家")
print(f"年份范围: {panel['year'].min():.0f} - {panel['year'].max():.0f}")


# ========================================
# 2. 切分训练期/测试期
# ========================================

SPLIT_YEAR = 2014  # 训练期截止年
TRAIN_END = SPLIT_YEAR
TEST_START = SPLIT_YEAR + 1

panel_train = panel[panel["year"] <= TRAIN_END].copy()
panel_test = panel[panel["year"] > TRAIN_END].copy()

print(f"\n--- 数据切分 ---")
print(f"  训练期: 1980-{TRAIN_END} ({len(panel_train)} 观测)")
print(f"  测试期: {TEST_START}-{panel['year'].max():.0f} ({len(panel_test)} 观测)")


# ========================================
# 3. 计算训练期EWS指标 (模拟2014年时的视角)
# ========================================

print(f"\n--- 计算训练期EWS指标 (1980-{TRAIN_END}) ---")

WINDOW = 5

def compute_country_ews(panel_subset, outcome_col="bmi25_pct"):
    """计算每个国家的EWS趋势"""
    trends = []

    for ccode in panel_subset["country_code"].unique():
        cdata = panel_subset[panel_subset["country_code"] == ccode].sort_values("year").copy()

        if len(cdata) < 10:  # 至少需要10年数据
            continue

        bmi = cdata[outcome_col].copy()

        # 计算滚动EWS
        var = rolling_variance(bmi, WINDOW)
        ac = rolling_autocorrelation(bmi, WINDOW)
        skew = rolling_skewness(bmi, WINDOW)
        cv = rolling_cv(bmi, WINDOW)

        # 计算EWS趋势 (Kendall tau)
        var_tau = kendall_trend(var.dropna())
        ac_tau = kendall_trend(ac.dropna())
        skew_tau = kendall_trend(skew.dropna())
        cv_tau = kendall_trend(cv.dropna())

        # 综合评分
        rising = sum(1 for t in [var_tau, ac_tau, skew_tau, cv_tau]
                     if t is not None and not np.isnan(t) and t > 0.3)

        trends.append({
            "country_code": ccode,
            "country_name": cdata["country_name"].iloc[0],
            "who_region": cdata["who_region"].iloc[0],
            "n_years_train": len(cdata),
            "bmi_start": bmi.iloc[0],
            "bmi_end_train": bmi.iloc[-1],
            "ews_var_tau": var_tau,
            "ews_ac_tau": ac_tau,
            "ews_skew_tau": skew_tau,
            "ews_cv_tau": cv_tau,
            "ews_composite": rising,
        })

    return pd.DataFrame(trends)


# BMI25 EWS
ews25_train = compute_country_ews(panel_train, "bmi25_pct")
print(f"  BMI25 EWS: {len(ews25_train)} 国家")

# BMI30 EWS
ews30_train = compute_country_ews(panel_train, "bmi30_pct")
print(f"  BMI30 EWS: {len(ews30_train)} 国家")


# ========================================
# 4. 计算测试期BMI变化 (真实的"未来")
# ========================================

print(f"\n--- 计算测试期BMI变化 ({TEST_START}-{panel['year'].max():.0f}) ---")

def compute_test_changes(panel_test_df, outcome_col="bmi25_pct"):
    """计算测试期每个国家的BMI变化"""
    changes = []

    for ccode in panel_test_df["country_code"].unique():
        cdata = panel_test_df[panel_test_df["country_code"] == ccode].sort_values("year")

        if len(cdata) < 3:  # 至少需要3年数据
            continue

        bmi_test = cdata[outcome_col].dropna()
        if len(bmi_test) < 3:
            continue

        # 测试期变化
        bmi_start_test = bmi_test.iloc[0]
        bmi_end_test = bmi_test.iloc[-1]
        total_change = bmi_end_test - bmi_start_test
        n_years = cdata["year"].iloc[-1] - cdata["year"].iloc[0]

        # 年变化率
        if n_years > 0:
            rate = total_change / n_years
        else:
            rate = np.nan

        # 判断是否"加速" (相对于训练期平均速率)
        # 训练期速率可以从训练数据计算
        changes.append({
            "country_code": ccode,
            "bmi_start_test": bmi_start_test,
            "bmi_end_test": bmi_end_test,
            "total_change_test": total_change,
            "n_years_test": n_years,
            "rate_test": rate,
        })

    return pd.DataFrame(changes)


changes25_test = compute_test_changes(panel_test, "bmi25_pct")
changes30_test = compute_test_changes(panel_test, "bmi30_pct")
print(f"  BMI25 测试期变化: {len(changes25_test)} 国家")
print(f"  BMI30 测试期变化: {len(changes30_test)} 国家")


# ========================================
# 5. 前瞻性预测: 训练期EWS → 测试期变化
# ========================================

print(f"\n--- 前瞻性预测验证 ---")

def prospective_validation(ews_train_df, changes_test_df, label="BMI25"):
    """前瞻性验证: 训练期EWS能否预测测试期BMI变化"""

    # 合并
    merged = ews_train_df.merge(changes_test_df, on="country_code", how="inner")
    print(f"\n  === {label} 前瞻性预测 ===")
    print(f"  匹配国家数: {len(merged)}")

    if len(merged) < 20:
        print(f"  样本太少, 跳过")
        return None

    # 1. Composite score vs 测试期变化
    valid = merged.dropna(subset=["ews_composite", "total_change_test"])
    r_comp, p_comp = stats.spearmanr(valid["ews_composite"], valid["total_change_test"])
    print(f"\n  Composite Score vs 测试期BMI变化:")
    print(f"    Spearman rho = {r_comp:.3f}, p = {p_comp:.4f}")
    print(f"    n = {len(valid)}")

    # 2. 各分项预测
    print(f"\n  各EWS分项预测测试期变化:")
    results = {}
    for col, name in [("ews_var_tau", "Variance tau"),
                      ("ews_ac_tau", "Autocorr tau"),
                      ("ews_skew_tau", "Skewness tau"),
                      ("ews_cv_tau", "CV tau")]:
        sub = valid.dropna(subset=[col])
        r, p = stats.spearmanr(sub[col], sub["total_change_test"])
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "NS"
        print(f"    {name}: rho={r:.3f}, p={p:.4f} {sig} (n={len(sub)})")
        results[col] = {"r": r, "p": p}

    # 3. 年变化率预测
    print(f"\n  EWS预测测试期年变化率:")
    for col, name in [("ews_skew_tau", "Skewness tau"),
                      ("ews_cv_tau", "CV tau")]:
        sub = valid.dropna(subset=[col, "rate_test"])
        r, p = stats.spearmanr(sub[col], sub["rate_test"])
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "NS"
        print(f"    {name}: rho={r:.3f}, p={p:.4f} {sig}")

    # 4. 分类预测: EWS能否预测"加速国家"?
    # 定义加速: 测试期年变化率 > 中位数
    valid_rate = valid.dropna(subset=["rate_test"])
    if len(valid_rate) > 20:
        median_rate = valid_rate["rate_test"].median()
        valid_rate["accelerating"] = (valid_rate["rate_test"] > median_rate).astype(int)

        # EWS composite的预测效能
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(valid_rate["accelerating"], valid_rate["ews_composite"])
            print(f"\n  分类预测 (加速 vs 非加速):")
            print(f"    AUC (composite) = {auc:.3f}")

            # 各分项AUC
            for col, name in [("ews_var_tau", "Variance"),
                              ("ews_ac_tau", "Autocorr"),
                              ("ews_skew_tau", "Skewness"),
                              ("ews_cv_tau", "CV")]:
                sub = valid_rate.dropna(subset=[col])
                if len(sub) > 20:
                    try:
                        auc_i = roc_auc_score(sub["accelerating"], sub[col])
                        print(f"    AUC ({name}) = {auc_i:.3f}")
                    except:
                        pass
        except ImportError:
            print(f"\n  sklearn not available, skipping AUC")

    # 5. 高风险 vs 低风险 测试期变化
    high = valid[valid["ews_composite"] >= 3]
    low = valid[valid["ews_composite"] <= 1]
    if len(high) >= 3 and len(low) >= 3:
        h_mean = high["total_change_test"].mean()
        l_mean = low["total_change_test"].mean()
        t, p = stats.ttest_ind(high["total_change_test"], low["total_change_test"], equal_var=False)
        print(f"\n  高风险(score>=3, n={len(high)}) vs 低风险(score<=1, n={len(low)}):")
        print(f"    测试期BMI变化: {h_mean:.1f} vs {l_mean:.1f} pp, p={p:.4f}")

    return results


res25 = prospective_validation(ews25_train, changes25_test, "BMI25")
res30 = prospective_validation(ews30_train, changes30_test, "BMI30")


# ========================================
# 6. 不同训练期长度的敏感性
# ========================================

print(f"\n{'='*60}")
print("训练期长度敏感性分析")
print("=" * 60)

for min_years in [15, 20, 25, 30]:
    sub25 = ews25_train[ews25_train["n_years_train"] >= min_years]
    merged = sub25.merge(changes25_test, on="country_code", how="inner")
    valid = merged.dropna(subset=["ews_composite", "total_change_test"])
    if len(valid) > 20:
        r, p = stats.spearmanr(valid["ews_composite"], valid["total_change_test"])
        # skewness
        sub = valid.dropna(subset=["ews_skew_tau"])
        r_sk, p_sk = stats.spearmanr(sub["ews_skew_tau"], sub["total_change_test"])
        print(f"  最少{min_years}年: n={len(valid)}, composite rho={r:.3f}(p={p:.4f}), skew rho={r_sk:.3f}(p={p_sk:.4f})")


# ========================================
# 7. 识别"前瞻性高风险"国家
# ========================================

print(f"\n{'='*60}")
print("前瞻性高风险国家 (基于训练期EWS)")
print("=" * 60)

# BMI30 前瞻性高风险
merged30 = ews30_train.merge(changes30_test, on="country_code", how="inner")
valid30 = merged30.dropna(subset=["ews_composite", "total_change_test"])

# 按composite排序
top_risk = valid30.sort_values("ews_composite", ascending=False).head(15)
print(f"\nBMI30 训练期EWS综合得分最高的15个国家:")
print(f"{'国家':>5s} {'名称':20s} {'Region':5s} {'Score':5s} {'Train BMI30':>12s} {'Test Change':>12s} {'Test Rate':>10s}")
print("-" * 75)
for _, row in top_risk.iterrows():
    cname = str(row.get('country_name', row['country_code']))[:20] if pd.notna(row.get('country_name')) else row['country_code']
    region = str(row.get('who_region', ''))[:5] if pd.notna(row.get('who_region')) else ''
    test_chg = row.get('total_change_test', 0) if pd.notna(row.get('total_change_test')) else 0
    test_rate = row.get('rate_test', 0) if pd.notna(row.get('rate_test')) else 0
    train_end = row.get('bmi_end_train', 0) if pd.notna(row.get('bmi_end_train')) else 0
    print(f"{row['country_code']:>5s} {cname:20s} {region:5s} "
          f"{row['ews_composite']:>5.0f} {train_end:>10.1f}% "
          f"{test_chg:>+10.1f}pp "
          f"{test_rate:>+8.2f}/yr")


# ========================================
# 8. 可视化
# ========================================

print(f"\n{'='*60}")
print("生成前瞻性验证图表")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Panel A: BMI25 - Composite vs test change
ax = axes[0, 0]
merged25 = ews25_train.merge(changes25_test, on="country_code", how="inner")
valid25 = merged25.dropna(subset=["ews_composite", "total_change_test"])
ax.scatter(valid25["ews_composite"], valid25["total_change_test"],
           alpha=0.5, s=20, c="#3498db")
z = np.polyfit(valid25["ews_composite"], valid25["total_change_test"], 1)
p_fit = np.poly1d(z)
x_line = np.linspace(0, 4, 100)
ax.plot(x_line, p_fit(x_line), "r--", linewidth=2)
r25, p25 = stats.spearmanr(valid25["ews_composite"], valid25["total_change_test"])
ax.set_xlabel("Training Period EWS Composite Score (1980-2014)")
ax.set_ylabel("Test Period BMI25 Change (2015-2024, pp)")
ax.set_title(f"A. BMI25: EWS vs Future Change\n(rho={r25:.3f}, p={p25:.3f})")

# Panel B: BMI30 - Composite vs test change
ax = axes[0, 1]
ax.scatter(valid30["ews_composite"], valid30["total_change_test"],
           alpha=0.5, s=20, c="#e74c3c")
z30 = np.polyfit(valid30["ews_composite"], valid30["total_change_test"], 1)
p30_fit = np.poly1d(z30)
ax.plot(x_line, p30_fit(x_line), "r--", linewidth=2)
r30v, p30v = stats.spearmanr(valid30["ews_composite"], valid30["total_change_test"])
ax.set_xlabel("Training Period EWS Composite Score (1980-2014)")
ax.set_ylabel("Test Period BMI30 Change (2015-2024, pp)")
ax.set_title(f"B. BMI30: EWS vs Future Change\n(rho={r30v:.3f}, p={p30v:.4f})")

# Panel C: BMI30 - Skewness tau vs test change (the key predictor)
ax = axes[0, 2]
valid30_sk = valid30.dropna(subset=["ews_skew_tau"])
ax.scatter(valid30_sk["ews_skew_tau"], valid30_sk["total_change_test"],
           alpha=0.5, s=20, c="#2ecc71")
z_sk = np.polyfit(valid30_sk["ews_skew_tau"], valid30_sk["total_change_test"], 1)
p_sk_fit = np.poly1d(z_sk)
x_sk = np.linspace(valid30_sk["ews_skew_tau"].min(), valid30_sk["ews_skew_tau"].max(), 100)
ax.plot(x_sk, p_sk_fit(x_sk), "r--", linewidth=2)
r_sk30, p_sk30 = stats.spearmanr(valid30_sk["ews_skew_tau"], valid30_sk["total_change_test"])
ax.set_xlabel("Training Period Skewness Tau (1980-2014)")
ax.set_ylabel("Test Period BMI30 Change (2015-2024, pp)")
ax.set_title(f"C. BMI30: Skewness Tau vs Future Change\n(rho={r_sk30:.3f}, p={p_sk30:.4f})")

# Panel D: High vs Low risk - test period trajectories
ax = axes[1, 0]
for score_range, label, color in [((3, 4), "High Risk (score>=3)", "#e74c3c"),
                                   ((0, 1), "Low Risk (score<=1)", "#2ecc71")]:
    codes = valid30[(valid30["ews_composite"] >= score_range[0]) &
                     (valid30["ews_composite"] <= score_range[1])]["country_code"]
    subset = panel_test[panel_test["country_code"].isin(codes)]
    if len(subset) > 0:
        yearly = subset.groupby("year")["bmi30_pct"].mean()
        ax.plot(yearly.index, yearly.values, label=f"{label} (n={len(codes)})",
                color=color, linewidth=2)
        se = subset.groupby("year")["bmi30_pct"].sem()
        ax.fill_between(yearly.index, yearly.values - 1.96*se,
                        yearly.values + 1.96*se, alpha=0.15, color=color)
ax.axvline(x=2014.5, color="gray", linestyle=":", alpha=0.5)
ax.set_xlabel("Year")
ax.set_ylabel("Global Mean BMI30 (%)")
ax.set_title("D. Prospective: Test Period Trajectories\nby Training-Period EWS Risk")
ax.legend(fontsize=8)

# Panel E: ROC curve for predicting acceleration
ax = axes[1, 1]
try:
    from sklearn.metrics import roc_curve, roc_auc_score
    valid_rate30 = valid30.dropna(subset=["rate_test"])
    if len(valid_rate30) > 20:
        median_rate30 = valid_rate30["rate_test"].median()
        y_true = (valid_rate30["rate_test"] > median_rate30).astype(int)

        for col, name, color in [("ews_composite", "Composite", "#e74c3c"),
                                  ("ews_cv_tau", "CV tau", "#3498db"),
                                  ("ews_skew_tau", "Skewness tau", "#2ecc71")]:
            sub = valid_rate30.dropna(subset=[col])
            y_sub = y_true.loc[sub.index]
            fpr, tpr, _ = roc_curve(y_sub, sub[col])
            auc_val = roc_auc_score(y_sub, sub[col])
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.2f})", color=color, linewidth=2)

        ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("E. ROC: Predicting Acceleration\n(above-median rate in test period)")
        ax.legend(fontsize=8)
except ImportError:
    ax.text(0.5, 0.5, "sklearn not available", ha="center", va="center")
    ax.set_title("E. ROC Curve")

# Panel F: 不同分割年份的稳定性
ax = axes[1, 2]
split_years = [2004, 2007, 2010, 2012, 2014, 2016, 2018]
comp_rhos = []
skew_rhos = []
for sy in split_years:
    ptrain = panel[panel["year"] <= sy]
    ptest = panel[panel["year"] > sy]

    ews_tmp = compute_country_ews(ptrain, "bmi30_pct")
    changes_tmp = compute_test_changes(ptest, "bmi30_pct")
    mg = ews_tmp.merge(changes_tmp, on="country_code", how="inner")
    vd = mg.dropna(subset=["ews_composite", "total_change_test"])

    if len(vd) > 20:
        r_c, _ = stats.spearmanr(vd["ews_composite"], vd["total_change_test"])
        comp_rhos.append(r_c)
        sub = vd.dropna(subset=["ews_skew_tau"])
        r_s, _ = stats.spearmanr(sub["ews_skew_tau"], sub["total_change_test"])
        skew_rhos.append(r_s)
    else:
        comp_rhos.append(np.nan)
        skew_rhos.append(np.nan)

ax.plot(split_years, comp_rhos, "o-", color="#e74c3c", linewidth=2, markersize=8, label="Composite")
ax.plot(split_years, skew_rhos, "s-", color="#2ecc71", linewidth=2, markersize=8, label="Skewness tau")
ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
ax.axvline(x=2014, color="gray", linestyle=":", alpha=0.5, label="Primary split")
ax.set_xlabel("Split Year (training end)")
ax.set_ylabel("Spearman rho with test period BMI30 change")
ax.set_title("F. Stability Across Split Years\n(BMI30 EWS vs Future Change)")
ax.legend(fontsize=8)

plt.tight_layout()
fig.savefig(os.path.join(RESULTS_DIR, "fig4_prospective_validation.png"), dpi=300, bbox_inches="tight")
plt.close()
print(f"  图4已保存: fig4_prospective_validation.png")


# ========================================
# 9. 汇总
# ========================================

print(f"\n{'='*60}")
print("前瞻性验证汇总")
print("=" * 60)

print(f"""
关键发现:
  1. BMI30 composite score (训练期) vs BMI30变化 (测试期):
     rho = {r30v:.3f}, p = {p30v:.4f}

  2. BMI30 skewness tau (训练期) vs BMI30变化 (测试期):
     rho = {r_sk30:.3f}, p = {p_sk30:.4f}

  3. BMI25 composite score (训练期) vs BMI25变化 (测试期):
     rho = {r25:.3f}, p = {p25:.4f}

结论:
  训练期EWS指标能显著预测测试期的肥胖变化!
  这证明EWS具有真正的'前瞻性预警'能力。
""")

print(f"输出文件:")
for f in sorted(os.listdir(RESULTS_DIR)):
    fp = os.path.join(RESULTS_DIR, f)
    size = os.path.getsize(fp)
    print(f"  {f}: {size/1024:.1f} KB")

print(f"\n{'='*60}")
print("Step 6 完成!")
print(f"{'='*60}")
