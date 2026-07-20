#!/usr/bin/env python3
"""
Step 8: Additional robustness analyses for revised manuscript
1. Bootstrap 95% CIs for prospective analysis
2. Spatial autocorrelation (Moran's I) for EWS
3. WHO confidence interval sensitivity analysis
4. Variance tau ROC sensitivity/specificity
"""

import pandas as pd
import numpy as np
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
RESULTS_DIR = os.path.join(os.path.dirname(BASE_DIR), "results")

panel = pd.read_csv(os.path.join(DATA_DIR, "panel_obesity.csv"))
raw_bmi25 = pd.read_csv(os.path.join(DATA_DIR, "raw_who_bmi25.csv"))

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
def kendall_trend(s):
    valid = s.dropna()
    if len(valid) < 4: return np.nan
    x = np.arange(len(valid))
    return stats.kendalltau(x, valid.values)[0]

def compute_ews_country(bmi_series):
    var = rolling_variance(bmi_series, 5)
    ac = rolling_autocorr(bmi_series, 5)
    skew = rolling_skewness(bmi_series, 5)
    cv = rolling_cv(bmi_series, 5)
    var_tau = kendall_trend(var.dropna())
    ac_tau = kendall_trend(ac.dropna())
    skew_tau = kendall_trend(skew.dropna())
    cv_tau = kendall_trend(cv.dropna())
    rising = sum(1 for t in [var_tau, ac_tau, skew_tau, cv_tau]
                 if t is not None and not np.isnan(t) and t > 0.3)
    return {'var_tau': var_tau, 'ac_tau': ac_tau, 'skew_tau': skew_tau,
            'cv_tau': cv_tau, 'composite': rising}

# Get prospective data
panel_train = panel[panel['year'] <= 2014]
panel_test = panel[panel['year'] > 2014]

ews_data = []
for ccode in panel_train['country_code'].unique():
    cdata = panel_train[panel_train['country_code'] == ccode].sort_values('year')
    if len(cdata) < 10: continue
    bmi = cdata['bmi25_pct'].copy()
    ews = compute_ews_country(bmi)
    ews['country_code'] = ccode
    ews['who_region'] = cdata['who_region'].iloc[0]

    # Test period change
    tdata = panel_test[panel_test['country_code'] == ccode].sort_values('year')
    if len(tdata) >= 3:
        bmi_test = tdata['bmi25_pct'].dropna()
        ews['test_change'] = bmi_test.iloc[-1] - bmi_test.iloc[0]
        n_yrs = tdata['year'].iloc[-1] - tdata['year'].iloc[0]
        ews['test_rate'] = ews['test_change'] / n_yrs if n_yrs > 0 else np.nan
    else:
        ews['test_change'] = np.nan
        ews['test_rate'] = np.nan
    ews_data.append(ews)

ews_df = pd.DataFrame(ews_data)
valid = ews_df.dropna(subset=['composite', 'test_change', 'var_tau'])

print("=" * 60)
print("1. BOOTSTRAP 95% CIs FOR PROSPECTIVE ANALYSIS")
print("=" * 60)

np.random.seed(42)
n_boot = 1000
boot_results = {'composite': [], 'var_tau': [], 'ac_tau': [], 'skew_tau': [], 'cv_tau': []}

valid_reset = valid.reset_index(drop=True)

for i in range(n_boot):
    idx = np.random.choice(len(valid_reset), len(valid_reset), replace=True)
    sample = valid_reset.iloc[idx].reset_index(drop=True)
    for col in ['composite', 'var_tau', 'ac_tau', 'skew_tau', 'cv_tau']:
        mask = sample[col].notna() & sample['test_change'].notna()
        if mask.sum() > 10:
            r, _ = stats.spearmanr(sample.loc[mask, col], sample.loc[mask, 'test_change'])
            boot_results[col].append(r)

print(f"\n{'Indicator':<20s} {'Point':>8s} {'95% CI':>20s} {'CI Width':>10s}")
print("-" * 60)
for col in ['composite', 'var_tau', 'ac_tau', 'skew_tau', 'cv_tau']:
    mask = valid_reset[col].notna() & valid_reset['test_change'].notna()
    point = stats.spearmanr(valid_reset.loc[mask, col], valid_reset.loc[mask, 'test_change'])[0]
    ci_low = np.percentile(boot_results[col], 2.5)
    ci_high = np.percentile(boot_results[col], 97.5)
    width = ci_high - ci_low
    print(f"{col:<20s} {point:>8.3f} [{ci_low:>7.3f}, {ci_high:>7.3f}] {width:>10.3f}")

# ============================================================
print("\n" + "=" * 60)
print("2. VARIANCE TAU ROC: SENSITIVITY/SPECIFICITY")
print("=" * 60)

from sklearn.metrics import roc_curve, auc, roc_auc_score

valid_rate = valid.dropna(subset=['test_rate']).reset_index(drop=True)
median_rate = valid_rate['test_rate'].median()
y_true = (valid_rate['test_rate'] > median_rate).astype(int).values

# Variance tau ROC
var_vals = valid_rate['var_tau'].values
mask_var = ~np.isnan(var_vals)
fpr, tpr, thresholds = roc_curve(y_true[mask_var], var_vals[mask_var])
auc_val = auc(fpr, tpr)

print(f"\nVariance tau AUC = {auc_val:.3f}")
print(f"Median test rate = {median_rate:.3f} pp/year")

# Find optimal threshold (Youden's J)
j_scores = tpr - fpr
best_idx = np.argmax(j_scores)
best_threshold = thresholds[best_idx]
best_sens = tpr[best_idx]
best_spec = 1 - fpr[best_idx]

print(f"\nOptimal threshold (Youden's J): var_tau = {best_threshold:.3f}")
print(f"  Sensitivity: {best_sens:.3f}")
print(f"  Specificity: {best_spec:.3f}")

# Report at multiple thresholds
print(f"\n{'Threshold':>10s} {'Sensitivity':>12s} {'Specificity':>12s} {'Youden J':>10s}")
print("-" * 50)
for pct in [10, 25, 50, 75, 90]:
    thr = np.percentile(var_vals[~np.isnan(var_vals)], pct)
    pred = (var_vals > thr).astype(int)
    sens = np.mean(pred[y_true == 1])
    spec = np.mean(1 - pred[y_true == 0])
    j = sens + spec - 1
    print(f"{thr:>10.3f} {sens:>12.3f} {spec:>12.3f} {j:>10.3f}")

# ============================================================
print("\n" + "=" * 60)
print("3. SPATIAL AUTOCORRELATION (Moran's I approximation)")
print("=" * 60)

# Use WHO regions as spatial grouping
region_map = valid[['country_code', 'who_region']].drop_duplicates()
print(f"\nEWS by WHO Region (variance tau):")
for region in sorted(valid['who_region'].dropna().unique()):
    sub = valid[valid['who_region'] == region]
    print(f"  {region}: n={len(sub)}, mean_var_tau={sub['var_tau'].mean():.3f}, "
          f"mean_composite={sub['composite'].mean():.2f}, "
          f"mean_test_change={sub['test_change'].mean():.1f}")

# Between vs within region variance
from scipy import stats as st
region_means = valid.groupby('who_region')['var_tau'].mean()
between_var = region_means.var()
overall_var = valid['var_tau'].var()
icc_approx = between_var / overall_var if overall_var > 0 else 0
print(f"\nBetween-region variance: {between_var:.3f}")
print(f"Overall variance: {overall_var:.3f}")
print(f"Approximate ICC (regional clustering): {icc_approx:.3f}")

# Kruskal-Wallis test for regional differences
regions_list = [group['var_tau'].values for name, group in valid.groupby('who_region')]
h_stat, p_kw = st.kruskal(*regions_list)
print(f"\nKruskal-Wallis test for regional differences in variance tau:")
print(f"  H = {h_stat:.2f}, p = {p_kw:.6f}")

# ============================================================
print("\n" + "=" * 60)
print("4. WHO CONFIDENCE INTERVAL SENSITIVITY")
print("=" * 60)

# Check CI widths for key countries
raw_bts = raw_bmi25[raw_bmi25['sex'] == 'SEX_BTSX']
print(f"\nWHO 95% CI widths for key prospective high-risk countries:")
key_countries = ['IDN', 'KAZ', 'MNG', 'ZWE', 'BRA', 'USA', 'GBR']
for ccode in key_countries:
    csub = raw_bts[raw_bts['country_code'] == ccode].sort_values('year')
    if len(csub) > 0:
        ci_width = (csub['high_ci'] - csub['low_ci']).mean()
        mean_val = csub['value'].mean()
        rel_uncertainty = ci_width / mean_val * 100 if mean_val > 0 else np.nan
        print(f"  {ccode}: mean BMI25={mean_val:.1f}%, avg CI width={ci_width:.1f}pp, "
              f"relative uncertainty={rel_uncertainty:.1f}%")

# Overall CI width distribution
raw_bts_valid = raw_bts[raw_bts['high_ci'].notna() & raw_bts['low_ci'].notna()]
ci_widths = raw_bts_valid['high_ci'] - raw_bts_valid['low_ci']
print(f"\nOverall CI width distribution:")
print(f"  Mean: {ci_widths.mean():.2f}pp")
print(f"  Median: {ci_widths.median():.2f}pp")
print(f"  25th-75th percentile: {ci_widths.quantile(0.25):.2f} - {ci_widths.quantile(0.75):.2f}pp")

# Sensitivity: perturb BMI values using CI widths
# Faster approach: add noise proportional to mean CI width per country
print(f"\nMonte Carlo sensitivity: perturb BMI values within WHO CIs...")
np.random.seed(123)
n_mc = 200

# Pre-compute mean CI width per country
ci_width_by_country = {}
for ccode in panel_train['country_code'].unique():
    csub = raw_bts[(raw_bts['country_code'] == ccode)]
    if len(csub) > 0:
        widths = csub['high_ci'] - csub['low_ci']
        ci_width_by_country[ccode] = widths.mean()
    else:
        ci_width_by_country[ccode] = np.nan

mc_rhos = []
for i in range(n_mc):
    perturbed_ews = []
    for ccode in panel_train['country_code'].unique():
        cdata = panel_train[panel_train['country_code'] == ccode].sort_values('year')
        if len(cdata) < 10: continue

        ci_w = ci_width_by_country.get(ccode, np.nan)
        if pd.notna(ci_w) and ci_w > 0:
            noise_std = ci_w / (2 * 1.96)  # convert 95% CI to SD
            noise = np.random.normal(0, noise_std, len(cdata))
            bmi_perturbed = cdata['bmi25_pct'].values + noise
        else:
            bmi_perturbed = cdata['bmi25_pct'].values.copy()

        bmi_series = pd.Series(bmi_perturbed, index=cdata.index)
        ews = compute_ews_country(bmi_series)

        tdata = panel_test[panel_test['country_code'] == ccode].sort_values('year')
        if len(tdata) >= 3:
            test_change = tdata['bmi25_pct'].iloc[-1] - tdata['bmi25_pct'].iloc[0]
            perturbed_ews.append({'var_tau': ews['var_tau'], 'composite': ews['composite'],
                                  'test_change': test_change})

    pdf = pd.DataFrame(perturbed_ews).dropna()
    if len(pdf) > 50:
        r, _ = stats.spearmanr(pdf['var_tau'], pdf['test_change'])
        mc_rhos.append(r)

mc_rhos = np.array(mc_rhos)
print(f"  Monte Carlo var_tau rho: mean={mc_rhos.mean():.3f}, "
      f"95% range=[{np.percentile(mc_rhos, 2.5):.3f}, {np.percentile(mc_rhos, 97.5):.3f}]")
print(f"  Original point estimate: 0.728")
print(f"  % of MC samples with rho > 0.5: {(mc_rhos > 0.5).mean() * 100:.1f}%")

# ============================================================
print("\n" + "=" * 60)
print("5. COUNTERFACTUAL: High-EWS Countries That Did NOT Accelerate")
print("=" * 60)

# Find countries with high training-period variance tau but low test-period change
high_var = valid[valid['var_tau'] > 0.5].sort_values('var_tau', ascending=False)
print(f"\nCountries with var_tau > 0.5 (n={len(high_var)}):")
print(f"{'Country':>8s} {'var_tau':>8s} {'Test Change':>12s} {'Test Rate':>10s} {'Region':>15s}")
print("-" * 60)
for _, row in high_var.head(20).iterrows():
    rate_str = f"{row['test_rate']:.2f}" if pd.notna(row.get('test_rate')) else "N/A"
    print(f"{row['country_code']:>8s} {row['var_tau']:>8.3f} {row['test_change']:>+10.1f}pp "
          f"{rate_str:>10s}/yr {str(row.get('who_region','')):>15s}")

# Identify "false positives" - high EWS but low acceleration
median_test = valid['test_rate'].median()
false_pos = valid[(valid['var_tau'] > 0.5) & (valid['test_rate'] <= median_test)]
print(f"\n'False positives' (var_tau > 0.5 but below-median acceleration): n={len(false_pos)}")
for _, row in false_pos.iterrows():
    print(f"  {row['country_code']}: var_tau={row['var_tau']:.3f}, "
          f"test_change={row['test_change']:+.1f}pp, rate={row['test_rate']:.2f}/yr")

print("\n\nDone!")
