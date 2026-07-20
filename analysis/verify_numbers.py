#!/usr/bin/env python3
import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score

panel = pd.read_csv('data/panel_obesity.csv')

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

def compute_all(panel_sub, outcome):
    results = []
    for ccode in panel_sub['country_code'].unique():
        cdata = panel_sub[panel_sub['country_code'] == ccode].sort_values('year').copy()
        if len(cdata) < 10: continue
        bmi = cdata[outcome].copy()
        var = rolling_variance(bmi, 5)
        ac = rolling_autocorr(bmi, 5)
        skew = rolling_skewness(bmi, 5)
        cv = rolling_cv(bmi, 5)
        var_tau = kendall_trend(var.dropna())
        ac_tau = kendall_trend(ac.dropna())
        skew_tau = kendall_trend(skew.dropna())
        cv_tau = kendall_trend(cv.dropna())
        rising = sum(1 for t in [var_tau, ac_tau, skew_tau, cv_tau] if t is not None and not np.isnan(t) and t > 0.3)
        results.append({
            'country_code': ccode, 'var_tau': var_tau, 'ac_tau': ac_tau,
            'skew_tau': skew_tau, 'cv_tau': cv_tau, 'composite': rising
        })
    return pd.DataFrame(results)

def compute_changes(panel_sub, outcome):
    changes = []
    for ccode in panel_sub['country_code'].unique():
        cdata = panel_sub[panel_sub['country_code'] == ccode].sort_values('year')
        bmi = cdata[outcome].dropna()
        if len(bmi) < 3: continue
        total_change = bmi.iloc[-1] - bmi.iloc[0]
        n_years = cdata['year'].iloc[-1] - cdata['year'].iloc[0]
        rate = total_change / n_years if n_years > 0 else np.nan
        changes.append({'country_code': ccode, 'total_change': total_change, 'rate': rate})
    return pd.DataFrame(changes)

panel_train = panel[panel['year'] <= 2014]
panel_test = panel[panel['year'] > 2014]

# ============================
# BMI25 PROSPECTIVE
# ============================
ews25 = compute_all(panel_train, 'bmi25_pct')
ch25 = compute_changes(panel_test, 'bmi25_pct')
mg25 = ews25.merge(ch25, on='country_code', how='inner')
v25 = mg25.dropna(subset=['composite', 'total_change'])

print('=== TABLE 4a: BMI25 PROSPECTIVE ===')
r_comp, p_comp = stats.spearmanr(v25['composite'], v25['total_change'])
print(f'Composite: rho={r_comp:.3f}, p={p_comp:.8f}, n={len(v25)}')
for col, name in [('var_tau','Variance'), ('ac_tau','Autocorr'), ('skew_tau','Skewness'), ('cv_tau','CV')]:
    sub = v25.dropna(subset=[col])
    r, p = stats.spearmanr(sub[col], sub['total_change'])
    print(f'{name} tau: rho={r:.3f}, p={p:.6f}, n={len(sub)}')

# AUC
v25r = v25.dropna(subset=['rate'])
median_rate = v25r['rate'].median()
y_true = (v25r['rate'] > median_rate).astype(int)
auc_comp = roc_auc_score(y_true, v25r['composite'])
auc_var = roc_auc_score(y_true, v25r.dropna(subset=['var_tau'])['var_tau'])
auc_ac = roc_auc_score(y_true, v25r.dropna(subset=['ac_tau'])['ac_tau'])
auc_sk = roc_auc_score(y_true, v25r.dropna(subset=['skew_tau'])['skew_tau'])
auc_cv = roc_auc_score(y_true, v25r.dropna(subset=['cv_tau'])['cv_tau'])
print(f'\nAUC composite: {auc_comp:.3f}')
print(f'AUC var_tau: {auc_var:.3f}')
print(f'AUC ac_tau: {auc_ac:.3f}')
print(f'AUC skew_tau: {auc_sk:.3f}')
print(f'AUC cv_tau: {auc_cv:.3f}')

# High vs Low
high = v25[v25['composite'] >= 3]
low = v25[v25['composite'] <= 1]
print(f'\nHigh (>=3): n={len(high)}, mean={high["total_change"].mean():.1f} +/- {high["total_change"].std():.1f}')
print(f'Low (<=1): n={len(low)}, mean={low["total_change"].mean():.1f} +/- {low["total_change"].std():.1f}')
if len(high) >= 2 and len(low) >= 2:
    t, p = stats.ttest_ind(high['total_change'], low['total_change'], equal_var=False)
    print(f'Diff: {high["total_change"].mean()-low["total_change"].mean():.1f}pp, p={p:.4f}')

# ============================
# BMI30 PROSPECTIVE
# ============================
ews30 = compute_all(panel_train, 'bmi30_pct')
ch30 = compute_changes(panel_test, 'bmi30_pct')
mg30 = ews30.merge(ch30, on='country_code', how='inner')
v30 = mg30.dropna(subset=['composite', 'total_change'])

print('\n=== TABLE 4b: BMI30 PROSPECTIVE ===')
r_comp30, p_comp30 = stats.spearmanr(v30['composite'], v30['total_change'])
print(f'Composite: rho={r_comp30:.3f}, p={p_comp30:.6f}, n={len(v30)}')
for col, name in [('var_tau','Variance'), ('ac_tau','Autocorr'), ('skew_tau','Skewness'), ('cv_tau','CV')]:
    sub = v30.dropna(subset=[col])
    r, p = stats.spearmanr(sub[col], sub['total_change'])
    print(f'{name} tau: rho={r:.3f}, p={p:.6f}, n={len(sub)}')

# ============================
# STABILITY TABLE (BMI25)
# ============================
print('\n=== STABILITY (BMI25) ===')
for sy in [2004, 2007, 2010, 2012, 2014, 2016, 2018]:
    ptrain = panel[panel['year'] <= sy]
    ptest = panel[panel['year'] > sy]
    ews_tmp = compute_all(ptrain, 'bmi25_pct')
    changes_tmp = compute_changes(ptest, 'bmi25_pct')
    mg = ews_tmp.merge(changes_tmp, on='country_code', how='inner')
    vd = mg.dropna(subset=['composite', 'total_change'])
    if len(vd) > 20:
        r_c, _ = stats.spearmanr(vd['composite'], vd['total_change'])
        sub = vd.dropna(subset=['var_tau'])
        r_v, _ = stats.spearmanr(sub['var_tau'], sub['total_change'])
        train_len = sy - 1980 + 1
        test_len = 2024 - sy
        print(f'  {sy}: train={train_len}yr, test={test_len}yr, n={len(vd)}, comp={r_c:.3f}, var={r_v:.3f}')

# ============================
# TRAINING LENGTH SENSITIVITY
# ============================
print('\n=== TRAINING LENGTH (BMI25) ===')
train_n = panel_train.groupby('country_code').size().reset_index(name='n')
ews25_with_n = ews25.merge(train_n, on='country_code')
for min_years in [15, 20, 25, 30]:
    sub25 = ews25_with_n[ews25_with_n['n'] >= min_years]
    mg = sub25.merge(ch25, on='country_code', how='inner')
    vd = mg.dropna(subset=['composite', 'total_change'])
    if len(vd) > 20:
        r_c, p_c = stats.spearmanr(vd['composite'], vd['total_change'])
        sub = vd.dropna(subset=['skew_tau'])
        r_s, p_s = stats.spearmanr(sub['skew_tau'], sub['total_change'])
        print(f'  min={min_years}: n={len(vd)}, comp={r_c:.3f}(p={p_c:.6f}), skew={r_s:.3f}(p={p_s:.6f})')
