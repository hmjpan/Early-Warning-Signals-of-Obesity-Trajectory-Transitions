#!/usr/bin/env python3
"""
Step 9: World map of EWS risk levels
Choropleth map colored by training-period variance tau
"""

import pandas as pd
import numpy as np
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data")
RESULTS_DIR = os.path.join(os.path.dirname(BASE_DIR), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

panel = pd.read_csv(os.path.join(DATA_DIR, "panel_obesity.csv"))
panel_train = panel[panel['year'] <= 2014]

# Compute variance tau per country
def rolling_variance(s, w=5):
    return s.rolling(window=w, min_periods=3).var()

def kendall_trend(s):
    valid = s.dropna()
    if len(valid) < 4:
        return np.nan
    x = np.arange(len(valid))
    return stats.kendalltau(x, valid.values)[0]

country_var_tau = {}
country_composite = {}
country_names = {}

for ccode in panel_train['country_code'].unique():
    cdata = panel_train[panel_train['country_code'] == ccode].sort_values('year')
    if len(cdata) < 10:
        continue
    bmi = cdata['bmi25_pct'].copy()
    var = rolling_variance(bmi, 5)

    # Also compute other EWS for composite
    def rolling_autocorr(s, w=5, lag=1):
        results = []
        values = s.values
        for i in range(len(values)):
            if i < w-1:
                results.append(np.nan)
                continue
            wd = values[i-w+1:i+1]
            v = ~np.isnan(wd)
            if v.sum() < 4:
                results.append(np.nan)
                continue
            wc = wd[v]
            if len(wc) > lag:
                results.append(np.corrcoef(wc[:-lag], wc[lag:])[0,1])
            else:
                results.append(np.nan)
        return pd.Series(results, index=s.index)

    def rolling_skewness(s, w=5):
        return s.rolling(window=w, min_periods=3).skew()

    def rolling_cv(s, w=5):
        return s.rolling(window=w, min_periods=3).std() / s.rolling(window=w, min_periods=3).mean()

    ac = rolling_autocorr(bmi, 5)
    skew = rolling_skewness(bmi, 5)
    cv = rolling_cv(bmi, 5)

    var_tau = kendall_trend(var.dropna())
    ac_tau = kendall_trend(ac.dropna())
    skew_tau = kendall_trend(skew.dropna())
    cv_tau = kendall_trend(cv.dropna())

    rising = sum(1 for t in [var_tau, ac_tau, skew_tau, cv_tau]
                 if t is not None and not np.isnan(t) and t > 0.3)

    country_var_tau[ccode] = var_tau
    country_composite[ccode] = rising
    country_names[ccode] = cdata['country_name'].iloc[0]

ews_df = pd.DataFrame({
    'country_code': list(country_var_tau.keys()),
    'var_tau': list(country_var_tau.values()),
    'composite': list(country_composite.values()),
    'country_name': [country_names[c] for c in country_var_tau.keys()]
})

print(f"Computed EWS for {len(ews_df)} countries")
print(f"var_tau range: [{ews_df['var_tau'].min():.3f}, {ews_df['var_tau'].max():.3f}]")

# Try to create a world map
# First try cartopy, then try without it
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
    print("Using cartopy for map projection")
except ImportError:
    HAS_CARTOPY = False
    print("cartopy not available, using simplified map approach")

# Risk classification
def classify_risk(var_tau):
    if pd.isna(var_tau):
        return 'No data'
    elif var_tau > 0.5:
        return 'Very High'
    elif var_tau > 0.2:
        return 'High'
    elif var_tau > 0.0:
        return 'Moderate'
    elif var_tau > -0.3:
        return 'Low'
    else:
        return 'Very Low'

ews_df['risk_level'] = ews_df['var_tau'].apply(classify_risk)

# Colorblind-safe palette (Tol 2011, Nature Methods)
risk_colors = {
    'Very High': '#EE3377',  # magenta
    'High': '#CC3311',       # red-orange
    'Moderate': '#EE7733',   # orange
    'Low': '#33BBEE',        # cyan
    'Very Low': '#0077BB',   # blue
    'No data': '#BBBBBB'     # gray
}

# Regional summary for inset bar chart
region_summary = ews_df.merge(
    panel_train[['country_code', 'who_region']].drop_duplicates(),
    on='country_code'
).groupby('who_region').agg(
    mean_var_tau=('var_tau', 'mean'),
    n_countries=('country_code', 'count'),
    pct_high=('risk_level', lambda x: ((x == 'Very High') | (x == 'High')).sum() / len(x) * 100)
).reset_index()

print("\nRegional Summary:")
for _, row in region_summary.sort_values('mean_var_tau', ascending=False).iterrows():
    print(f"  {row['who_region']}: n={row['n_countries']}, "
          f"mean_var_tau={row['mean_var_tau']:.3f}, "
          f"%high={row['pct_high']:.0f}%")

# Create the figure
if HAS_CARTOPY:
    fig = plt.figure(figsize=(20, 12))
    ax = plt.axes(projection=ccrs.Robinson())

    ax.set_global()
    ax.add_feature(cfeature.LAND, facecolor='#f0f0f0', edgecolor='none')
    ax.add_feature(cfeature.OCEAN, facecolor='#e8f4f8')
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, edgecolor='gray')
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor='lightgray')

    # We need to map country codes to geometries
    # Use natural earth data via cartopy
    from cartopy.io import shapereader
    ne_path = shapereader.natural_earth(resolution='110m', category='cultural', name='admin_0_countries')
    reader = shapereader.Reader(ne_path)

    # ISO_A3 to our country codes mapping
    # We'll try to match by name
    name_to_code = {}
    for _, row in ews_df.iterrows():
        cname = row['country_name']
        if pd.notna(cname):
            name_to_code[str(cname).upper()] = row['country_code']

    # Also add some manual mappings
    manual_map = {
        'UNITED STATES OF AMERICA': 'USA',
        'UNITED KINGDOM': 'GBR',
        'REPUBLIC OF KOREA': 'KOR',
        'DEMOCRATIC REPUBLIC OF THE CONGO': 'COD',
        'REPUBLIC OF THE CONGO': 'COG',
        'CZECHIA': 'CZE',
        'REPUBLIC OF KOREA': 'KOR',
        "DEMOCRATIC PEOPLE'S REPUBLIC OF KOREA": 'PRK',
        'LAO PDR': 'LAO',
        'VIETNAM': 'VNM',
        'RUSSIAN FEDERATION': 'RUS',
        'IRAN (ISLAMIC REPUBLIC OF)': 'IRN',
        'SYRIAN ARAB REPUBLIC': 'SYR',
        'TANZANIA': 'TZA',
        'UNITED REPUBLIC OF TANZANIA': 'TZA',
        'VENEZUELA': 'VEN',
        'BOLIVIA': 'BOL',
        'PLURINATIONAL STATE OF BOLIVIA': 'BOL',
        'CÔTE D\'IVOIRE': 'CIV',
        "COTE D'IVOIRE": 'CIV',
    }

    for record in reader.records():
        attrs = record.attributes
        iso_a3 = attrs.get('ISO_A3', '')
        name = attrs.get('NAME', '')
        name_long = attrs.get('NAME_LONG', '')
        geom = record.geometry

        # Try to find matching country code
        ccode = None
        if iso_a3 in country_var_tau:
            ccode = iso_a3
        elif name.upper() in name_to_code:
            ccode = name_to_code[name.upper()]
        elif name_long.upper() in name_to_code:
            ccode = name_to_code[name_long.upper()]
        elif name.upper() in manual_map:
            ccode = manual_map[name.upper()]
        elif name_long.upper() in manual_map:
            ccode = manual_map[name_long.upper()]

        if ccode and ccode in country_var_tau:
            vt = country_var_tau[ccode]
            risk = classify_risk(vt)
            color = risk_colors[risk]
        else:
            color = risk_colors['No data']

        if geom is not None:
            ax.add_geometries([geom], crs=ccrs.PlateCarree(),
                             facecolor=color, edgecolor='gray', linewidth=0.2)

    # Add title and legend
    ax.set_title('Global EWS Risk Map: Training-Period Variance Tau (1980-2014)\nby Country',
                fontsize=14, fontweight='bold', pad=20)

    # Legend
    legend_elements = [Patch(facecolor=risk_colors[k], edgecolor='gray', label=k)
                      for k in ['Very High', 'High', 'Moderate', 'Low', 'Very Low', 'No data']]
    ax.legend(handles=legend_elements, loc='lower left', fontsize=9,
             framealpha=0.9, title='EWS Risk Level\n(variance tau)')

    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "fig6_world_ews_risk_map.png"),
               dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(RESULTS_DIR, "fig6_world_ews_risk_map.svg"),
               bbox_inches="tight")
    fig.savefig(os.path.join(RESULTS_DIR, "fig6_world_ews_risk_map.pdf"),
               bbox_inches="tight")
    plt.close()
    print("\nfig6_world_ews_risk_map.png/.svg/.pdf saved (cartopy version)")

else:
    # Simplified approach: create a heatmap-style figure with regional data
    # and a table-style world map
    fig, axes = plt.subplots(1, 2, figsize=(18, 8),
                             gridspec_kw={'width_ratios': [2, 1]})

    # Left panel: Regional bar chart
    ax1 = axes[0]
    region_order = region_summary.sort_values('mean_var_tau', ascending=True)
    colors_bar = [risk_colors[classify_risk(v)] for v in region_order['mean_var_tau']]

    bars = ax1.barh(region_order['who_region'], region_order['mean_var_tau'],
                   color=colors_bar, edgecolor='gray', linewidth=0.5, height=0.6)

    ax1.set_xlabel('Mean Variance Tau (training period, 1980-2014)', fontsize=12)
    ax1.set_ylabel('WHO Region', fontsize=12)
    ax1.set_title('A. Regional EWS Risk Levels\n(Mean Variance Tau by WHO Region)',
                 fontsize=13, fontweight='bold')
    ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5)

    # Add country counts
    for i, (_, row) in enumerate(region_order.iterrows()):
        ax1.text(row['mean_var_tau'] + 0.02, i,
                f"n={row['n_countries']}", va='center', fontsize=9)

    # Right panel: Risk distribution
    ax2 = axes[1]
    risk_counts = ews_df['risk_level'].value_counts()
    risk_order = ['Very High', 'High', 'Moderate', 'Low', 'Very Low']
    risk_counts = risk_counts.reindex(risk_order, fill_value=0)
    colors_pie = [risk_colors[k] for k in risk_order]

    wedges, texts, autotexts = ax2.pie(risk_counts.values, labels=risk_order,
                                        colors=colors_pie, autopct='%1.0f%%',
                                        startangle=90, textprops={'fontsize': 10})
    ax2.set_title('B. Global Distribution\nof EWS Risk Levels\n(n = {} countries)'.format(len(ews_df)),
                 fontsize=13, fontweight='bold')

    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "fig6_world_ews_risk_map.png"),
               dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(RESULTS_DIR, "fig6_world_ews_risk_map.svg"),
               bbox_inches="tight")
    fig.savefig(os.path.join(RESULTS_DIR, "fig6_world_ews_risk_map.pdf"),
               bbox_inches="tight")
    plt.close()
    print("\nfig6_world_ews_risk_map.png/.svg/.pdf saved (simplified version)")

# Also save a CSV of country-level EWS for reference
ews_df.to_csv(os.path.join(RESULTS_DIR, "country_ews_risk_levels.csv"), index=False)
print(f"\nCountry EWS data saved to country_ews_risk_levels.csv")

# Print summary statistics
print(f"\n--- Summary ---")
print(f"Total countries: {len(ews_df)}")
for level in ['Very High', 'High', 'Moderate', 'Low', 'Very Low']:
    n = (ews_df['risk_level'] == level).sum()
    pct = n / len(ews_df) * 100
    print(f"  {level}: {n} countries ({pct:.1f}%)")

print(f"\nTop 15 highest variance tau countries:")
top15 = ews_df.nlargest(15, 'var_tau')
for _, row in top15.iterrows():
    print(f"  {row['country_code']} ({row['country_name']}): "
          f"var_tau={row['var_tau']:.3f}, composite={row['composite']}/4, "
          f"risk={row['risk_level']}")

print(f"\nDone!")
