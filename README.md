# Early Warning Signals of Obesity Trajectory Transitions

**A Complex Systems Analysis across 210 Countries, 1980–2024**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

This repository contains the analysis code, data, and manuscript for the study applying **early warning signal (EWS) theory** from complex systems science to identify countries at risk of accelerated obesity trajectory changes.

## About the Study

The global obesity epidemic shows striking heterogeneity: some nations continue to accelerate while others plateau. Using 45 years of WHO BMI data across 210 countries (9,450 country-year observations), we tested whether statistical early warning signals—rising variance, autocorrelation, and changing skewness—can prospectively predict which countries will experience accelerated obesity growth.

### Key Findings

- **Training-period variance tau** strongly predicted test-period BMI≥25% change (Spearman ρ = 0.728, AUC = 0.878)
- After Monte Carlo perturbation accounting for WHO data uncertainty: conservative ρ ≈ 0.47
- **All four EWS indicators** were significant prospective predictors (p < 0.01)
- **Cluster-robust spatial analysis** confirmed signal persistence after accounting for regional autocorrelation (ICC = 0.472)
- **18 "false positive" countries** (predominantly post-Soviet states) highlight the need for contextual interpretation
- Results support the **Jaacks obesity transition model**: prospective EWS correspond to Stage 2–3, cross-sectional EWS to Stage 4

### Manuscript

The manuscript has been prepared for submission to the *International Journal of Obesity*.

## Repository Structure

```
├── analysis/               # Analysis pipeline (Python)
│   ├── 01_data_fetch.py        # Fetch WHO/World Bank raw data via APIs
│   ├── 02_panel_build.py       # Build panel dataset (210 countries × 45 years)
│   ├── 03_ews_compute.py       # Compute EWS indicators (variance, autocorrelation, skewness, CV)
│   ├── 04_analysis_viz.py      # Main statistical analysis + Figures 1–3
│   ├── 05_robustness.py        # Robustness and sensitivity checks
│   ├── 06_prospective.py       # Pseudo-prospective validation (train/test split)
│   ├── 07_case_studies.py      # Country case study visualizations
│   ├── 08_additional_analyses.py  # Bootstrap CIs, ROC, Monte Carlo, sex-stratified
│   ├── 09_world_map.py         # Global EWS risk map (Figure 6)
│   ├── 10_cluster_robust.py    # Cluster-robust spatial analysis
│   └── verify_numbers.py       # Cross-check all reported statistics
├── data/                   # Datasets (raw + processed)
│   ├── raw_who_bmi25.csv         # WHO BMI ≥ 25% prevalence (1980–2024)
│   ├── raw_who_bmi30.csv         # WHO BMI ≥ 30% prevalence (1980–2024)
│   ├── raw_who_life_expectancy.csv
│   ├── raw_who_hale.csv          # Health-adjusted life expectancy
│   ├── raw_wb_indicators.csv     # World Bank: GDP, urbanization, health exp.
│   ├── panel_obesity.csv         # Merged panel dataset
│   ├── panel_with_accel.csv      # Panel with acceleration metrics
│   ├── ews_indicators.csv        # Rolling-window EWS values per country-year
│   └── ews_trends.csv            # Kendall tau trends per country
├── results/                # Output figures and tables
│   ├── fig1_ews_overview.png         # EWS distribution and associations
│   ├── fig2_country_examples.png     # Country time series examples
│   ├── fig3_sensitivity_analysis.png # Sensitivity checks
│   ├── fig4_prospective_validation.png # Prospective prediction
│   ├── fig5_country_case_studies.png # Case study trajectories
│   ├── fig6_world_ews_risk_map.*     # Global risk map (PNG/SVG/PDF)
│   ├── global_risk_map.csv           # Risk scores per country
│   └── country_ews_risk_levels.csv   # EWS risk classifications
├── paper/                  # Manuscript (IJO submission)
│   ├── manuscript_IJO.md       # Main text
│   ├── supplementary_IJO.md    # Supplementary materials (Tables S1–S12, Figures S1–S4)
│   └── cover_letter.md         # Cover letter to editors
├── requirements.txt
├── LICENSE
└── README.md
```

## Requirements

- **Python ≥ 3.10**
- Required packages (see `requirements.txt`):

| Package | Version | Purpose |
|---------|---------|---------|
| `pandas` | ≥ 2.0 | Data manipulation |
| `numpy` | ≥ 1.24 | Numerical computation |
| `scipy` | ≥ 1.10 | Statistical tests |
| `matplotlib` | ≥ 3.7 | Visualization |
| `scikit-learn` | ≥ 1.2 | ROC/AUC analysis |
| `python-docx` | ≥ 0.8 | (Optional) Manuscript → DOCX conversion |

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/obesity-ews.git
cd obesity-ews
pip install -r requirements.txt
```

## Reproducing the Analysis

The analysis pipeline is organized as a sequential 10-step workflow. Run each script in order:

```bash
# Step 1: Fetch raw data from WHO and World Bank APIs
python analysis/01_data_fetch.py

# Step 2: Build the panel dataset (210 countries × 45 years)
python analysis/02_panel_build.py

# Step 3: Compute EWS indicators (variance, autocorrelation, skewness, CV)
python analysis/03_ews_compute.py

# Step 4: Main analysis and visualization (Figures 1–3)
python analysis/04_analysis_viz.py

# Step 5: Robustness and sensitivity checks
python analysis/05_robustness.py

# Step 6: Pseudo-prospective validation (primary analysis)
python analysis/06_prospective.py

# Step 7: Country case studies
python analysis/07_case_studies.py

# Step 8: Additional analyses (bootstrap, Monte Carlo, ROC, sex-stratified)
python analysis/08_additional_analyses.py

# Step 9: Global risk map (Figure 4)
python analysis/09_world_map.py

# Step 10: Cluster-robust spatial analysis
python analysis/10_cluster_robust.py

# (Optional) Verify all reported numbers match computations
python analysis/verify_numbers.py
```

> **Note:** Step 1 requires an internet connection to fetch data from WHO GHO and World Bank APIs. All subsequent steps use locally saved data.

### Quick Start (Skip Data Fetching)

If you only want to reproduce figures and results without re-fetching data, the processed datasets are included in `data/`. You can skip directly to Step 4:

```bash
python analysis/04_analysis_viz.py
```

## Data Sources

All data are publicly available from:

- **WHO Global Health Observatory**: https://ghoapi.azureedge.net/api
  - Age-standardized BMI ≥ 25% and BMI ≥ 30% prevalence (1980–2024)
  - Life expectancy at birth
- **World Bank Open Data**: https://api.worldbank.org/v2
  - GDP per capita (constant 2015 USD)
  - Urbanization rate (% of population)
  - Health expenditure (% of GDP)
  - Population ages 65+ (% of total)

## Methodology Summary

### Early Warning Signals (EWS)

For each country's BMI time series, four EWS indicators were computed from 5-year rolling windows:

1. **Variance** — rising variance indicates critical slowing down
2. **Lag-1 autocorrelation** — increased memory in the system
3. **Skewness** — asymmetric fluctuations near transitions
4. **Coefficient of variation (CV)** — normalized dispersion trends

**Kendall's tau** quantified the direction and strength of each EWS trend. A composite score (0–4) counted indicators with τ > 0.3.

### Pseudo-Prospective Validation

- **Training period**: 1980–2014 (35 years) — EWS computed exclusively from these data
- **Test period**: 2015–2024 (10 years) — BMI change as the outcome
- Stability confirmed across 7 alternative split years (2004–2018)

### Robustness Framework

- Bootstrap CIs (1,000 resamples)
- Monte Carlo perturbation (200 iterations) accounting for WHO estimation uncertainty
- Cluster-robust analysis (WHO region as cluster unit)
- Region-demeaned analysis (removing between-region variation)
- Region fixed-effects OLS
- Sex-stratified analyses

## Citation

```bibtex
@article{zhang2025ews,
  title={Early Warning Signals of Obesity Trajectory Transitions: A Complex Systems Analysis across 210 Countries, 1980--2024},
  author={Zhang, Dongdong},
  journal={International Journal of Obesity},
  year={2025},
  note={Manuscript submitted for publication}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Contact

**Dongdong Zhang**
Wuwei Center for Disease Control and Prevention, Wuwei, China
Email: mcmojiepan@gmail.com
