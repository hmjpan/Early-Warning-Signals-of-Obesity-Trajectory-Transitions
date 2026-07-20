# Supplementary Materials

## Early Warning Signals of Obesity Trajectory Transitions: A Complex Systems Analysis across 210 Countries, 1980–2024

**Dongdong Zhang**
Wuwei Center for Disease Control and Prevention, Wuwei, China

---

## Supplementary Methods

### WHO data quality note

WHO BMI estimates are modelled values derived from a Bayesian hierarchical model that integrates data from heterogeneous sources (national surveys, published studies) with varying quality and frequency. For countries with sparse data, the WHO model borrows strength from regional and global trends, which introduces smoothing. The 95% confidence intervals provided by WHO reflect this estimation uncertainty (mean CI width: 5.8 percentage points; median: 4.7 pp).

We note that the EWS indicators—particularly variance—measure relative changes within each country's time series, making them more robust to systematic estimation biases than to random noise. Monte Carlo perturbation analysis (Supplementary Table S7) confirmed that the prospective signal remains robust after accounting for this uncertainty.

### Monte Carlo perturbation details

In each of 200 iterations, each country's BMI time series was perturbed by adding random noise drawn from N(0, σ²), where σ was derived from the country-specific mean CI width (σ = CI_width / 2 / 1.96). EWS indicators were then recomputed on the perturbed data.

### Cluster-robust analysis details

For cluster bootstrap (1,000 iterations): WHO regions were resampled with replacement, then countries within each selected region were resampled with replacement. Spearman correlations were computed on each bootstrap sample. For region-demeaned analysis: region means were subtracted from each variable prior to correlation computation. For region fixed-effects OLS: ranks of var_tau and test_change were used, with WHO region dummy variables as covariates.

---

## Supplementary Tables

### Table S1. Cross-sectional high-risk countries with EWS composite score ≥ 3

| Country | WHO Region | BMI≥25 Start (%) | BMI≥25 End (%) | Total Change | EWS Score |
|---------|-----------|------------------|----------------|--------------|-----------|
| Zimbabwe (ZWE) | Africa | 20.7 | 37.0 | +16.3 | 3/4 |
| Latvia (LVA) | Europe | 44.7 | 58.5 | +13.9 | 3/4 |
| Moldova (MDA) | Europe | 50.0 | 61.4 | +11.3 | 3/4 |
| Ukraine (UKR) | Europe | 46.8 | 56.2 | +9.4 | 3/4 |

### Table S2. Prospective high-risk countries (training-period composite ≥ 3)

| Country | WHO Region | Composite | Variance τ | Train BMI Change | Test BMI Change |
|---------|-----------|-----------|-----------|-----------------|-----------------|
| KAZ | Europe | 4 | 0.841 | +13.0 | +5.6 |
| BLR | Europe | 3 | 0.508 | +5.2 | +0.8 |
| EST | Europe | 3 | 0.633 | +11.2 | +2.2 |
| IDN | W. Pacific | 3 | 1.000 | +20.1 | +11.4 |
| LVA | Europe | 3 | 0.769 | +10.5 | +3.0 |
| MDA | Europe | 3 | 0.682 | +7.8 | +3.1 |
| MNG | W. Pacific | 3 | 1.000 | +20.5 | +7.8 |
| RUS | Europe | 3 | 0.356 | +3.7 | +2.4 |
| UKR | Europe | 3 | 0.625 | +6.7 | +2.4 |
| ZWE | Africa | 3 | 0.784 | +9.9 | +5.8 |

### Table S3. EWS associations with BMI≥30% change, cross-sectional (n=210)

| EWS Indicator | Spearman ρ | p-value |
|---------------|-----------|---------|
| Composite Score | -0.231 | 0.0007 |
| Variance τ | -0.253 | 0.0002 |
| Autocorrelation τ | -0.153 | 0.026 |
| Skewness τ | -0.130 | 0.061 |
| CV τ | -0.610 | <0.0001 |

### Table S4. Stability across alternative split years

| Split Year | Training Length | Test Length | Composite ρ | Variance τ ρ |
|------------|----------------|-------------|-------------|--------------|
| 2004 | 25 yr | 20 yr | 0.206 | 0.617 |
| 2007 | 28 yr | 17 yr | 0.266 | 0.656 |
| 2010 | 31 yr | 14 yr | 0.363 | 0.700 |
| 2012 | 33 yr | 12 yr | 0.411 | 0.723 |
| **2014** | **35 yr** | **10 yr** | **0.452** | **0.728** |
| 2016 | 37 yr | 8 yr | 0.473 | 0.734 |
| 2018 | 39 yr | 6 yr | 0.497 | 0.735 |

### Table S5. Sensitivity to rolling window size (cross-sectional)

| Window | Composite ρ (p) | Skewness τ ρ (p) | CV τ ρ (p) |
|--------|-----------------|-------------------|------------|
| 3 years | -0.018 (0.800) | -0.510 (<0.001) | -0.558 (<0.001) |
| 5 years | -0.042 (0.547) | -0.464 (<0.001) | -0.473 (<0.001) |
| 7 years | -0.069 (0.320) | -0.428 (<0.001) | -0.416 (<0.001) |
| 10 years | -0.091 (0.187) | -0.342 (<0.001) | -0.338 (<0.001) |

### Table S6. Kendall τ threshold sensitivity

| τ Threshold | High-risk n | Composite ρ (p) |
|-------------|-------------|-----------------|
| > 0.1 | 19 | -0.060 (0.387) |
| > 0.2 | 9 | -0.091 (0.187) |
| > 0.3 | 4 | -0.042 (0.547) |
| > 0.4 | 1 | -0.029 (0.678) |
| > 0.5 | 1 | 0.049 (0.478) |

### Table S7. Monte Carlo sensitivity: var_tau ρ under WHO CI perturbation

| Statistic | Value |
|-----------|-------|
| Original (unperturbed) var_tau ρ | 0.728 |
| Mean perturbed var_tau ρ | 0.469 |
| 95% range of perturbed ρ | [0.393, 0.559] |
| % of MC samples with ρ > 0.5 | 25.0% |
| % of MC samples with ρ > 0.3 | >99% |

### Table S8. Within-region analysis: variance tau → test-period BMI≥25% change

| WHO Region | n | var_tau ρ | p-value |
|-----------|---|-----------|---------|
| Americas (AMR) | 37 | 0.743 | <0.0001 |
| Eastern Mediterranean (EMR) | 22 | 0.925 | <0.0001 |
| Europe (EUR) | 52 | 0.663 | <0.0001 |
| Western Pacific (WPR) | 31 | 0.850 | <0.0001 |
| Africa (AFR) | 47 | 0.263 | 0.074 |
| South-East Asia (SEAR) | 10 | -0.127 | 0.727 |

### Table S9. Bootstrap 95% CIs for cross-sectional EWS associations

| Parameter | Point Estimate | 95% Bootstrap CI |
|-----------|---------------|-----------------|
| Composite ρ | -0.042 | [-0.177, 0.096] |
| Skewness τ ρ | -0.464 | [-0.565, -0.347] |
| CV τ ρ | -0.473 | [-0.575, -0.365] |
| Variance τ ρ | 0.080 | [-0.048, 0.197] |
| Autocorrelation τ ρ | 0.013 | [-0.127, 0.143] |

### Table S10. Sex-stratified EWS analysis

| EWS Indicator | Male ρ (p) | Female ρ (p) |
|---------------|-----------|-------------|
| Composite | -0.087 (0.210) | -0.008 (0.909) |
| Variance τ | -0.046 (0.507) | 0.140 (0.042) |
| Autocorrelation τ | -0.183 (0.008) | -0.117 (0.091) |
| Skewness τ | -0.456 (<0.001) | -0.411 (<0.001) |
| CV τ | -0.443 (<0.001) | -0.489 (<0.001) |

### Table S11. OLS regression: socioeconomic predictors of EWS composite score (n=145)

| Variable | β (95% CI) | p-value |
|----------|-----------|---------|
| GDP per capita | -0.121 (-0.267, 0.024) | 0.101 |
| Urbanization rate | -0.244 (-0.375, -0.112) | <0.001 |
| Health expenditure (% GDP) | -0.081 (-0.203, 0.041) | 0.190 |
| Population 65+ | 0.105 (-0.038, 0.249) | 0.146 |
| **R²** | **0.179** | |

### Table S12. OLS regression: socioeconomic predictors of total BMI change (n=145)

| Variable | β (95% CI) | p-value |
|----------|-----------|---------|
| GDP per capita | -1.042 (-3.242, 1.158) | 0.355 |
| Urbanization rate | 1.826 (-0.167, 3.819) | 0.075 |
| Health expenditure (% GDP) | -2.003 (-3.851, -0.156) | 0.035 |
| Population 65+ | -4.371 (-6.546, -2.196) | <0.001 |
| **R²** | **0.231** | |

---

## Supplementary Figures

### Figure S1. EWS overview
Distribution of EWS indicators across 210 countries and association with BMI trajectories.

### Figure S2. Country examples
BMI time series with EWS indicators for selected countries.

### Figure S3. Sensitivity analysis
(A) Window size vs composite correlation, (B) tau threshold vs number of high-risk countries, (C) individual EWS indicators by window size, (D) bootstrap distribution of high-risk vs low-risk BMI difference, (E) bootstrap distribution of composite rho, (F) sensitivity to minimum data length.

### Figure S4. Country case studies with EWS time series
BMI trends with variance, autocorrelation, skewness, and CV over time for Indonesia, Kazakhstan, USA, and UK, showing training/test period split at 2014.

---

## Data Availability

All data are publicly available: WHO GHO (https://ghoapi.azureedge.net/api), World Bank (https://api.worldbank.org/v2). Analysis code and processed datasets available at [GitHub repository].
