# Early Warning Signals of Obesity Trajectory Transitions: A Complex Systems Analysis across 210 Countries, 1980–2024

**Dongdong Zhang**

Wuwei Center for Disease Control and Prevention, Wuwei, China

**Corresponding author:** Dongdong Zhang, mcmojiepan@gmail.com

---

## Abstract

**Background:** The global obesity epidemic exhibits heterogeneous trajectories—some nations accelerate while others plateau. Complex systems theory predicts that systems approaching critical transitions exhibit "early warning signals" (EWS) including rising variance and autocorrelation. Whether EWS can prospectively identify countries at risk of obesity acceleration has not been tested.

**Methods:** Pseudo-prospective validation across 210 countries using WHO BMI data (1980–2024, 9,450 country-year observations). EWS indicators (variance, autocorrelation, skewness, CV) were computed from training-period data (1980–2014) using 5-year rolling windows. We tested whether training-period EWS predicted BMI changes in the independent test period (2015–2024). Kendall's tau quantified EWS trends. Robustness was assessed via bootstrap CIs, Monte Carlo perturbation of WHO estimation uncertainty, cluster-robust spatial analysis, and seven alternative temporal splits.

**Results:** Training-period variance tau strongly predicted test-period BMI≥25% change (Spearman ρ = 0.728, p < 0.0001, 95% bootstrap CI [0.654, 0.783]; AUC = 0.878 for classifying accelerating vs. non-accelerating countries). After Monte Carlo perturbation accounting for WHO data uncertainty, the conservative estimate was ρ ≈ 0.47 (95% range: 0.39–0.56). All four individual EWS indicators were significant prospective predictors. For BMI≥30%, variance tau (ρ = 0.391) and skewness tau (ρ = 0.247) were significant. Cluster-robust analysis confirmed signal persistence after accounting for regional autocorrelation (ICC = 0.472). Prediction was robust across seven split years (2004–2018). Eighteen high-EWS countries did not subsequently accelerate, indicating that EWS should be interpreted as risk identification rather than deterministic prediction.

**Conclusions:** EWS from complex systems theory can prospectively identify countries susceptible to obesity acceleration. Variance trends measured from historical data offer a quantitative, theory-driven framework for global obesity surveillance.

**Keywords:** early warning signals, obesity, critical transitions, complex systems, global health, surveillance

---

## Introduction

The global obesity epidemic represents one of the most significant public health challenges of the 21st century [1,2]. Recent analyses confirmed that over 1 billion people worldwide now live with obesity [3], with prevalence plateauing in high-income countries while continuing to accelerate in low- and middle-income nations [4,5,20]. Understanding whether countries are approaching critical transitions in their obesity trajectories—such as sudden acceleration or stabilization—is essential for timely public health intervention.

Complex systems approaching critical transitions exhibit generic statistical signatures known as "early warning signals" (EWS) [6,7]. As a system loses resilience, its recovery from perturbations slows ("critical slowing down"), manifesting as rising variance, autocorrelation, and changing distributional shape [8-10]. These EWS have successfully predicted critical transitions in ecological [11,12], climate [13,14], and financial systems [6], and have recently been extended to individual-level chronic disease [15,16] (Figure 1; Supplementary Figures S1–S2). However, EWS have never been applied to population-level obesity transitions across countries.

Jaacks et al. proposed a four-stage model of the obesity transition [17], in which countries progress from obesity concentrated in high-socioeconomic groups (Stage 1) through spread to both sexes and lower socioeconomic groups (Stages 2–3) to eventual plateau (Stage 4). We hypothesized that prospective EWS signals correspond to the Stage 2–3 transition (nutritional transition, within-population behavioral divergence generating rising variance), while cross-sectional EWS computed over the full period reflect the Stage 4 transition (approach to plateau, negative skewness/CV trends).

This study addresses three questions: (1) Can EWS be computed from national BMI time series across 210 countries? (2) Do training-period EWS prospectively predict future obesity acceleration? (3) How do prospective and cross-sectional EWS complement each other in characterizing obesity transitions?

---

## Methods

### Data sources

We obtained age-standardized BMI≥25% and BMI≥30% prevalence for 210 WHO member states from 1980 to 2024 [18]. WHO estimates are derived from a Bayesian hierarchical model integrating heterogeneous survey data; the mean 95% CI width was 5.8 percentage points, reflecting estimation uncertainty (Supplementary Methods). World Bank socioeconomic indicators and WHO life expectancy data were also obtained [19].

### EWS computation

For each country's BMI time series, we computed four EWS indicators using 5-year rolling windows: (1) variance, (2) lag-1 autocorrelation, (3) skewness, and (4) coefficient of variation (CV). Kendall's tau quantified EWS trend direction [21]. A composite score (0–4) counted indicators with tau > 0.3 (chosen a priori based on the rationale that concordant signals provide stronger evidence of critical slowing down [6]). Sensitivity analyses confirmed robustness across window sizes (3–10 years) and tau thresholds (0.1–0.5), consistent with variance-based EWS methodology [25] and Kendall tau best practices [27].

### Pseudo-prospective validation

The full time series was split into training (1980–2014, 35 years) and test (2015–2024, 10 years) periods. EWS were computed exclusively from training data; test-period BMI change served as the outcome. We assessed: (1) Spearman correlations between EWS and test-period change; (2) ROC analysis for classifying "accelerating" vs. "non-accelerating" countries (above vs. below median test-period rate); (3) stability across seven split years (2004–2018).

### Sensitivity analyses

Robustness was assessed via: (1) bootstrap CIs (1,000 resamples [22]); (2) Monte Carlo perturbation (200 iterations) adding noise proportional to country-specific WHO CI widths; (3) cluster-robust analysis resampling countries within WHO regions; (4) region-demeaned analysis removing between-region variation; (5) sex-stratified analyses; (6) BMI≥30% as secondary outcome.

### Statistical analysis

All analyses used Python 3.13 (pandas, scipy, sklearn). Statistical significance was defined as p < 0.05 (two-sided). Full code is available at [GitHub repository].

---

## Results

### Sample characteristics

The analytic sample included 210 countries with 9,450 country-year observations (1980–2024). Mean BMI change rate was 0.538 percentage points/year (SD = 0.321). EWS Kendall tau values varied substantially (Table 1). Four countries met the cross-sectional high-risk criterion (composite ≥ 3): Zimbabwe, Latvia, Moldova, and Ukraine (Supplementary Table S1).

### Prospective prediction: training-period EWS → test-period BMI change

Training-period EWS strongly predicted test-period BMI≥25% change (Table 2, Figure 2). The composite score achieved ρ = 0.452 (p < 0.0001, 95% CI [0.326, 0.557]). Most remarkably, variance tau alone achieved ρ = 0.728 (p < 0.0001, 95% CI [0.654, 0.783]) with an AUC of 0.878 for classifying accelerating vs. non-accelerating countries. All four individual indicators were significant: autocorrelation tau ρ = 0.277, skewness tau ρ = 0.228, CV tau ρ = 0.213 (all p < 0.01).

For BMI≥30%, variance tau (ρ = 0.391, p < 0.0001) and skewness tau (ρ = 0.247, p = 0.0003) were significant prospective predictors, while the composite was not (ρ = 0.085, p = 0.220; Table 3).

**Table 1. Distribution of EWS Kendall tau values across 210 countries**

| EWS Indicator | Mean | SD | Median | Min | Max |
|---------------|------|-----|--------|-----|-----|
| Variance τ | 0.117 | 0.623 | 0.085 | -0.956 | 1.000 |
| Autocorrelation τ | -0.219 | 0.274 | -0.251 | -0.739 | 0.695 |
| Skewness τ | -0.417 | 0.222 | -0.425 | -0.947 | 0.367 |
| CV τ | -0.432 | 0.507 | -0.632 | -0.965 | 0.962 |
| Composite Score | 0.595 | 0.766 | 0 | 0 | 3 |

**Table 2. Prospective prediction: training-period EWS → test-period BMI≥25% change (n = 210)**

| EWS Indicator | Spearman ρ | p-value | 95% Bootstrap CI |
|---------------|-----------|---------|-----------------|
| Composite Score | 0.452 | <0.0001 | [0.326, 0.557] |
| Variance τ | 0.728 | <0.0001 | [0.654, 0.783] |
| Autocorrelation τ | 0.277 | <0.0001 | [0.143, 0.397] |
| Skewness τ | 0.228 | 0.0009 | [0.093, 0.355] |
| CV τ | 0.213 | 0.002 | [0.072, 0.342] |

Variance tau AUC = 0.878 (95% CI by bootstrap); composite AUC = 0.731. Countries with composite ≥ 3 (n = 11) showed mean test-period BMI increase of 4.6 (SD = 3.1) vs. 4.1 (SD = 3.5) for composite ≤ 1 (n = 158, p = 0.64), indicating that EWS are better interpreted continuously than categorically. Eleven countries met the prospective high-risk criterion (composite ≥ 3; Supplementary Table S2).

**Table 3. Prospective prediction: training-period EWS → test-period BMI≥30% change (n = 210)**

| EWS Indicator | Spearman ρ | p-value |
|---------------|-----------|---------|
| Composite Score | 0.085 | 0.220 |
| Variance τ | 0.391 | <0.0001 |
| Autocorrelation τ | 0.158 | 0.022 |
| Skewness τ | 0.247 | 0.0003 |
| CV τ | -0.082 | 0.239 |

### Robustness and sensitivity

Prediction was consistent across seven split years (2004–2018), with monotonic increase for longer training periods: composite ρ from 0.206 (25-year training) to 0.497 (39-year training); variance tau ρ from 0.617 to 0.735 (Supplementary Table S4). Results were robust across window sizes (3–10 years) and tau thresholds (0.1–0.5) (Supplementary Tables S5–S6; Supplementary Figure S3).

Monte Carlo perturbation accounting for WHO estimation uncertainty attenuated the variance tau correlation from 0.728 to a mean of 0.469 (95% range: 0.393–0.559), confirming robustness while indicating that the unperturbed estimate overstates the effect size (Supplementary Table S7). Cluster-robust analysis (resampling within WHO regions) yielded var_tau ρ = 0.720 (95% CI [0.508, 0.878], p < 0.001), and region-demeaned analysis yielded ρ = 0.722 (p < 0.0001), confirming that the signal is not driven by between-region differences (Table 4).

**Table 4. Spatial robustness: cluster-corrected prospective EWS analysis**

| Analysis Method | var_tau ρ | 95% CI | p-value |
|----------------|-----------|--------|---------|
| Original (uncorrected) | 0.728 | [0.654, 0.783] | <0.0001 |
| Cluster bootstrap (region-level) | 0.720 | [0.508, 0.878] | <0.001 |
| Region-demeaned | 0.722 | — | <0.0001 |
| Region fixed-effects OLS | 0.736 (β) | SE = 0.042 | <0.0001 |

Within-region analysis confirmed significance in 4 of 6 WHO regions: Americas (ρ = 0.743), Eastern Mediterranean (ρ = 0.925), Europe (ρ = 0.663), Western Pacific (ρ = 0.850), all p < 0.0001 (Supplementary Table S8). Sex-stratified analysis showed consistent patterns for skewness and CV tau across sexes (Supplementary Table S9).

### Cross-sectional analysis and dual-framework interpretation

In contrast to prospective findings, cross-sectional analysis (full period) revealed negative associations: skewness tau ρ = -0.464 (p < 0.001) and CV tau ρ = -0.473 (p < 0.001) with total BMI change (Supplementary Table S3). This complementarity reflects distinct phases of the obesity transition: prospective EWS capture the build-up phase (Stage 2–3: rising variance as behavioral divergence increases during nutritional transition), while cross-sectional EWS capture the completion phase (Stage 4: negative skewness/CV as the population approaches plateau).

### Country case studies and counterfactual analysis

High-EWS countries experienced substantial test-period acceleration: Indonesia (composite = 3/4, variance tau = 1.000, test-period BMI≥25% change = +11.4pp) and Kazakhstan (composite = 4/4, +5.6pp). Zero-EWS countries plateaued: USA (composite = 0/4, +1.9pp) and UK (composite = 0/4, +0.8pp) (Figure 3, Supplementary Figure S4).

Among countries with variance tau > 0.5, 18 countries (predominantly post-Soviet states: Belarus, Estonia, Latvia, Poland, Ukraine) had below-median test-period acceleration. These "false positives" suggest that EWS signals can be triggered by non-obesogenic systemic disruptions (economic transitions, health system shocks), and that EWS should be interpreted as identifying susceptibility to rapid change rather than specifically predicting obesity acceleration.

### Global risk mapping

Substantial regional variation was observed (Figure 4). South-East Asia showed the highest mean variance tau (0.970), followed by Africa (0.634) and Europe (0.273). The approximate ICC was 0.472 (Kruskal-Wallis H = 50.36, p < 0.000001), indicating significant regional clustering.

---

## Discussion

This study provides the first global test of whether early warning signals from complex systems theory can prospectively identify countries at risk of obesity trajectory changes. Five key findings emerge.

**First**, training-period EWS—particularly variance trends—strongly predicted future obesity acceleration (variance tau ρ = 0.728, AUC = 0.878 for BMI≥25%). All four individual EWS indicators were significant prospective predictors. Monte Carlo analysis yielded a conservative estimate of ρ ≈ 0.47 after accounting for WHO data uncertainty, and cluster-robust spatial analysis confirmed signal persistence after accounting for regional autocorrelation.

**Second**, prediction was robust across methodological specifications. Stability analysis across seven split years showed a monotonic dose-response pattern (longer training → stronger prediction), ruling out time-window artifacts. Results were consistent for both BMI≥25 and BMI≥30.

**Third**, variance tau was the most powerful and consistent predictor. Among all EWS indicators, variance trends showed the strongest prospective association, suggesting that monitoring variance in national BMI time series—a computationally simple metric—could serve as a practical "check engine light" for obesity trajectory transitions [7,31].

**Fourth**, prospective and cross-sectional EWS capture complementary phases of the obesity transition. Prospective EWS (positive association with future change) correspond to Jaacks Stage 2–3 (nutritional transition, behavioral divergence generating rising variance), while cross-sectional EWS (negative skewness/CV associations) correspond to Stage 4 (approach to plateau, compression of BMI distribution). This dual-framework interpretation represents a conceptual advance for applying EWS to population health.

**Fifth**, 18 "false positive" countries (high EWS but no subsequent acceleration, predominantly post-Soviet states) demonstrate that EWS can be triggered by non-obesogenic disruptions. This limits deterministic prediction but does not undermine the utility of EWS as risk identification when combined with contextual information about local drivers.

### Comparison with existing literature

Our study complements three major recent analyses. The NCD-RisC (2026, Nature) documented that obesity is plateauing in high-income countries while accelerating in LMICs [4]; our study adds a prospective dimension by identifying countries susceptible to continued acceleration. Kerr et al. (2025, Lancet) identified countries "at a tipping point" using conventional epidemiology [3]; our study provides a formal mathematical test of tipping point dynamics with demonstrated predictive validity. Trefois et al. (2015) reviewed critical slowing down in chronic disease at the individual level [16]; our study extends this to population level across 210 countries, complemented by methodological advances in EWS detection [23,24] and applications to other complex health transitions [28,29].

### Policy implications

EWS computed from routinely collected BMI surveillance data can serve as a quantitative risk identification framework for global obesity surveillance. Countries with rising variance trends should receive intensified prevention attention, particularly given the childhood origins of adult obesity [30]. However, the 18 false positives demonstrate that EWS must be combined with contextual assessment of local drivers (economic transitions, food system changes, policy environments). The AUC of 0.878 was computed by dichotomization at the median, which may overstate practical performance; continuous risk scores are recommended over binary classification. Supplementary analyses examining socioeconomic predictors of EWS and BMI change patterns are provided in Supplementary Tables S10–S12.

### Limitations

Several limitations should be noted. (1) The pseudo-prospective design simulates but does not replicate true prospective prediction. (2) WHO BMI estimates carry estimation uncertainty (mean CI width: 5.8pp), though Monte Carlo analysis confirmed robustness. (3) Significant regional clustering (ICC = 0.472) violates independence assumptions, though cluster-robust analysis confirmed signal persistence. (4) The ecological design precludes individual-level inference. (5) Annual data provide relatively low temporal resolution for EWS. (6) The composite score added limited value beyond variance tau alone. (7) The AUC from dichotomization may overstate practical discriminatory ability. (8) EWS can be triggered by non-obesogenic disruptions, limiting specificity, though causal systems approaches may help disentangle obesity-specific from general systemic signals [32].

### Conclusions

EWS from complex systems theory have genuine prospective validity for identifying countries at risk of obesity acceleration. Variance trends measured from historical data can indicate susceptibility to rapid BMI growth (conservative estimate ρ ≈ 0.47 after accounting for data uncertainty). EWS should be interpreted as risk identification—best combined with contextual information about local drivers—rather than deterministic prediction. Future research should focus on true prospective validation, integration with machine learning approaches [26], and extension to sub-national levels [33].

---

## References

1. Ng M, Fleming T, Robinson M, et al. Global, regional, and national prevalence of overweight and obesity in children and adults during 1980-2013: a systematic analysis for the Global Burden of Disease Study 2013. *Lancet*. 2014;384(9945):766-781.
2. Afshin A, Forouzanfar MH, Reitsma MB, et al. Health effects of overweight and obesity in 195 countries over 25 years. *N Engl J Med*. 2017;377(1):13-27.
3. Ng M, Sbarra A, Zhu J, et al. Global, regional, and national prevalence of adult overweight and obesity, 1990-2021, with forecasts to 2050. *Lancet*. 2025;403(10433):925-939.
4. Zhou B, Phelps NH, et al. Obesity rise plateaus in developed nations and accelerates in developing nations: a 45-year global analysis. *Nature*. 2026;653:510-518.
5. Koliaki C, Liakos S, Gogos A, et al. Update on the obesity epidemic: after the sudden rise, is the upward trajectory beginning to flatten? *Curr Obes Rep*. 2023;12(4):514-528.
6. Scheffer M, Bascompte J, Brock WA, et al. Early-warning signals for critical transitions. *Nature*. 2009;461(7260):53-59.
7. Scheffer M, Carpenter SR, Lenton TM, et al. Anticipating critical transitions. *Science*. 2012;338(6105):344-348.
8. Holling CS. Resilience and stability of ecological systems. *Annu Rev Ecol Syst*. 1973;4:1-23.
9. van Nes EH, Scheffer M. Slow recovery from perturbations as a generic indicator of a nearby catastrophic shift. *Am Nat*. 2007;169(6):738-747.
10. Dakos V, Carpenter SR, Brock WA, et al. Methods for detecting early warnings of critical transitions in time series. *PLoS ONE*. 2012;7(7):e41010.
11. Carpenter SR, Brock WA, Batt RD, et al. Early warnings of regime shifts: a whole-ecosystem experiment. *Science*. 2011;332(6033):1079-1082.
12. Drake JM, Griffen BD. Early warning signals of extinction in deteriorating environments. *Nature*. 2010;467(7314):456-459.
13. Lenton TM, Held H, Kriegler E, et al. Tipping elements in the Earth's climate system. *Proc Natl Acad Sci U S A*. 2008;105(6):1786-1793.
14. Boers N. Observation-based early-warning signals for a collapse of the Atlantic Meridional Overturning Circulation. *Nat Clim Chang*. 2021;11(8):680-688.
15. van de Leemput IA, Wichers M, Cramer AOJ, et al. Critical slowing down as early warning for the onset and termination of depression. *Proc Natl Acad Sci U S A*. 2014;111(1):87-92.
16. Trefois C, Antony PMCA, Gonçalves J, et al. Critical transitions in chronic disease: transferring concepts from ecology to systems medicine. *Curr Opin Biotechnol*. 2015;34:48-55.
17. Jaacks KM, Vandevijvere S, Chen X, et al. The obesity transition: stages of the global epidemic. *Lancet Diabetes Endocrinol*. 2019;7(3):231-240.
18. World Health Organization. Global Health Observatory Data Repository. Geneva: WHO; 2024.
19. World Bank. World Development Indicators. Washington, DC: World Bank Group; 2024.
20. Swinburn BA, Kraak VI, Allender S, et al. The global syndemic of obesity, undernutrition, and climate change: the Lancet Commission report. *Lancet*. 2019;393(10173):791-846.
21. Chen S, Ghadami A, Epureanu BI. Practical guide to using Kendall's tau in the context of forecasting critical transitions. *R Soc Open Sci*. 2022;9(7):211346.
22. Mudelsee M. Estimating Pearson's correlation coefficient with bootstrap confidence interval from serially dependent time series. *Math Geol*. 2003;35(6):651-665.
23. Dakos V, Carpenter SR, van Nes EH, Scheffer M. Resilience indicators: prospects and limitations for early warnings of regime shifts. *Philos Trans R Soc B*. 2015;370(1659):20130263.
24. Southall E, Goater A, Norman R, et al. Early warning signals of infectious disease transitions: a review. *J R Soc Interface*. 2021;18(182):20210510.
25. Dakos V, van Nes EH, D'Odorico P, Scheffer M. Robustness of variance and autocorrelation as indicators of critical slowing down. *Ecology*. 2012;93(11):2640-2651.
26. Bury TM, Sujith RI, Pavithran I, et al. Deep learning for early warning signals of tipping points. *Proc Natl Acad Sci U S A*. 2021;118(39):e2106140118.
27. Dakos V, Lenton TM. Tipping point detection and early warnings in climate, ecological, and human systems. *Earth Syst Dyn*. 2024;15(4):1117-1145.
28. Ford ND, Patel SA, Narayan KMV. Obesity in low- and middle-income countries: burden, drivers, and emerging challenges. *Annu Rev Public Health*. 2017;38:145-164.
29. Templin T, Cravo Oliveira Hashiguchi T, Thomson B, et al. The overweight and obesity transition from the wealthy to the poor. *PLoS Med*. 2019;16(11):e1002968.
30. Lobstein T, Jackson-Leach R, Moodie ML, et al. Child and adolescent obesity. *Lancet*. 2015;385(9983):2531-2554.
31. Rutter H, Savona N, Glonti K, et al. The need for a complex systems model of evidence for public health. *Lancet*. 2017;390(10112):2602-2604.
32. Galea S, Riddle M, Kaplan GA. Causal thinking and complex system approaches in epidemiology. *Int J Epidemiol*. 2010;39(1):978-987.
33. Frerichs L, Skiles B, Trogdon J, et al. Dynamic empirically-based model for understanding future obesity trends. *Am J Prev Med*. 2019;56(1):52-61.

---

## Figure Legends

**Figure 1. EWS concept and overview.** (A) Schematic of critical slowing down and EWS indicators. (B) Distribution of EWS Kendall tau values across 210 countries. (C) Association between EWS and BMI trajectories.

**Figure 2. Pseudo-prospective validation.** (A) Composite EWS score vs. test-period BMI≥25% change. (B) Variance tau vs. test-period BMI≥25% change. (C) ROC curves for classifying accelerating vs. non-accelerating countries. (D) Stability across seven split years.

**Figure 3. Country case studies.** BMI≥25% trends with EWS variance for Indonesia (high EWS, +11.4pp test change), Kazakhstan (composite 4/4, +5.6pp), USA (zero EWS, +1.9pp plateau), and UK (zero EWS, +0.8pp plateau). Dashed line: train/test split at 2014.

**Figure 4. Global EWS risk map.** Choropleth world map colored by training-period (1980–2014) variance tau. Regional summary: SEAR (mean var_tau = 0.970), AFR (0.634), EUR (0.273), AMR (0.094), EMR (0.088), WPR (-0.171). ICC = 0.472, p < 0.000001. Colorblind-safe palette (Tol 2011).

---

## Data Availability

All data are publicly available: WHO GHO (https://ghoapi.azureedge.net/api), World Bank (https://api.worldbank.org/v2). Analysis code at [GitHub repository].

## Author Contributions

Conceptualization, methodology, data analysis, and writing: DZ.

## Competing Interests

The author declares no competing interests.

## Ethics

This study used publicly available, de-identified data and did not require ethical review.
