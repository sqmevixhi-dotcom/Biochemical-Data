# Results summary (10 replicates; mean ± SD)

## Cohort

- DILI: 12.95 ± 0.23 %; severe DILI: 3.64 ± 0.18 %
- Median simulated onset day (first day meeting the definition): 7.00 ± 0.00
- DILI cases already meeting the definition at or before day 7: 52.32 ± 1.12 %
- Benign rises among non-DILI patients on anti-TB therapy: 17.73 ± 0.50 %
- DILI incidence by site: H1 14.42 ± 0.54, H2 13.65 ± 0.68, H3 13.37 ± 0.59, H4 11.77 ± 0.58, H5 10.86 ± 0.38

## Table 1. Early detection, pooled test set (%)

| Model | AUROC | AUPRC | Sens. at 90% spec. | Severe AUROC | Severity F1 | Pattern F1 | ECE | Brier |
|---|---|---|---|---|---|---|---|---|
| Local MLPs | 94.79 ± 1.29 | 86.37 ± 3.05 | 87.20 ± 3.15 | 94.67 ± 1.67 | 74.97 ± 3.14 | 54.82 ± 7.10 | 1.38 ± 0.48 | 3.99 ± 0.52 |
| FedAvg logistic | 95.69 ± 0.86 | 88.18 ± 2.26 | 88.66 ± 2.68 | 95.62 ± 1.78 | 78.00 ± 2.59 | 64.61 ± 6.12 | 1.13 ± 0.34 | 3.64 ± 0.39 |
| FedProx MLP | 96.37 ± 0.58 | 90.44 ± 1.46 | 91.00 ± 1.61 | 96.14 ± 1.31 | 81.84 ± 2.73 | 74.13 ± 5.26 | 1.39 ± 0.45 | 3.20 ± 0.29 |
| Personalised heads | 96.27 ± 0.64 | 90.20 ± 1.48 | 90.53 ± 1.36 | 96.00 ± 1.21 | 80.42 ± 2.73 | 70.45 ± 5.81 | 1.26 ± 0.53 | 3.23 ± 0.30 |
| Proposed: FedAvg MLP + federated calibration | 96.36 ± 0.58 | 90.43 ± 1.48 | 91.20 ± 1.51 | 96.16 ± 1.28 | 81.95 ± 2.63 | 74.28 ± 4.92 | 1.35 ± 0.46 | 3.19 ± 0.29 |
| Centralised MLP † | 96.50 ± 0.61 | 90.63 ± 1.37 | 91.12 ± 1.65 | 96.27 ± 1.69 | 81.84 ± 2.21 | 76.35 ± 5.63 | 1.43 ± 0.47 | 3.17 ± 0.25 |
| Centralised GBDT † | 97.59 ± 0.48 | 92.54 ± 0.92 | 93.24 ± 1.22 | 97.76 ± 1.54 | 86.20 ± 1.40 | 84.51 ± 2.71 | 1.17 ± 0.44 | 2.81 ± 0.21 |

Federated temperature T* range: 1.08–1.25. ECE before/after federated temperature scaling: 1.29 ± 0.29 → 1.35 ± 0.46

## Per-hospital test performance (proposed vs local)

| Hospital | Local AUROC | Federated AUROC | Local pattern F1 | Federated pattern F1 |
|---|---|---|---|---|
| H1 | 93.50 ± 2.34 | 95.21 ± 1.66 | 56.16 ± 9.43 | 74.47 ± 9.93 |
| H2 | 95.78 ± 1.29 | 96.24 ± 0.98 | 53.51 ± 12.86 | 72.66 ± 8.45 |
| H3 | 94.59 ± 2.91 | 96.67 ± 1.37 | 48.38 ± 10.46 | 72.69 ± 11.33 |
| H4 | 96.16 ± 1.56 | 97.54 ± 0.85 | 54.81 ± 11.33 | 72.02 ± 9.19 |
| H5 | 93.90 ± 3.22 | 96.22 ± 1.46 | 50.65 ± 10.03 | 76.64 ± 8.14 |

## Table 2. Leave-one-hospital-out (%)

| Held-out | Single-hospital AUROC | Federated AUROC | Own local AUROC | Single-hospital pattern F1 | Federated pattern F1 | Own local pattern F1 |
|---|---|---|---|---|---|---|
| H1 | 90.83 ± 3.13 | 94.91 ± 1.37 | 93.50 ± 2.34 | 47.11 ± 6.29 | 68.34 ± 12.48 | 56.16 ± 9.43 |
| H2 | 92.65 ± 2.13 | 95.33 ± 1.28 | 95.78 ± 1.29 | 44.82 ± 6.59 | 63.96 ± 13.76 | 53.51 ± 12.86 |
| H3 | 92.21 ± 2.59 | 95.83 ± 1.49 | 94.59 ± 2.91 | 47.09 ± 8.93 | 67.91 ± 11.71 | 48.38 ± 10.46 |
| H4 | 93.53 ± 2.57 | 97.29 ± 0.95 | 96.16 ± 1.56 | 45.04 ± 7.83 | 73.22 ± 7.86 | 54.81 ± 11.33 |
| H5 | 92.52 ± 1.77 | 95.90 ± 1.49 | 93.90 ± 3.22 | 51.28 ± 6.76 | 74.76 ± 10.57 | 50.65 ± 10.03 |
| Mean | 92.35 ± 1.64 | 95.85 ± 0.58 | 94.79 ± 1.38 | 47.07 ± 4.76 | 69.64 ± 6.59 | 52.70 ± 7.40 |

## Table 3. Prescribing-time risk (24 baseline features, %)

| Metric | Local MLPs | Federated MLP | Centralised MLP † |
|---|---|---|---|
| AUROC | 74.96 ± 1.42 | 76.85 ± 1.21 | 77.23 ± 1.37 |
| AUPRC | 35.83 ± 2.03 | 38.89 ± 2.39 | 39.32 ± 2.73 |
| ECE | 3.00 ± 0.68 | 2.29 ± 0.45 | 2.08 ± 0.54 |
| BRIER | 10.05 ± 0.13 | 9.73 ± 0.20 | 9.65 ± 0.20 |

Top-decile DILI rate 44.42 ± 2.66 % vs base rate 12.96 ± 0.21 % (lift 3.43 ± 0.18)

## Federated explanations

Top features by federated mean |φ| (averaged over replicates): day7_alt_uln (0.092), day7_bilirubin (0.053), n_hepatotoxic_drugs (0.029), day7_alp_uln (0.026), baseline_bilirubin (0.021), paracetamol_g_day (0.014), baseline_alp_uln (0.012), anti_tb_regimen (0.011), isoniazid_mg_kg (0.011), nausea_anorexia (0.011)

- Spearman ρ, federated vs pooled importance: 0.89 ± 0.04
- Spearman ρ, H1 vs federated: 0.87 ± 0.04
- Spearman ρ, H2 vs federated: 0.75 ± 0.09
- Spearman ρ, H3 vs federated: 0.83 ± 0.05
- Spearman ρ, H4 vs federated: 0.88 ± 0.04
- Spearman ρ, H5 vs federated: 0.73 ± 0.07
- Spearman ρ, φ(anti-TB) vs day-7 ALT among exposed: -0.19 ± 0.11
- Faithfulness: |Δp| top-5 0.18 ± 0.03 vs random-5 0.04 ± 0.01

**Counterfactuals – Day-7 detection (P ≥ 0.5):** 19.48 ± 3.97 % brought below threshold; mean risk 0.92 ± 0.01 → 0.80 ± 0.03
  Changes used: alcohol_use 14.8%, nevirapine 10.8%, methotrexate 9.4%, amox_clav 14.3%, antiepileptic 13.0%, herbal_supplement 14.0%, paracetamol_g_day 35.4%, isoniazid_mg_kg 11.7%

**Counterfactuals – Prescribing (top decile):** 96.42 ± 1.99 % brought below threshold; mean risk 0.52 ± 0.02 → 0.19 ± 0.01
  Changes used: alcohol_use 8.4%, nevirapine 16.2%, methotrexate 6.8%, amox_clav 9.6%, antiepileptic 7.1%, herbal_supplement 11.4%, paracetamol_g_day 49.1%, isoniazid_mg_kg 1.6%

## Paired t-tests over replicates (Holm–Bonferroni across 32 tests)

| Comparison | Mean A | Mean B | Diff | p (nominal) | p (Holm) | Significant |
|---|---|---|---|---|---|---|
| Detection auroc: proposed vs local | 96.36 | 94.79 | +1.57 | 0.000166 | 0.00382 | yes |
| Detection auprc: proposed vs local | 90.43 | 86.37 | +4.06 | 0.000173 | 0.00382 | yes |
| Detection pattern_f1: proposed vs local | 74.28 | 54.82 | +19.46 | 3.86e-07 | 1.16e-05 | yes |
| Detection ece: proposed vs local | 1.35 | 1.38 | -0.03 | 0.781 | 1 | no |
| Detection auroc: proposed vs FedProx | 96.36 | 96.37 | -0.01 | 0.0637 | 0.573 | no |
| Detection pattern_f1: proposed vs FedProx | 74.28 | 74.13 | +0.15 | 0.709 | 1 | no |
| Detection auroc: personalised vs proposed | 96.27 | 96.36 | -0.08 | 0.199 | 0.939 | no |
| Detection severity_f1: personalised vs proposed | 80.42 | 81.95 | -1.52 | 0.0112 | 0.157 | no |
| Detection auroc: centralised MLP vs proposed | 96.50 | 96.36 | +0.15 | 0.0753 | 0.602 | no |
| Detection pattern_f1: centralised MLP vs proposed | 76.35 | 74.28 | +2.07 | 0.0413 | 0.413 | no |
| ECE: calibrated vs uncalibrated FedAvg | 1.35 | 1.29 | +0.06 | 0.762 | 1 | no |
| H1 pattern_f1: proposed vs local | 74.47 | 56.16 | +18.31 | 0.000286 | 0.006 | yes |
| H1 auroc: proposed vs local | 95.21 | 93.50 | +1.70 | 0.000642 | 0.0122 | yes |
| H2 pattern_f1: proposed vs local | 72.66 | 53.51 | +19.14 | 0.00199 | 0.0359 | yes |
| H2 auroc: proposed vs local | 96.24 | 95.78 | +0.46 | 0.157 | 0.939 | no |
| H3 pattern_f1: proposed vs local | 72.69 | 48.38 | +24.31 | 8.68e-05 | 0.00217 | yes |
| H3 auroc: proposed vs local | 96.67 | 94.59 | +2.08 | 0.0282 | 0.339 | no |
| H4 pattern_f1: proposed vs local | 72.02 | 54.81 | +17.21 | 0.00054 | 0.0108 | yes |
| H4 auroc: proposed vs local | 97.54 | 96.16 | +1.38 | 0.0087 | 0.135 | no |
| H5 pattern_f1: proposed vs local | 76.64 | 50.65 | +25.98 | 0.000154 | 0.00369 | yes |
| H5 auroc: proposed vs local | 96.22 | 93.90 | +2.32 | 0.0113 | 0.157 | no |
| LOSO auroc: federated vs single-hospital | 95.85 | 92.35 | +3.50 | 1.22e-05 | 0.00034 | yes |
| LOSO auroc: federated vs own local | 95.85 | 94.79 | +1.06 | 0.00846 | 0.135 | no |
| LOSO pattern_f1: federated vs single-hospital | 69.64 | 47.07 | +22.57 | 6.22e-08 | 1.93e-06 | yes |
| LOSO pattern_f1: federated vs own local | 69.64 | 52.70 | +16.94 | 6.32e-06 | 0.000183 | yes |
| Prescribing auroc: federated vs local | 76.85 | 74.96 | +1.89 | 2.46e-05 | 0.00064 | yes |
| Prescribing auroc: federated vs centralised | 76.85 | 77.23 | -0.38 | 0.0315 | 0.346 | no |
| Prescribing auprc: federated vs local | 38.89 | 35.83 | +3.05 | 2.31e-05 | 0.000623 | yes |
| Prescribing auprc: federated vs centralised | 38.89 | 39.32 | -0.43 | 0.174 | 0.939 | no |
| Prescribing ece: federated vs local | 2.29 | 3.00 | -0.70 | 0.0067 | 0.114 | no |
| Prescribing ece: federated vs centralised | 2.29 | 2.08 | +0.21 | 0.088 | 0.616 | no |
| Faithfulness: top-5 vs random-5 removal | 0.18 | 0.04 | +0.14 | 3.25e-08 | 1.04e-06 | yes |

SDs and p-values describe simulation and training variability across regenerated cohorts, not uncertainty about performance in real patients.
