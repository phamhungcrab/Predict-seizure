> **Pilot Scope Notice (`chb01` `A1` `Fold 0`, `n_events=2` in `outer_test`):** Single-fold pilot results validate end-to-end zero-leakage calibration, decoupled alarm hysteresis, and statistical risk-control mechanics; clinical target achievement requires full pooled multi-fold evaluation.

### 1. Outer-Test Clinical & Window-Level Evaluation Summary
| Experiment | Protocol | Fold | Threshold | TP/Events | Sensitivity | FAR/h | ROC-AUC | AP | PR-AUC | Median Warning | TIW |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `phase03_cnn_bilstm_chb01_a1` | `A1` | `0` | APT (0.7447) | 2/2 | 100.0% | 0.283 | 0.9058 | 0.4080 | 0.4072 | 1124.0s | 1.75% |
| `phase03_cnn_bilstm_chb01_a1` | `A1` | `0` | LTT (inf / abstained) | 0/2 | 0.0% | 0.000 | 0.9058 | 0.4080 | 0.4072 | N/A | 0.00% |

### 2. Historical DOCX (`29-EDF` Archival Context) vs Project Multi-Fold Targets
| Reference Benchmark | Sensitivity | FAR/h | ROC-AUC | AUC-PR | Median Warning | Comparability Note |
|---|---|---|---|---|---|---|
| DOCX Historical (29-EDF subset, archival context) | 71.4% | 0.410 | 0.792 | 0.272 | 570.0s | Archival 29-EDF subset & legacy post-processing (non-comparable to 42-EDF `A1`) |
| Project Target (Full Multi-Fold Protocol) | >=80.0% | <=0.500 | >=0.750 | >=0.500 | >=120.0s | Assessed on pooled multi-fold `outer_test` (not single-fold pilot) |

### 3. Complete Clinical Alarm Policy, Exposure & Statistical Guarantee Provenance
| Field | APT | LTT |
|---|---|---|
| Calibration method | `temperature_scaling (FITTED, fit=inner_validation)` | `temperature_scaling (FITTED, fit=inner_validation)` |
| Score threshold | `0.744709` | `inf` |
| FP-on | 0.50 | 0.50 |
| FP-off | 0.25 | 0.25 |
| FP duration | 60.0s | 60.0s |
| Suppression duration | 900.0s (post_deactivation) | 900.0s (post_deactivation) |
| Actual monitored hours | 8.0639h | 8.0639h |
| Interictal hours | 7.0667h | 7.0667h |
| Alarm-eligible hours | 6.5764h | 6.9972h |
| FA count | 2 | 0 |
| FN_LATE | 0 | 0 |
| FN_MISS | 0 | 2 |
| Events without eligible coverage | 0 | 0 |
| Invalid/missing windows | 0 invalid/missing (0 bundle errors; 24 SPH/ictal/postictal excluded from ranking) | 0 invalid/missing (0 bundle errors; 24 SPH/ictal/postictal excluded from ranking) |
| Clopper-Pearson 95% CI | [15.8%, 100.0%] | [0.0%, 84.2%] |
| Snyder Poisson & TIW p-values | Poisson p=0.01635; TIW p=0.000306 | Poisson p=1; TIW p=1 |
| Statistical guarantee status | `APT_SELECTED_HEURISTIC_NO_FORMAL_RISK_BOUND` | `LTT_ABSTAINED_NO_CERTIFIED_THRESHOLD` (STRICT_ABSTAINED) |
