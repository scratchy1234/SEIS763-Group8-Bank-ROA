# Predicting Bank Return on Assets One Year Ahead

SEIS 763 Machine Learning — Group 8

## Research
We compare next-year bank ROA forecasts using 14 FDIC Q4 files (2011–2024), 22 financial predictors, and 73,212 matched bank-year pairs. Eleven methods are evaluated on 23,905 bank-year observations over five chronological outer validation years, with five earlier tuning folds per year.

## Main findings
| Method | Mean annual MAE (ROA percentage points) |
|---|---:|
| Current-ROA persistence | 0.4520 |
| Ridge (22 features) | 0.462920 |
| Forward selection (6 features) + Ridge | 0.462933 |
| PCA + Ridge | 0.465116 |
| Full RBF Kernel PCA + Ridge | 0.647362 |

Persistence achieved the lowest mean annual MAE. Forward selection retained similar Ridge accuracy with fewer inputs. Neither dimensionality reduction method improved the tested Ridge baseline. These historical results are not causal findings or guarantees of future performance.

## Repository status
Research summary available. Reproducibility files and team-approved report materials are pending upload. The course submission and presentation are separate deliverables and remain subject to team review.

## Data source
[FDIC BankFind Suite](https://banks.data.fdic.gov/bankfind-suite/bulkdata)

The data are reported institutional financial records, not simulated data.
