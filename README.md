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

## Project files
- `docs/Original_Proposal.pdf`: original research proposal.
- `docs/Group8_Working_Draft.docx`: editable report for team review.
- `main notebook.ipynb`: original experiment notebook with saved outputs.
- `utils/`: original training, dependency, numerical-test, and verification files.
- `data/`: 14 original FDIC Q4 CSV files (2011–2024); **upload pending**.

[Course project requirements](https://drive.google.com/file/d/1BOf3cPQgoJHajYYTNmqSblpjNvaG3pDQ/view) (Drive access may be required).

## Reproduce the experiment
Once all 14 data files have been added, run from the repository root:

```bash
python -m pip install -r utils/requirements.txt
python -m jupyter notebook "main notebook.ipynb"
```

Choose Run All in Jupyter. Alternatively:

```bash
python -m utils.full_rebuild_v17 --mode full --work-dir ../Group8_Independent_Full_Retrain
```

Full-sample Kernel PCA is computationally intensive. The helpers use resumable checkpoints in a separate workspace. The model modules have been independently rerun; a separate fresh notebook Run All has not been completed. Saved notebook outputs are available for review. No 2025 target data are used.

## Team review and submission
The working draft remains open for team contributions. Add the agreed final report and presentation after team review. The official course submission is a separate ZIP containing `project report.pdf`, `main notebook.ipynb`, `main notebook.html`, `data/`, `utils/`, and `README.txt`.

Do not commit temporary outputs, checkpoints, local environments, duplicate drafts, or private communications.

## Data source
[FDIC BankFind Suite](https://banks.data.fdic.gov/bankfind-suite/bulkdata). The data are reported institutional financial records, not simulated data.
