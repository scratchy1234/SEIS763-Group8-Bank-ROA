# Predicting Bank Return on Assets One Year Ahead

SEIS 763 Machine Learning — Group 8

## Research
We compare next-year bank ROA forecasts using 14 FDIC Q4 files (2011–2024), 22 financial predictors, and 73,212 matched bank-year pairs. Eleven methods are evaluated on 23,905 bank-year observations over five chronological outer validation years, with five earlier tuning folds per year and a one-predictor-year gap.

## Main findings
| Method | Mean annual MAE (ROA percentage points) |
|---|---:|
| Current-ROA persistence | 0.4520 |
| Ridge (22 features) | 0.462920 |
| Forward selection (6 features) + Ridge | 0.462933 |
| PCA + Ridge | 0.465116 |
| Full RBF Kernel PCA + Ridge | 0.647361 |

Persistence has the lowest mean annual MAE. Forward selection retains similar Ridge accuracy with fewer inputs. Neither dimensionality reduction method improves the tested Ridge baseline. The historical comparison does not establish causality or future performance.

## Project files
- `docs/Original_Proposal.pdf` — original research proposal.
- `docs/Group8_Working_Draft.docx` — editable report for team review.
- `main notebook.ipynb` — experiment entry point, with saved verified tables and figures.
- `main notebook.html` — HTML export of the executed notebook.
- `data/` — 14 original FDIC Q4 CSV files (2011–2024).
- `utils/` — model implementations, experiment runners, checks and dependencies.

[Course project requirements](https://drive.google.com/file/d/1BOf3cPQgoJHajYYTNmqSblpjNvaG3pDQ/view) (Drive access may be required).

## Code guide
| File in `utils/` | Purpose |
|---|---|
| `rebuild_experiments.py` | Main terminal entry point; checks inputs, prepares a separate workspace, runs both experiment groups, and verifies results. |
| `regression_methods.py` | Feature definitions, bank-year matching, chronological splits, train-only preprocessing, regression, feature selection, PCA and metrics. Contains a legacy kernel helper not used in the reported comparison. |
| `run_standard_experiments.py` | Fits the ten methods other than full Kernel PCA, including the two baselines. |
| `full_kernel_pca.py` | Full RBF kernel math, ARPACK reference implementation, component transforms, and Ridge prediction. |
| `blockwise_rbf_kernel.py` | Memory-bounded full RBF operator and restartable LOBPCG eigensolver. |
| `run_kernel_pca_experiments.py` | Runs and resumes the full Kernel PCA inner and outer experiments. |
| `verify_results.py` | Verifies all 162 inner grid scores and 55 model-year metrics against aligned predictions and metadata. |
| `kernel_pca_status.py` | Reports progress of a Kernel PCA run. Run it from the reproduction workspace. |
| `test_blockwise_rbf_kernel.py` | Tests full-kernel matrix calculations and resumed eigensolver. |
| `test_full_kernel_pca.py` | Compares full Kernel PCA with scikit-learn on a small test case and checks actual chronological folds. |
| `data_manifest.json` | Original FDIC file hashes and sample/fold metadata. |
| `requirements.txt`, `__init__.py` | Dependencies and Python package marker. |

The entry point calls the standard experiments, then the restartable full Kernel PCA runner, then the result verifier. The notebook uses the same entry point. The full-kernel math module also contains the alternative ARPACK reference runner; it is not an additional model in the eleven-method comparison.

## Quick start
From the repository root, preferably in a clean Python environment:

```bash
python -m pip install -r utils/requirements.txt
python -m utils.rebuild_experiments --mode smoke
```

The smoke check verifies all 14 input hashes, 25 chronological fold traces, and both numerical test suites. It does not train every model or validate the full model scores.

## Full reproduction

```bash
python -m jupyter notebook "main notebook.ipynb"
```

Choose Run All. Alternatively, use the terminal entry point:

```bash
python -m utils.rebuild_experiments --mode full --work-dir ../Group8_Reproduction_Workspace
```

The full run uses a separate workspace outside the source tree. To start a fresh run, choose a new empty directory. To resume, use the same directory with identical source files and numerical package versions. An unmarked or incompatible existing workspace is rejected instead of silently reusing old code or results.

Outputs in that workspace include `standard_results/`, `kernel_pca_results/`, `kernel_pca_checkpoints/`, and `verification/`. The final tables are `verification/full_11_model_summary.csv` and `verification/full_11_model_fold_metrics.csv`. Full-sample Kernel PCA is computationally intensive; the runtime depends on CPU, memory and software versions.

## Verification status
The maintained source was tested using Python 3.13.5 (NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0). A staged reproduction from raw data completed all 50 standard model-year fits, 162 Kernel PCA tuning scores, and five Kernel PCA outer fits. External recovery scripts supported the resumable exact-kernel computation. The formal verifier passed all 55 model-year scores. All five notebook code cells subsequently executed successfully against the completed signed workspace. An uninterrupted Run All starting in an empty workspace has not been verified. Saved notebook output retains the verified tables and figures; machine-specific absolute paths in console output are shown as portable labels. The original execution evidence is retained separately. No 2025 target data are used.

## Team review and submission
The working draft remains open for team contributions. Add the agreed final report and presentation after team review. The course submission is a separate ZIP containing `project report.pdf`, `main notebook.ipynb`, `main notebook.html`, `data/`, `utils/`, and `README.txt`.

Do not commit generated results, checkpoints, local environments, duplicate drafts or private communications.

## Data source
[FDIC BankFind Suite](https://banks.data.fdic.gov/bankfind-suite/bulkdata). The data are reported institutional financial records, not simulated data.
