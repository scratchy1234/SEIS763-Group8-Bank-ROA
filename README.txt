Predicting Bank Return on Assets One Year Ahead
SEIS 763 Machine Learning - Group 8
Denny Hoang, Linkai Li, and Uchenna Obidiegwu

1. Requirements

Python 3.13.5 was used for verification. From the extracted project
folder (containing the notebook, data/, and utils/), install dependencies:

    python -m pip install -r utils/requirements.txt

2. Run the notebook

From the same folder, launch Jupyter:

    python -m jupyter notebook "main notebook.ipynb"

Open the notebook, restart the kernel, and run all cells in order.

The notebook rebuilds the experiments from the included FDIC Q4 data
(2011-2024) and verifies the results. Full RBF Kernel PCA is
computationally intensive and may take several hours or longer.

Results and checkpoints are saved in Group8_Reproduction_Workspace,
a sibling directory outside the project folder. If execution is
interrupted, rerun the notebook using the same workspace, source files,
and package versions. For a fresh run, use a new empty workspace
by changing WORKSPACE in notebook Section 3.

3. Optional terminal commands

Quick check (data integrity, chronological folds, and numerical tests):

    python -m utils.rebuild_experiments --mode smoke

Full experiment reproduction and result verification:

    python -m utils.rebuild_experiments --mode full --work-dir ../Group8_Reproduction_Workspace

4. Review the results

Open main notebook.html in a browser to view saved tables and figures
without retraining. The verified experiment results are saved in the
workspace's verification/ directory, including:

    full_11_model_summary.csv
    full_11_model_fold_metrics.csv
    final_model_verification.json

The project report.pdf describes the methods, results, and limitations.
