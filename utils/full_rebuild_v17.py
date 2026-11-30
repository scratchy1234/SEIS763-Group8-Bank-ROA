"""V17 reproducibility wrapper over existing V10 and V16 course research code.

FULL rebuild creates a *separate raw-data-only workspace*, so no saved
predictions, tuned hyperparameters, or V16 Kernel PCA scores enter model fitting.
No change to the underlying models, CV years, 22 variables, or full kernel.
This wrapper is review-only and must be checked against course AI-use rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
EXPECTED = tuple(range(2011, 2025))
NONKERNEL = ("Mean", "Persistence", "Linear", "Ridge", "DecisionTree",
             "RandomForest", "GradientBoosting", "Forward6+Ridge",
             "Backward12+Ridge", "PCA+Ridge")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as inp:
        for chunk in iter(lambda: inp.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_source() -> None:
    pre_path = SOURCE / 'utils' / 'PRECHECK_V10.json' if (SOURCE / 'utils' / 'PRECHECK_V10.json').exists() else SOURCE / 'audit_v10' / 'PRECHECK_V10.json'
    before = json.loads(pre_path.read_text())
    assert before['status'] == 'compatible'
    assert before['2025_labels_used'] is False
    assert not (SOURCE / 'data' / 'fdic_2025_q4.csv').exists()
    assert len(before['rows_by_year']) == 14
    for r in before['rows_by_year']:
        file = SOURCE / 'data' / f'fdic_{r["year"]}_q4.csv'
        assert file.exists() and sha256(file) == r['sha256'], file
    print('RAW DATA: 14 year files, SHA-256 matches', flush=True)


def run_command(args: list[str], cwd: Path) -> None:
    env = dict(os.environ)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        env[key] = '1'
    print('COMMAND:', ' '.join(args), 'in', cwd, flush=True)
    subprocess.run(args, cwd=cwd, env=env, check=True)


def prepare_isolated_workdir(workdir: Path) -> Path:
    check_source()
    if workdir.resolve() == SOURCE.resolve() or SOURCE.resolve() in workdir.resolve().parents:
        raise ValueError('Full rebuild workspace cannot be inside the original source directory')
    workdir.mkdir(parents=True, exist_ok=True)
    if not (workdir / 'utils' / '__init__.py').exists():
        shutil.copytree(SOURCE / 'utils', workdir / 'utils', ignore=shutil.ignore_patterns('__pycache__'))
    (workdir / 'data').mkdir(exist_ok=True)
    for year in EXPECTED:
        file = f'fdic_{year}_q4.csv'
        source = SOURCE / 'data' / file
        target = workdir / 'data' / file
        if not target.exists():
            shutil.copy2(source, target)
        assert sha256(target) == sha256(source), file
    (workdir / 'audit_v10').mkdir(exist_ok=True)
    audit = workdir / 'audit_v10' / 'PRECHECK_V10.json'
    if not audit.exists():
        src_pre = SOURCE / 'utils' / 'PRECHECK_V10.json' if (SOURCE / 'utils' / 'PRECHECK_V10.json').exists() else SOURCE / 'audit_v10' / 'PRECHECK_V10.json'
        shutil.copy2(src_pre, audit)
    assert not (workdir / 'data' / 'fdic_2025_q4.csv').exists()
    # Never transfer source's old result files or checkpoints into this workspace.
    return workdir


def smoke(workdir: Path | None = None) -> dict:
    check_source()
    run_command([sys.executable, '-m', 'utils.test_9parts_v16'], cwd=SOURCE)
    run_command([sys.executable, '-m', 'utils.test_full_kernel_pca_v13'], cwd=SOURCE)
    from utils.strict5_non_kernel_v10 import load_development, validate_folds
    dev = load_development()
    # validate_folds records trace in audit_v10. Read-only with respect to data/model results.
    x = validate_folds(dev)
    assert len(x) == 25 and set(x.outer_year) == set(range(2019, 2024))
    # A fresh submission deliberately excludes trained-result artifacts. Audit
    # those files only if a full rebuild has already produced them.
    summary_path = SOURCE / 'results_non_kernel_verified' / 'strict_fivefold_10model_fold_metrics.csv'
    full_audit_available = summary_path.exists() and (SOURCE / 'results_v13').exists()
    if full_audit_available:
        from utils.audit_final_v16 import verify
        report = verify()
        assert report['completed'] is True and report['validated_model_year_scores'] == 55
    else:
        print('SMOKE: saved model results absent; full model-score audit not run.', flush=True)
    result = {'smoke_passed': True, 'validated_years': 5, 'fold_traces': 25,
              'full_model_score_audit_performed': bool(full_audit_available),
              'full_rebuild_in_fresh_workspace_performed': False}
    print(json.dumps(result, indent=2))
    return result


def full_rebuild(workdir: Path, max_steps: int = 2500) -> None:
    workdir = prepare_isolated_workdir(workdir)
    # Nonkernel models: independently retrained from the 14 raw Q4 files.
    run_command([sys.executable, '-m', 'utils.strict5_non_kernel_v10'], cwd=workdir)
    first = workdir / 'results_v10'
    dest = workdir / 'results_non_kernel_verified'
    dest.mkdir(exist_ok=True)
    for year in range(2019, 2024):
        filename = f'fold_{year}_nonkernel_predictions.csv'
        assert (first / filename).exists(), filename
        shutil.copy2(first / filename, dest / filename)
    for filename in ('strict_fivefold_10model_fold_metrics.csv', 'strict_fivefold_10model_summary.csv'):
        assert (first / filename).exists()
        shutil.copy2(first / filename, dest / filename)
    print('NONKERNEL: all 5 outer years genuinely retrained', flush=True)

    from_path = workdir / 'utils' / 'status_v16.py'
    assert from_path.is_file()
    # Only present code/data/precheck exist in this workspace at first run.
    # Kernel eigenvectors/checkpoints are computed from scratch here, then saved
    # so an interrupted multi-hour job can resume.
    inner_done = False
    for _ in range(max_steps):
        run_command([sys.executable, '-m', 'utils.continue_full_kernel_v16',
                     '--phase', 'inner', '--steps', '5', '--parts', '9', '--row-block', '256'], cwd=workdir)
        csvs = list((workdir / 'results_v13').glob('inner_*_gamma_*.csv')) if (workdir / 'results_v13').exists() else []
        if len(csvs) == 18:
            inner_done = True
            break
    if not inner_done:
        raise RuntimeError('Kernel inner search not finished. Rerun to resume saved checkpoints; no success claim made.')
    print('KERNEL INNER: all 18 year/gamma groups present', flush=True)

    outer_done = False
    for _ in range(max_steps):
        run_command([sys.executable, '-m', 'utils.continue_full_kernel_v16',
                     '--phase', 'outer', '--steps', '5', '--parts', '9', '--row-block', '256'], cwd=workdir)
        complete = all((workdir / 'results_v13' / f'fold_{year}_full_kernel_predictions.csv').exists()
                       for year in range(2019, 2024))
        if complete:
            outer_done = True
            break
    if not outer_done:
        raise RuntimeError('Kernel outer predictions not finished. Rerun to resume; no success claim made.')
    print('KERNEL OUTER: 5 years completed', flush=True)
    run_command([sys.executable, '-m', 'utils.audit_final_v16'], cwd=workdir)
    finished = json.loads((workdir / 'audit_v16' / 'FINAL_11_MODEL_VERIFICATION.json').read_text())
    assert finished['completed'] and finished['inner_grid_entries'] == 162
    assert finished['validated_model_year_scores'] == 55
    print('FULL ISOLATED REBUILD FINISHED:', workdir, flush=True)


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('smoke', 'full'), default='smoke')
    ap.add_argument('--work-dir', type=Path,
                    default=SOURCE.parent / 'Group8_Independent_Full_Retrain')
    ap.add_argument('--max-steps', type=int, default=2500)
    a = ap.parse_args()
    if a.mode == 'smoke':
        smoke()
    else:
        full_rebuild(a.work_dir, a.max_steps)

if __name__ == '__main__':
    cli()
