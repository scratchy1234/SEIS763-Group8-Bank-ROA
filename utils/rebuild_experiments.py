"""Rebuild the standard and full-kernel experiments from raw FDIC data.

FULL rebuild creates a *separate raw-data-only workspace*, so no saved
predictions, tuned hyperparameters, or previous Kernel PCA scores enter model fitting.
No change to the underlying models, CV years, 22 variables, or full kernel.
Review the course requirements, including AI-use rules, before submission.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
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
    pre_path = SOURCE / 'utils' / 'data_manifest.json'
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


def workspace_signature() -> dict:
    """Bind resumable output to the exact source files and numerical environment."""
    return {
        'source_files': {p.name: sha256(p) for p in sorted((SOURCE / 'utils').iterdir())
                         if p.is_file() and p.suffix in ('.py', '.json', '.txt')},
        'python': sys.version.split()[0],
        'packages': {name: version(name) for name in ('numpy', 'pandas', 'scipy', 'scikit-learn')},
    }


def prepare_isolated_workdir(workdir: Path) -> Path:
    check_source()
    workdir = workdir.resolve()
    if workdir == SOURCE or SOURCE in workdir.parents or workdir in SOURCE.parents:
        raise ValueError('Choose a separate workspace outside the source tree')
    workdir.mkdir(parents=True, exist_ok=True)
    marker = workdir / 'workspace_signature.json'
    signature = workspace_signature()
    if marker.exists():
        if json.loads(marker.read_text()) != signature:
            raise ValueError('Workspace uses different code or package versions. Choose a new --work-dir.')
    elif any(workdir.iterdir()):
        raise ValueError('Existing workspace has no signature. Choose a new empty --work-dir.')
    else:
        marker.write_text(json.dumps(signature, indent=2) + '\n', encoding='utf-8')
    (workdir / 'utils').mkdir(exist_ok=True)
    for name, expected_hash in signature['source_files'].items():
        target = workdir / 'utils' / name
        if not target.exists():
            shutil.copy2(SOURCE / 'utils' / name, target)
        if sha256(target) != expected_hash:
            raise ValueError(f'Workspace source file differs: {name}. Choose a new --work-dir.')
    (workdir / 'data').mkdir(exist_ok=True)
    for year in EXPECTED:
        file = f'fdic_{year}_q4.csv'
        source = SOURCE / 'data' / file
        target = workdir / 'data' / file
        if not target.exists():
            shutil.copy2(source, target)
        if sha256(target) != sha256(source):
            raise ValueError(f'Workspace data differs: {file}. Choose a new --work-dir.')
    assert not (workdir / 'data' / 'fdic_2025_q4.csv').exists()
    return workdir


def smoke(workdir: Path | None = None) -> dict:
    check_source()
    run_command([sys.executable, '-m', 'utils.test_blockwise_rbf_kernel'], cwd=SOURCE)
    run_command([sys.executable, '-m', 'utils.test_full_kernel_pca'], cwd=SOURCE)
    from utils.run_standard_experiments import load_development, validate_folds
    dev = load_development()
    # validate_folds records trace in data_checks. Read-only with respect to data/model results.
    x = validate_folds(dev)
    assert len(x) == 25 and set(x.outer_year) == set(range(2019, 2024))
    # A fresh submission deliberately excludes trained-result artifacts. Audit
    # those files only if a full rebuild has already produced them.
    summary_path = SOURCE / 'verified_standard_results' / 'strict_fivefold_10model_fold_metrics.csv'
    full_audit_available = summary_path.exists() and (SOURCE / 'kernel_pca_results').exists()
    if full_audit_available:
        from utils.verify_results import verify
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
    run_command([sys.executable, '-m', 'utils.run_standard_experiments'], cwd=workdir)
    first = workdir / 'standard_results'
    dest = workdir / 'verified_standard_results'
    dest.mkdir(exist_ok=True)
    for year in range(2019, 2024):
        filename = f'fold_{year}_nonkernel_predictions.csv'
        assert (first / filename).exists(), filename
        shutil.copy2(first / filename, dest / filename)
    for filename in ('strict_fivefold_10model_fold_metrics.csv', 'strict_fivefold_10model_summary.csv'):
        assert (first / filename).exists()
        shutil.copy2(first / filename, dest / filename)
    print('NONKERNEL: all 5 outer years genuinely retrained', flush=True)

    # Only present code/data/precheck exist in this workspace at first run.
    # Kernel eigenvectors/checkpoints are computed from scratch here, then saved
    # so an interrupted multi-hour job can resume.
    inner_done = False
    for _ in range(max_steps):
        run_command([sys.executable, '-m', 'utils.run_kernel_pca_experiments',
                     '--phase', 'inner', '--steps', '5', '--parts', '9', '--row-block', '256'], cwd=workdir)
        csvs = list((workdir / 'kernel_pca_results').glob('inner_*_gamma_*.csv')) if (workdir / 'kernel_pca_results').exists() else []
        if len(csvs) == 18:
            inner_done = True
            break
    if not inner_done:
        raise RuntimeError('Kernel inner search not finished. Rerun to resume saved checkpoints; no success claim made.')
    print('KERNEL INNER: all 18 year/gamma groups present', flush=True)

    outer_done = False
    for _ in range(max_steps):
        run_command([sys.executable, '-m', 'utils.run_kernel_pca_experiments',
                     '--phase', 'outer', '--steps', '5', '--parts', '9', '--row-block', '256'], cwd=workdir)
        complete = all((workdir / 'kernel_pca_results' / f'fold_{year}_full_kernel_predictions.csv').exists()
                       for year in range(2019, 2024))
        if complete:
            outer_done = True
            break
    if not outer_done:
        raise RuntimeError('Kernel outer predictions not finished. Rerun to resume; no success claim made.')
    print('KERNEL OUTER: 5 years completed', flush=True)
    run_command([sys.executable, '-m', 'utils.verify_results'], cwd=workdir)
    finished = json.loads((workdir / 'verification' / 'final_model_verification.json').read_text())
    assert finished['completed'] and finished['inner_grid_entries'] == 162
    assert finished['validated_model_year_scores'] == 55
    print('FULL ISOLATED REBUILD FINISHED:', workdir, flush=True)


def cli():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('smoke', 'full'), default='smoke')
    ap.add_argument('--work-dir', type=Path,
                    default=SOURCE.parent / 'Group8_Reproduction_Workspace')
    ap.add_argument('--max-steps', type=int, default=2500)
    a = ap.parse_args()
    if a.mode == 'smoke':
        smoke()
    else:
        full_rebuild(a.work_dir, a.max_steps)

if __name__ == '__main__':
    cli()
