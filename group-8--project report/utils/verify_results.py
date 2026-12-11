"""Fail-closed complete 11-model full-sample Kernel PCA audit.

Never substitutes Nyström predictions. Recomputes metrics from CERT-aligned
individual bank predictions; insists every outer year and all 162 inner
configuration scores are present with hashed, audited checkpoint metadata.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from utils.full_kernel_pca import ROOT, OUT, YEARS, LABEL, GAMMAS, COMPONENTS, ALPHAS, hash_rows, source_hashes
from utils.run_standard_experiments import load_development,MODELS
from utils import regression_methods as cm
from utils.run_kernel_pca_experiments import SOLVER,PREV_SOLVER,verify_sources

OTHER=ROOT/'verified_standard_results'
AUDIT=ROOT/'verification'

def check_full_kernel_diagnostics(metadata,ntrain,nvalid):
    diag=metadata['diagnostics']
    if metadata['solver']==SOLVER:
        assert diag.get('numerical_converged') is True
        assert 0<=float(diag['independent_original_kernel_max_residual'])<=1e-4
        assert 0<=float(diag['max_relative_residual'])<=1e-4
        assert diag['segments'] in (8,9)
        assert int(diag['n'])==int(ntrain)
        assert int(diag['effective_max_block_bytes'])<=int(256*ntrain*8)
    else:
        assert 0<=float(diag['max_residual'])<=1e-4
        assert int(diag['train_n'])==int(ntrain)
        assert int(diag['valid_n'])==int(nvalid)


def verify():
    AUDIT.mkdir(exist_ok=True)
    if (ROOT/'data'/'fdic_2025_q4.csv').exists():
        raise ValueError('2025 outcomes are forbidden in historical model development')
    verify_sources()
    dev=load_development()
    baseline=pd.read_csv(OTHER/'strict_fivefold_10model_fold_metrics.csv')
    assert len(baseline)==50 and set(baseline.model)==set(MODELS)
    records=[]
    for yr in YEARS:
        base=pd.read_csv(OTHER/f'fold_{yr}_nonkernel_predictions.csv')
        valid=dev.loc[dev.YEAR==yr,['CERT','YEAR','TARGET_ROA']]
        assert len(base)==len(valid) and base.CERT.is_unique
        assert base.CERT.tolist()==valid.CERT.tolist()
        np.testing.assert_allclose(base.TARGET_ROA,valid.TARGET_ROA,atol=1e-10,rtol=0)
        for model in MODELS:
            stats=cm.model_metrics(base.TARGET_ROA,base[model])
            saved=baseline[(baseline.year==yr)&(baseline.model==model)]
            assert len(saved)==1
            for key in ('MAE','RMSE','R2'):
                np.testing.assert_allclose(stats[key],saved.iloc[0][key],atol=1e-10,rtol=0)
            records.append({'year':yr,'model':model,'n':len(base),**stats})
    # Fail closed: never describe 11 models as complete without full real kernel checkpoints.
    expected_pairs={(y,g) for y in range(2013,2022) for g in GAMMAS}
    loaded=[]
    for yr,gamma in sorted(expected_pairs):
        suffix='low' if gamma==GAMMAS[0] else 'high'
        stem=f'inner_{yr}_gamma_{suffix}'
        f=OUT/f'{stem}.csv';m=OUT/f'{stem}.json'
        if not(f.exists() and m.exists()):
            raise FileNotFoundError(f'INCOMPLETE: full-kernel inner grid not run: {stem}')
        metadata=json.loads(m.read_text())
        assert metadata['solver'] in (SOLVER,PREV_SOLVER)
        tr=dev.loc[dev.YEAR<=yr-2];va=dev.loc[dev.YEAR==yr]
        assert metadata['train_hash']==hash_rows(tr)
        assert metadata['valid_hash']==hash_rows(va)
        check_full_kernel_diagnostics(metadata,len(tr),len(va))
        assert abs(metadata['gamma']-gamma)<1e-15
        assert hashlib.sha256(f.read_bytes()).hexdigest()==metadata['file_sha256']
        frame=pd.read_csv(f)
        assert len(frame)==len(COMPONENTS)*len(ALPHAS)
        assert frame[['components','alpha']].drop_duplicates().shape[0]==len(COMPONENTS)*len(ALPHAS)
        loaded.append(frame)
    grid=pd.concat(loaded,ignore_index=True)
    assert len(grid)==162
    for yr in YEARS:
        f=OUT/f'fold_{yr}_full_kernel_predictions.csv'
        m=OUT/f'fold_{yr}_full_kernel_meta.json'
        if not (f.exists() and m.exists()):
            raise FileNotFoundError(f'INCOMPLETE: full-kernel outer predictions absent: {yr}')
        meta=json.loads(m.read_text());data=pd.read_csv(f)
        assert meta['solver'] in (SOLVER,PREV_SOLVER)
        tr=dev.loc[dev.YEAR<=yr-2]
        va=dev.loc[dev.YEAR==yr]
        assert meta['choice']['train_hash']==hash_rows(tr)
        assert meta['choice']['valid_hash']==hash_rows(va)
        check_full_kernel_diagnostics(meta,len(tr),len(va))
        assert hashlib.sha256(f.read_bytes()).hexdigest()==meta['file_sha256']
        valid=dev.loc[dev.YEAR==yr,['CERT','YEAR','TARGET_ROA']]
        assert data.CERT.tolist()==valid.CERT.tolist()
        assert data.CERT.is_unique and np.isfinite(data[LABEL]).all()
        np.testing.assert_allclose(data.TARGET_ROA,valid.TARGET_ROA,atol=1e-10,rtol=0)
        inner=grid[grid.inner_year.isin(range(yr-6,yr-1))]
        agg=(inner.groupby(['gamma','components','alpha'],as_index=False)
             .agg(inner_mae=('MAE','mean'),folds=('inner_year','nunique'))
             .sort_values(['inner_mae','gamma','components','alpha']))
        best=agg.iloc[0]
        choice=meta['choice']
        assert int(best.folds)==5
        assert abs(best.gamma-choice['gamma'])<1e-15
        assert int(best.components)==choice['components']
        assert abs(best.alpha-choice['alpha'])<1e-15
        assert choice['inner_years']==list(range(yr-6,yr-1)) and choice['inner_folds']==5
        stats=cm.model_metrics(data.TARGET_ROA,data[LABEL])
        records.append({'year':yr,'model':LABEL,'n':len(data),**stats})
    result=pd.DataFrame(records)
    assert len(result)==55 and result.groupby('year').model.nunique().eq(11).all()
    assert result.groupby('model').year.nunique().eq(5).all()
    result=result.sort_values(['year','model']).reset_index(drop=True)
    result.to_csv(AUDIT/'full_11_model_fold_metrics.csv',index=False)
    summary=(result.groupby('model',as_index=False).agg(MAE=('MAE','mean'),RMSE=('RMSE','mean'),R2=('R2','mean'),folds=('year','nunique')).sort_values('MAE'))
    summary.to_csv(AUDIT/'full_11_model_summary.csv',index=False)
    evidence={'completed':True,'source_data_years':'2011-2024','outer_years':list(YEARS),'validated_model_year_scores':55,
              'kernel_pca':'full RBF kernel, ARPACK or certified nine-part LOBPCG, no landmarks','inner_grid_entries':162,
              'source_sha256':source_hashes(),'2025_labels_used':False}
    (AUDIT/'final_model_verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    return evidence

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
