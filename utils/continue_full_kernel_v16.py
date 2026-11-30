"""V16 full-bank Kernel PCA: nine streamed row segments + restartable eigensolver.

NO Nyström, no landmarks, no bank sampling, no relaxation of chronological CV.
Previous hash-verified ARPACK V15 inner grids remain valid and unchanged.
Each call performs a small number of LOBPCG iterations for one incomplete fold,
then saves the n-by-k eigenspace. It may take many calls to converge; any
incomplete fold is NOT scored. Independent original full float64 cdist residual
is required before writing a finished fold and tuning score.

Use:
  python -m utils.continue_full_kernel_v16 --phase inner --steps 5
  python -m utils.continue_full_kernel_v16 --phase outer --steps 5
  python -m utils.audit_final_v16
"""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from utils import clean_methods as cm
from utils.full_kernel_pca_v13 import (ROOT,OUT,AUDIT,YEARS,GAMMAS,COMPONENTS,ALPHAS,
    LABEL,source_hashes,hash_rows,atomic_csv,json_atomic,ridge_prediction,FullRBF)
from utils.strict5_non_kernel_v10 import load_development
from utils.full_kernel_9parts_v16 import run_lobpcg_step

SOLVER='full_RBF_centered_LOBPCG_9part_no_landmarks'
PREV_SOLVER='full_RBF_centered_eigsh_ARPACK_no_landmarks'
CHECKPOINT_DIR=ROOT/'checkpoints_v16'

def verify_sources():
    assert not (ROOT/'data'/'fdic_2025_q4.csv').exists(), 'No 2025 targets in development'
    pre=json.loads((ROOT / 'audit_v10' / 'PRECHECK_V10.json' if (ROOT / 'audit_v10' / 'PRECHECK_V10.json').exists() else ROOT / 'utils' / 'PRECHECK_V10.json').read_text())
    hashes=source_hashes()
    assert pre['status']=='compatible' and len(hashes)==14
    assert all(hashes[f'fdic_{r["year"]}_q4.csv']==r['sha256'] for r in pre['rows_by_year'])
    return hashes

def verify_table(f,meta,expected_train,expected_valid,gamma):
    md=json.loads(meta.read_text())
    assert md['solver'] in (SOLVER,PREV_SOLVER)
    assert md['train_hash']==hash_rows(expected_train) and md['valid_hash']==hash_rows(expected_valid)
    assert abs(md['gamma']-gamma)<1e-15
    assert hashlib.sha256(f.read_bytes()).hexdigest()==md['file_sha256']
    scores=pd.read_csv(f)
    assert len(scores)==len(COMPONENTS)*len(ALPHAS)
    assert scores[['components','alpha']].drop_duplicates().shape[0]==len(COMPONENTS)*len(ALPHAS)
    return scores

def solve_stage(train,valid,gamma,checkpoint,steps,parts,row_block):
    """Returns (ztr,zva,diagnostics) only upon certified eigenspace convergence."""
    xtr,xva=cm.scale_data(train,valid)
    result=run_lobpcg_step(xtr,gamma,checkpoint=checkpoint,steps=steps,
        tol=1e-6,parts=parts,row_block=row_block,k=max(COMPONENTS))
    if not result['numerical_converged']:
        return None,result
    with np.load(checkpoint,allow_pickle=False) as cp:
        vals=np.asarray(cp['eigenvalues']);U=np.asarray(cp['vectors'])
    # Independent check by the original float64 full-data RBF implementation,
    # not the optimized 9-part dot product implementation.
    original=FullRBF(xtr,gamma,block=min(256,row_block))
    relative=np.linalg.norm(original.centered(U)-U*vals[None,:],axis=0)/vals
    assert np.isfinite(relative).all() and max(relative)<=1e-4, ('Exact kernel residual',max(relative))
    correction=original.raw(U).mean(axis=0)
    ztr=U*np.sqrt(vals)[None,:]
    zva=original.transform(xva,vals,U,correction)
    assert np.isfinite(ztr).all() and np.isfinite(zva).all()
    result['independent_original_kernel_max_residual']=float(max(relative))
    return (ztr,zva,result),result

def inner_one(steps,parts,row_block,requested_year=None,requested_gamma=None):
    verify_sources(); dev=load_development();assert len(dev)==73212
    OUT.mkdir(exist_ok=True,parents=True);CHECKPOINT_DIR.mkdir(exist_ok=True,parents=True)
    for iy in range(2013,2022):
        if requested_year and iy!=requested_year:continue
        tr=dev.loc[dev.YEAR<=iy-2].copy();va=dev.loc[dev.YEAR==iy].copy()
        assert tr.YEAR.max()<=iy-2
        for gamma in GAMMAS:
            id='low' if gamma==GAMMAS[0] else 'high'
            if requested_gamma and id!=requested_gamma:continue
            stem=f'inner_{iy}_gamma_{id}'
            f=OUT/f'{stem}.csv';meta=OUT/f'{stem}.json'
            if f.exists() and meta.exists():
                verify_table(f,meta,tr,va,gamma)
                print('VERIFIED',stem,flush=True);continue
            checkpoint=CHECKPOINT_DIR/f'{stem}_iterates.npz'
            print('RESUMING',stem,'train',len(tr),'valid',len(va),'parts',parts,flush=True)
            started=time.monotonic()
            solution,status=solve_stage(tr,va,gamma,checkpoint,steps,parts,row_block)
            if solution is None:
                print(json.dumps({'status':'INCOMPLETE_NOT_SCORED','stem':stem,'eigensolver':status},indent=2),flush=True)
                return status
            ztr,zva,diag=solution
            rows=[]
            for k in COMPONENTS:
                for alpha in ALPHAS:
                    pred=ridge_prediction(tr,ztr,zva,k,alpha)
                    rows.append({'inner_year':iy,'gamma':gamma,'components':k,'alpha':alpha,
                                'train_n':len(tr),'valid_n':len(va),
                                'MAE':float(mean_absolute_error(va.TARGET_ROA,pred))})
            atomic_csv(pd.DataFrame(rows),f)
            json_atomic({'solver':SOLVER,'file_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
                'inner_year':iy,'gamma':gamma,'train_hash':hash_rows(tr),
                'valid_hash':hash_rows(va),'runtime_seconds':time.monotonic()-started,
                'diagnostics':diag,'tolerance':1e-6,'all_training_banks_used':True},meta)
            print('CERTIFIED 9 SCORES FOR',stem,flush=True)
            return {'status':'CERTIFIED_9','stem':stem,'diagnostics':diag}
    return {'status':'NO_MISSING_PAIRS_IN_SELECTED_SCOPE'}

def collect_inner(dev):
    tabs=[]
    for iy in range(2013,2022):
        tr=dev.loc[dev.YEAR<=iy-2];va=dev.loc[dev.YEAR==iy]
        for gamma in GAMMAS:
            stem=f'inner_{iy}_gamma_{"low" if gamma==GAMMAS[0] else "high"}'
            f=OUT/f'{stem}.csv';m=OUT/f'{stem}.json'
            if not (f.exists() and m.exists()):raise FileNotFoundError('INNER INCOMPLETE: '+stem)
            tabs.append(verify_table(f,m,tr,va,gamma))
    grid=pd.concat(tabs,ignore_index=True)
    assert len(grid)==162
    atomic_csv(grid,OUT/'full_kernel_inner_grid.csv')
    return grid

def collect_required_inner(dev,outer_year):
    """Allow completed EARLIER outer folds to run while later inner folds are pending.

    Each outer year is strictly limited to its own five historical inner years.
    No unavailable later folds, outer test years, or 2025 outcomes are touched.
    """
    tables=[]
    for iy in range(outer_year-6,outer_year-1):
        tr=dev.loc[dev.YEAR<=iy-2];va=dev.loc[dev.YEAR==iy]
        for gamma in GAMMAS:
            stem=f'inner_{iy}_gamma_{"low" if gamma==GAMMAS[0] else "high"}'
            f=OUT/f'{stem}.csv';m=OUT/f'{stem}.json'
            if not (f.exists() and m.exists()):raise FileNotFoundError('OUTER BLOCKED BY MISSING INNER: '+stem)
            tables.append(verify_table(f,m,tr,va,gamma))
    rows=pd.concat(tables,ignore_index=True)
    assert len(rows)==5*len(GAMMAS)*len(COMPONENTS)*len(ALPHAS)==90
    return rows

def outer_one(steps,parts,row_block,requested_year=None):
    hashes=verify_sources();dev=load_development();assert len(dev)==73212
    CHECKPOINT_DIR.mkdir(exist_ok=True,parents=True)
    for yr in YEARS:
        if requested_year and yr!=requested_year:continue
        tr=dev.loc[dev.YEAR<=yr-2].copy();va=dev.loc[dev.YEAR==yr].copy()
        inner_years=list(range(yr-6,yr-1))
        g=collect_required_inner(dev,yr)
        agg=(g.groupby(['gamma','components','alpha'],as_index=False)
            .agg(inner_mae=('MAE','mean'),folds=('inner_year','nunique'))
            .sort_values(['inner_mae','gamma','components','alpha']))
        best=agg.iloc[0];assert int(best.folds)==5
        gamma,k,alpha=float(best.gamma),int(best.components),float(best.alpha)
        choice={'outer_year':yr,'gamma':gamma,'components':k,'alpha':alpha,
            'inner_folds':5,'inner_years':inner_years,'inner_mae':float(best.inner_mae),
            'train_hash':hash_rows(tr),'valid_hash':hash_rows(va)}
        f=OUT/f'fold_{yr}_full_kernel_predictions.csv';meta=OUT/f'fold_{yr}_full_kernel_meta.json'
        if f.exists() and meta.exists():
            md=json.loads(meta.read_text())
            assert md['solver'] in (SOLVER,PREV_SOLVER) and md['choice']==choice
            assert hashlib.sha256(f.read_bytes()).hexdigest()==md['file_sha256']
            print('VERIFIED outer',yr,flush=True)
            continue
        checkpoint=CHECKPOINT_DIR/f'outer_{yr}_iterates.npz'
        xtr,xva=cm.scale_data(tr,va)
        print('RESUMING outer',yr,'n_train',len(tr),'n_valid',len(va),'params',gamma,k,alpha,flush=True)
        state=run_lobpcg_step(xtr,gamma,checkpoint,steps=steps,parts=parts,row_block=row_block,k=k)
        if not state['numerical_converged']:
            print(json.dumps({'status':'INCOMPLETE_NOT_SCORED','year':yr,'eigensolver':state},indent=2))
            return state
        with np.load(checkpoint,allow_pickle=False) as cp:
            vals=np.asarray(cp['eigenvalues']); U=np.asarray(cp['vectors'])
        exact=FullRBF(xtr,gamma,block=min(row_block,256))
        resid=np.linalg.norm(exact.centered(U)-U*vals[None,:],axis=0)/vals
        assert np.isfinite(resid).all() and max(resid)<=1e-4
        corr=exact.raw(U).mean(axis=0)
        ztr=U*np.sqrt(vals)[None,:]
        zva=exact.transform(xva,vals,U,corr)
        pred=ridge_prediction(tr,ztr,zva,k,alpha)
        record=pd.DataFrame({'CERT':va.CERT.to_numpy(),'YEAR':va.YEAR.to_numpy(),
            'TARGET_ROA':va.TARGET_ROA.to_numpy(),LABEL:pred})
        atomic_csv(record,f)
        state['independent_original_kernel_max_residual']=float(max(resid))
        json_atomic({'solver':SOLVER,'file_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
                     'choice':choice,'diagnostics':state},meta)
        print('CERTIFIED outer',yr,flush=True)
        return {'status':'CERTIFIED_OUTER','year':yr,'max_relative_residual':float(max(resid))}
    return {'status':'NO_MISSING_OUTER_FOR_SELECTED_SCOPE' if requested_year else 'ALL_FIVE_OUTER_FINISHED'}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=('inner','outer'),default='inner')
    p.add_argument('--steps',type=int,default=5)
    p.add_argument('--parts',type=int,default=9)
    p.add_argument('--row-block',type=int,default=256)
    p.add_argument('--year',type=int)
    p.add_argument('--gamma',choices=('low','high'))
    a=p.parse_args()
    assert a.steps>=1 and a.parts>=1 and a.row_block>=1
    if a.phase=='inner':status=inner_one(a.steps,a.parts,a.row_block,a.year,a.gamma)
    else:status=outer_one(a.steps,a.parts,a.row_block,a.year)
    print(json.dumps(status,indent=2),flush=True)
