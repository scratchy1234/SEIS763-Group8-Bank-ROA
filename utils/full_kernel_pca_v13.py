"""SEIS 763 full-training RBF Kernel PCA + Ridge, nested chronological 5-fold CV.

This is a FULL kernel method: all training-bank observations contribute to every
kernel matrix-vector product. NO NystrÃ¶m landmarks, subsampling, or random kernel
feature approximation. To fit in RAM, the n-by-n kernel is *computed blockwise*,
not stored. The leading kernel eigenvectors are solved using ARPACK eigsh with
explicit residual checks. No 2025 labels or future validation labels enter tuning.

WARNING: O(n_train ** 2) work PER eigenvector iteration. Run on a capable machine,
and allow long execution time. Checkpoint results are validated and preserved.
Never claim a completed result until all 5 outer held-out years finish.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import LinearOperator, eigsh, ArpackNoConvergence
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from utils import clean_methods as cm
from utils.strict5_non_kernel_v10 import load_development, five_inner

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results_v13'
AUDIT = ROOT / 'audit_v13'
YEARS = (2019, 2020, 2021, 2022, 2023)
GAMMAS = (1. / (2 * len(cm.FEATURES)), 1. / len(cm.FEATURES))
COMPONENTS = (6, 12, 18)
ALPHAS = (1., 10., 100.)
LABEL = 'FullKernelPCA+Ridge'
SEED = cm.SEED

def source_hashes():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted((ROOT/'data').glob('fdic_*.csv'))}

def hash_rows(frame):
    # Protect the fold against stale checkpoint outputs from a different panel.
    vals = frame[['CERT','YEAR','TARGET_ROA']].to_csv(index=False, lineterminator='\n').encode()
    return hashlib.sha256(vals).hexdigest()

class FullRBF:
    """Matrix-free full, centered RBF Gram operator H K H.

    Memory: O(block * n_train), not O(n_train ** 2).
    Time: O(n_train ** 2 * features) per kernel matvec; never uses landmarks.
    """
    def __init__(self, xtrain, gamma, block=128):
        self.x=np.ascontiguousarray(xtrain, dtype=np.float64)
        self.n,self.d=self.x.shape
        self.gamma=float(gamma)
        self.block=int(block)
        assert self.n>30 and self.d>0 and self.block>0
        assert np.isfinite(self.x).all() and np.isfinite(self.gamma) and self.gamma>0
        self.kernel_pairs_per_call=0

    def raw(self, vectors):
        v=np.asarray(vectors,dtype=np.float64)
        one=v.ndim==1
        if one: v=v[:,None]
        assert v.shape[0]==self.n
        o=np.empty((self.n,v.shape[1]),dtype=np.float64)
        for left in range(0,self.n,self.block):
            right=min(left+self.block,self.n)
            sq=cdist(self.x[left:right],self.x,metric='sqeuclidean')
            np.exp(-self.gamma*sq,out=sq)
            o[left:right]=sq@v
        self.kernel_pairs_per_call+=self.n*self.n
        return o[:,0] if one else o

    def centered(self,vectors):
        v=np.asarray(vectors,dtype=np.float64)
        v=v-v.mean(axis=0)
        out=self.raw(v)
        return out-out.mean(axis=0)

    def eigenspace(self,k=18,tol=1e-6,maxiter=1500):
        n=self.n
        assert 0<k<n-1
        op=LinearOperator((n,n),matvec=self.centered,matmat=self.centered,dtype=np.float64)
        rng=np.random.default_rng(SEED)
        v0=rng.standard_normal(n)
        v0-=v0.mean()
        try:
            vals,vec=eigsh(op,k=int(k),which='LA',tol=float(tol),maxiter=int(maxiter),v0=v0,ncv=max(2*k+5,40))
        except ArpackNoConvergence as e:
            raise RuntimeError(f'Full-kernel ARPACK did not converge: {len(e.eigenvalues)} of {k} eigenpairs. Not a passing run.') from e
        idx=np.argsort(vals)[::-1]
        vals=np.asarray(vals[idx],dtype=np.float64)
        vec=np.asarray(vec[:,idx],dtype=np.float64)
        assert (vals>0).all(), 'Nonpositive kernel eigenvalue, cannot project'
        vec-=vec.mean(axis=0)
        vec/=np.linalg.norm(vec,axis=0)[None,:]
        resid=np.linalg.norm(self.centered(vec)-vec*vals[None,:],axis=0)/vals
        # Do not silently accept an inaccurate eigenspace.
        if not np.isfinite(resid).all() or float(resid.max())>max(10*tol,1e-4):
            raise RuntimeError(f'Kernel PCA eigen residual too high: {resid.max():.4g}')
        correction=self.raw(vec).mean(axis=0)
        return vals,vec,correction,resid

    def transform(self,xvalid,vals,vec,correction):
        va=np.ascontiguousarray(xvalid,dtype=np.float64)
        out=np.empty((len(va),len(vals)),dtype=np.float64)
        for i in range(0,len(va),self.block):
            j=min(i+self.block,len(va))
            sq=cdist(va[i:j],self.x,metric='sqeuclidean')
            np.exp(-self.gamma*sq,out=sq)
            out[i:j]=(sq@vec-correction[None,:])/np.sqrt(vals)[None,:]
        return out

def kpca_scores(train,valid,gamma,max_components=18,block=128,tol=1e-6):
    xtr,xva=cm.scale_data(train,valid)
    ker=FullRBF(xtr,gamma,block)
    vals,vec,correction,resid=ker.eigenspace(max_components,tol=tol)
    ztr=vec*np.sqrt(vals)[None,:]
    zva=ker.transform(xva,vals,vec,correction)
    assert np.isfinite(ztr).all() and np.isfinite(zva).all()
    return ztr,zva,{'max_residual':float(resid.max()),'min_positive_eigenvalue':float(vals[-1]),
                    'train_n':len(train),'valid_n':len(valid),'kernel_pair_evaluations':ker.kernel_pairs_per_call}

def ridge_prediction(train,ztr,zva,k,alpha):
    # Retain V10's train-only component scaling for comparable Ridge penalties.
    sc=StandardScaler()
    xtr=sc.fit_transform(ztr[:,:int(k)])
    xva=sc.transform(zva[:,:int(k)])
    return Ridge(alpha=float(alpha)).fit(xtr,train.TARGET_ROA.to_numpy()).predict(xva)

def atomic_csv(df, path):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+'.writing')
    df.to_csv(temp,index=False,float_format='%.17g')
    os.replace(temp,path)

def json_atomic(data,path):
    path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+'.writing')
    temp.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')
    os.replace(temp,path)

def run(block=128,tol=1e-6):
    OUT.mkdir(exist_ok=True)
    AUDIT.mkdir(exist_ok=True)
    assert not (ROOT/'data'/'fdic_2025_q4.csv').exists(), '2025 labels not allowed'
    precheck=json.loads((ROOT / 'audit_v10' / 'PRECHECK_V10.json' if (ROOT / 'audit_v10' / 'PRECHECK_V10.json').exists() else ROOT / 'utils' / 'PRECHECK_V10.json').read_text())
    assert precheck['status']=='compatible'
    actual=source_hashes()
    assert len(actual)==14
    for row in precheck['rows_by_year']:
        assert actual[f'fdic_{row["year"]}_q4.csv']==row['sha256'],f'Raw-data drift: {row["year"]}'
    dev=load_development()
    assert len(dev)==73212
    # Independent inner folds are not specific to outer year. Cache by validation
    # year and gamma, but never share an inner result with earlier outer years.
    inner_rows=[]
    for iy in range(2013,2022):
        tr=dev[dev.YEAR<=iy-2].copy()
        va=dev[dev.YEAR==iy].copy()
        assert tr.YEAR.max()<=iy-2
        for gamma in GAMMAS:
            stem=f'inner_{iy}_gamma_{"low" if gamma==GAMMAS[0] else "high"}'
            table=OUT/f'{stem}.csv'; meta=OUT/f'{stem}.json'
            if table.exists() and meta.exists():
                prev=json.loads(meta.read_text())
                assert prev['train_hash']==hash_rows(tr) and prev['valid_hash']==hash_rows(va)
                assert prev['solver']=='full_RBF_centered_eigsh_ARPACK_no_landmarks'
                assert abs(prev['gamma']-gamma)<1e-15
                assert prev['file_sha256']==hashlib.sha256(table.read_bytes()).hexdigest(), 'Saved inner grid was altered'
                z=pd.read_csv(table)
                assert len(z)==len(COMPONENTS)*len(ALPHAS)
                print('Verified cached inner',iy,gamma,flush=True)
                inner_rows.append(z)
                continue
            now=time.time()
            ztr,zva,diag=kpca_scores(tr,va,gamma,max(COMPONENTS),block,tol)
            rows=[]
            for k in COMPONENTS:
                for alpha in ALPHAS:
                    pred=ridge_prediction(tr,ztr,zva,k,alpha)
                    rows.append({'inner_year':iy,'gamma':gamma,'components':k,'alpha':alpha,
                                 'train_n':len(tr),'valid_n':len(va),
                                 'MAE':float(mean_absolute_error(va.TARGET_ROA,pred))})
            z=pd.DataFrame(rows)
            atomic_csv(z,table)
            json_atomic({'solver':'full_RBF_centered_eigsh_ARPACK_no_landmarks',
                         'file_sha256':hashlib.sha256(table.read_bytes()).hexdigest(),
                         'inner_year':iy,'gamma':gamma,'train_hash':hash_rows(tr),
                         'valid_hash':hash_rows(va),'runtime_seconds':time.time()-now,
                         'diagnostics':diag,'tolerance':tol},meta)
            inner_rows.append(z)
            print(f'Completed inner {iy} gamma={gamma:.6g} n={len(tr)} time={time.time()-now:.1f}s',flush=True)
    grid=pd.concat(inner_rows,ignore_index=True)
    assert len(grid)==9*len(GAMMAS)*len(COMPONENTS)*len(ALPHAS)
    atomic_csv(grid,OUT/'full_kernel_inner_grid.csv')
    choices=[];metrics=[]
    for outer in YEARS:
        inner_years=list(range(outer-6,outer-1))
        five=grid[grid.inner_year.isin(inner_years)]
        assert sorted(five.inner_year.unique().tolist())==inner_years
        ranks=(five.groupby(['gamma','components','alpha'],as_index=False)
               .agg(inner_mae=('MAE','mean'),folds=('inner_year','nunique'))
               .sort_values(['inner_mae','gamma','components','alpha']))
        best=ranks.iloc[0]
        assert int(best.folds)==5
        gamma,k,alpha=float(best.gamma),int(best.components),float(best.alpha)
        tr=dev[dev.YEAR<=outer-2].copy()
        va=dev[dev.YEAR==outer].copy()
        out=OUT/f'fold_{outer}_full_kernel_predictions.csv'; meta=OUT/f'fold_{outer}_full_kernel_meta.json'
        choice={'outer_year':outer,'gamma':gamma,'components':k,'alpha':alpha,'inner_folds':5,
                'inner_years':inner_years,'inner_mae':float(best.inner_mae),
                'train_hash':hash_rows(tr),'valid_hash':hash_rows(va)}
        if out.exists() and meta.exists():
            old=json.loads(meta.read_text())
            assert old['choice']==choice
            assert old['file_sha256']==hashlib.sha256(out.read_bytes()).hexdigest(), 'Saved outer predictions were altered'
            df=pd.read_csv(out)
            assert len(df)==len(va)
            assert np.array_equal(df.CERT,va.CERT) and np.array_equal(df.YEAR,va.YEAR)
            print('Verified cached outer',outer,flush=True)
        else:
            now=time.time()
            ztr,zva,diag=kpca_scores(tr,va,gamma,k,block,tol)
            pred=ridge_prediction(tr,ztr,zva,k,alpha)
            df=pd.DataFrame({'CERT':va.CERT.to_numpy(),'YEAR':va.YEAR.to_numpy(),
                             'TARGET_ROA':va.TARGET_ROA.to_numpy(),LABEL:pred})
            atomic_csv(df,out)
            json_atomic({'solver':'full_RBF_centered_eigsh_ARPACK_no_landmarks',
                         'file_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
                         'choice':choice,'diagnostics':diag,'runtime_seconds':time.time()-now},meta)
            print('Completed outer',outer,'MAE',mean_absolute_error(df.TARGET_ROA,pred),flush=True)
        assert np.allclose(df.TARGET_ROA,va.TARGET_ROA,atol=1e-11,rtol=0)
        metrics.append({'year':outer,'model':LABEL,'n':len(df),**cm.model_metrics(df.TARGET_ROA,df[LABEL])})
        choices.append(choice)
    dfmetrics=pd.DataFrame(metrics)
    atomic_csv(dfmetrics,OUT/'full_kernel_outer_metrics.csv')
    atomic_csv(pd.DataFrame(choices),OUT/'full_kernel_choices.csv')
    summary={'passed':True,'model':LABEL,'outer_years':list(YEARS),
             'outer_rows':int(dfmetrics.n.sum()),'inner_configs':len(grid),
             'five_inner_folds_every_outer':True,'2025_labels_used':False,
             'historical_equal_year_mean_MAE':float(dfmetrics.MAE.mean()),
             'solver':'full_RBF_centered_eigsh_ARPACK_no_landmarks',
             'source_sha256':actual}
    json_atomic(summary,AUDIT/'FULL_KERNEL_FINAL_QA.json')
    print(json.dumps(summary,indent=2),flush=True)
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block',type=int,default=128)
    parser.add_argument('--tol',type=float,default=1e-6)
    args=parser.parse_args()
    run(args.block,args.tol)
