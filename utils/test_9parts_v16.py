"""Numerical unit checks for 9-part full RBF operator, no bank subsampling."""
import tempfile
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from utils.full_kernel_9parts_v16 import NinePartExactRBF,run_lobpcg_step

def run():
    rng=np.random.default_rng(763)
    X=rng.normal(size=(240,22));V=rng.normal(size=(240,4));g=1/22
    K=np.exp(-g*cdist(X,X,metric='sqeuclidean'))
    target=K@V
    H=np.eye(len(X))-np.ones((len(X),len(X)))/len(X)
    errs=[]
    for parts in (8,9):
        chunked=NinePartExactRBF(X,g,parts=parts,row_block=17)
        e1=float(np.max(np.abs(chunked.raw(V)-target)))
        e2=float(np.max(np.abs(chunked.centered(V)-(H@K@H@V))))
        assert e1<1e-10 and e2<1e-10
        errs.append((e1,e2))
    err1=max(x[0] for x in errs)
    err2=max(x[1] for x in errs)
    vals,_=eigh(H@K@H,subset_by_index=[len(X)-18,len(X)-1]); expected=vals[::-1]
    with tempfile.TemporaryDirectory() as d:
        cp=Path(d)/'checkpoint.npz'
        for _ in range(15):
            result=run_lobpcg_step(X,g,cp,steps=8,k=18,parts=9,row_block=29,tol=1e-7)
            if result['numerical_converged']:break
        assert result['numerical_converged'],result
        with np.load(cp,allow_pickle=False) as f:res=f['eigenvalues']
        eigerr=float(np.max(np.abs(expected-res)))
        assert eigerr<1e-4,(eigerr,result)
    return {'matrix_max_abs_diff':err1,'centered_max_abs_diff':err2,
            'largest_18_eigenvalue_max_abs_diff':eigerr,
            'resumed_lobpcg_certified':True,'tested_part_counts':[8,9]}

if __name__=='__main__':
    import json
    print(json.dumps(run(),indent=2))
