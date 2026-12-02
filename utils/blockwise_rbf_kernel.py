"""Full RBF Kernel PCA over ALL banks, 9 logical segments, memory bound.

A numerical eigensolver is necessarily iterative. This file is a candidate solver
and never certifies a model unless the independent original float64 RBF kernel
residual passes. Segmenting the *rows* does not segment the training population.
"""
from __future__ import annotations
import os,sys,time,json,hashlib,math,argparse,warnings
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator, lobpcg
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

class NinePartExactRBF:
    def __init__(self, x: np.ndarray, gamma: float, parts: int=9, row_block:int=256):
        self.x=np.ascontiguousarray(x,dtype=np.float64)
        self.n,self.d=self.x.shape
        self.norms=np.einsum('ij,ij->i',self.x,self.x)
        self.gamma=float(gamma)
        self.parts=int(parts)
        self.row_block=int(row_block)
        assert self.n>18 and self.parts>0 and self.row_block>0
        self.bounds=[(i*self.n//self.parts,(i+1)*self.n//self.parts) for i in range(self.parts)]
        self.calls=0
    def raw(self,v):
        v=np.asarray(v,dtype=np.float64);one=v.ndim==1
        if one:v=v[:,None]
        assert v.shape[0]==self.n
        out=np.empty((self.n,v.shape[1]),dtype=np.float64)
        for a,b in self.bounds:
            for start in range(a,b,self.row_block):
                stop=min(start+self.row_block,b)
                D=self.x[start:stop]@self.x.T
                D*= -2.
                D+=self.norms[start:stop,None]
                D+=self.norms[None,:]
                np.maximum(D,0,out=D)
                D*= -self.gamma
                np.exp(D,out=D)
                out[start:stop]=D@v
        self.calls+=1
        return out[:,0] if one else out
    def centered(self,v):
        v=np.asarray(v,dtype=np.float64)
        y=self.raw(v-v.mean(axis=0,keepdims=(v.ndim==2)))
        return y-y.mean(axis=0,keepdims=(y.ndim==2))
    def linear_operator(self):
        return LinearOperator((self.n,self.n),matvec=self.centered,matmat=self.centered,dtype=np.float64)
    def residual(self,eigvals,eigvecs):
        e=np.asarray(eigvals,dtype=np.float64);U=np.asarray(eigvecs,dtype=np.float64)
        return np.linalg.norm(self.centered(U)-U*e[None,:],axis=0)/e

def run_lobpcg_step(x,gamma,checkpoint,steps=5,tol=1e-6,parts=9,row_block=256,k=18):
    """Resume a compact 18-vector block LOBPCG solver from the saved starting vectors.
    Saving a checkpoint does not imply convergence. Independent residual needed.
    """
    checkpoint=Path(checkpoint); checkpoint.parent.mkdir(parents=True,exist_ok=True)
    op=NinePartExactRBF(x,gamma,parts,row_block)
    digest=hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
    if checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as d:
            assert str(d['data_sha256'])==digest
            assert abs(float(d['gamma'])-gamma)<1e-15
            assert int(d['n'])==len(x) and int(d['k'])==k
            X=d['vectors'].copy(); past=int(d['iterations'])
    else:
        rng=np.random.default_rng(763)
        X=rng.standard_normal((len(x),k))
        X-=X.mean(axis=0)
        X,_=np.linalg.qr(X,mode='reduced'); past=0
    start=time.monotonic()
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter('always')
        val,U=lobpcg(op.linear_operator(),X,largest=True,tol=tol,maxiter=int(steps),retResidualNormsHistory=False)
    # Independent check against full float64 RBF (same operator but separate evaluation)
    ix=np.argsort(val)[::-1];val=val[ix];U=U[:,ix]
    residual=op.residual(val,U)
    ok=bool(np.isfinite(val).all() and np.all(val>0) and np.isfinite(residual).all() and np.max(residual)<=1e-4)
    temp=checkpoint.with_suffix('.working.npz')
    np.savez_compressed(temp, vectors=U,eigenvalues=val,residual=residual,
                        data_sha256=digest,gamma=gamma,n=len(x),k=k,iterations=past+steps)
    os.replace(temp,checkpoint)
    result={'n':len(x),'gamma':gamma,'segments':parts,'row_block':row_block,
            'effective_max_block_bytes':int(row_block*len(x)*8),'iterations_attempted':past+steps,
            'numerical_converged':ok,'max_relative_residual':float(residual.max()),
            'max_eigenvalue':float(val.max()),'min_eigenvalue':float(val.min()),
            'elapsed_seconds':time.monotonic()-start,'kernel_matvecs':op.calls,
            'warnings':[str(n.message)[:200] for n in notes]}
    return result
