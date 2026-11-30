"""Independent numerical checks against sklearn full KernelPCA, no landmarks.

These tests are algorithm validation, NOT a replacement for the 2011-2024
course experiment or a claim that full five-outer-fold training is complete.
"""
import json, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import StandardScaler
from utils.full_kernel_pca_v13 import FullRBF, kpca_scores, ridge_prediction, ROOT
from utils.strict5_non_kernel_v10 import load_development, five_inner

rng=np.random.default_rng(763)
X=rng.normal(size=(85,7))
Y=rng.normal(size=(23,7))
gamma=1/7
k=6
f=FullRBF(X,gamma,block=13)
vals,vec,corr,resid=f.eigenspace(k,tol=1e-9)
tr=vec*np.sqrt(vals)
va=f.transform(Y,vals,vec,corr)
ref=KernelPCA(n_components=k,kernel='rbf',gamma=gamma,eigen_solver='dense',random_state=763)
reftrain=ref.fit_transform(X)
refvalid=ref.transform(Y)
assert np.allclose(vals,ref.eigenvalues_,atol=1e-7,rtol=1e-7),(vals,ref.eigenvalues_)
# ARPACK and dense eigensolvers can return opposite signs for eigenvectors.
sgn=np.sign(np.sum(tr*reftrain,axis=0));sgn[sgn==0]=1
assert np.allclose(tr*sgn,reftrain,atol=2e-6,rtol=1e-5)
assert np.allclose(va*sgn,refvalid,atol=2e-6,rtol=1e-5)
assert resid.max()<1e-6
# Check operator exactly equals a fully centered dense RBF kernel Kc.
K=np.exp(-gamma*cdist(X,X,metric='sqeuclidean'))
H=np.eye(len(X))-np.ones((len(X),len(X)))/len(X)
V=rng.normal(size=(len(X),3))
assert np.allclose(f.centered(V),H@K@H@V,atol=1e-9)
# Verify non-leakage fold sizes using actual 2011-2024 source data.
dev=load_development()
assert len(dev)==73212
for outer in range(2019,2024):
    train=dev.loc[dev.YEAR<=outer-2]
    splits=list(five_inner(train))
    assert len(splits)==5
    assert [int(train.iloc[vi].YEAR.iloc[0]) for _,vi in splits]==list(range(outer-6,outer-1))
    for ti,vi in splits:
        assert train.iloc[ti].YEAR.max()<=train.iloc[vi].YEAR.min()-2
assert not (ROOT/'data'/'fdic_2025_q4.csv').exists()
print(json.dumps({'checks_passed':['eigenvalues_match_sklearn_full_KPCA','training_scores_match_sklearn','validation_scores_match_sklearn','eigen_residual_verified','matrixfree_equals_dense_kernel','2011_2024_outer_and_inner_folds_are_chronological','2025_data_absent'], 'status':'NUMERICAL_UNIT_TESTS_ONLY_NOT_FULL_RUN'},indent=2))
