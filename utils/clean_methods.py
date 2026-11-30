"""Group 8 V10 FDIC model development (2011--2024 sources only)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

SEED=763
FEATURES=['ASSET','CHBAL','COREDEP','DEP','DEPUNINS','EEFFR','ELNATR','EQV','LNATRESR','LNLSDEPR','NCLNLSR','NIM','NIMY','NONII','NTLNLSR','NUMEMP','OFFDOM','RBC1AAJ','RBCRWAJ','ROA','ROE','SC']
MODELS=['Mean','Persistence','Linear','Ridge','DecisionTree','RandomForest','GradientBoosting','Forward6+Ridge','Backward12+Ridge','PCA+Ridge','FullKernelPCA+Ridge']


def read_raw(data_dir):
    """Use the fourteen Q4 files from 2011 through 2024; never use 2025 labels."""
    frames=[]
    for year in range(2011,2025):
        frame=pd.read_csv(Path(data_dir)/f'fdic_{year}_q4.csv')
        frame['YEAR']=year
        assert not frame['CERT'].duplicated().any(),f'duplicate CERT {year}'
        frames.append(frame)
    panel=pd.concat(frames,ignore_index=True)
    for c in FEATURES: panel[c]=pd.to_numeric(panel[c],errors='coerce')
    return panel


def paired_development(panel):
    outcomes=panel[['CERT','YEAR','ROA']].copy()
    outcomes['YEAR']-=1
    outcomes=outcomes.rename(columns={'ROA':'TARGET_ROA'})
    pairs=panel.merge(outcomes,on=['CERT','YEAR'],how='inner',validate='one_to_one')
    dev=pairs.loc[pairs.YEAR<=2023].copy().reset_index(drop=True)
    assert dev.shape[0]>3000
    assert dev.TARGET_ROA.notna().all()
    assert dev.groupby(['CERT','YEAR']).size().max()==1
    forecast=panel.loc[panel.YEAR==2024].copy().reset_index(drop=True)
    return dev,forecast


def outer_splits(dev):
    for yr in [2019,2020,2021,2022,2023]:
        ti=np.flatnonzero((dev.YEAR<=yr-2).to_numpy())
        vi=np.flatnonzero((dev.YEAR==yr).to_numpy())
        yield yr,ti,vi


def inner_splits(train_dev):
    """V10 strict chronology: five most-recent eligible years with a one-year predictor gap.

    Requires development predictor years from 2011 onward. This rule replaces
    the original mixed GroupKFold warm-start of V3--V8; no future rows in
    training or tuning, and no cross-bank grouped folds masquerade as time CV.
    """
    max_year=int(train_dev.YEAR.max())
    for val_year in range(max_year-4,max_year+1):
        ti=np.flatnonzero((train_dev.YEAR<=val_year-2).to_numpy())
        vi=np.flatnonzero((train_dev.YEAR==val_year).to_numpy())
        assert len(ti)>1000 and len(vi)>1000, (val_year,len(ti),len(vi))
        assert train_dev.iloc[ti].YEAR.max()<=val_year-2
        assert train_dev.iloc[vi].YEAR.eq(val_year).all()
        yield ti,vi


def scale_data(train,valid):
    imputer=SimpleImputer(strategy='median')
    Xtr=imputer.fit_transform(train[FEATURES]); Xva=imputer.transform(valid[FEATURES])
    scaler=StandardScaler()
    return scaler.fit_transform(Xtr),scaler.transform(Xva)


def make_model(name,setting):
    if name=='Linear':return LinearRegression()
    if name=='Ridge':return Ridge(alpha=float(setting))
    if name=='DecisionTree':return DecisionTreeRegressor(max_depth=int(setting),min_samples_leaf=30,random_state=SEED)
    if name=='RandomForest':return RandomForestRegressor(n_estimators=30,max_depth=int(setting),min_samples_leaf=20,max_samples=0.7,max_features=0.7,random_state=SEED,n_jobs=1)
    if name=='GradientBoosting':return HistGradientBoostingRegressor(max_iter=int(setting),max_leaf_nodes=15,learning_rate=0.05,l2_regularization=1.,random_state=SEED)
    raise ValueError(name)


def candidate_settings(name):
    return {'Linear':[None],'Ridge':[0.1,10.,100.],'DecisionTree':[4,8],'RandomForest':[6,10],'GradientBoosting':[60,120]}[name]


def tune_model(name,train_data):
    """Select hyperparameters using training years only and an inner one-year gap."""
    scores=[]
    for setting in candidate_settings(name):
        errors=[]
        for ti,vi in inner_splits(train_data):
            tr=train_data.iloc[ti]; va=train_data.iloc[vi]
            xtr,xva=scale_data(tr,va)
            model=make_model(name,setting)
            model.fit(xtr,tr.TARGET_ROA.to_numpy())
            errors.append(mean_absolute_error(va.TARGET_ROA,model.predict(xva)))
        scores.append((np.mean(errors),setting))
    scores.sort(key=lambda x:x[0]); return scores[0][1]


def fit_predict_model(name,setting,train,valid):
    xtr,xva=scale_data(train,valid)
    model=make_model(name,setting).fit(xtr,train.TARGET_ROA.to_numpy())
    return model.predict(xva)


def gram_fold(train,valid):
    xtr,xva=scale_data(train,valid)
    xm=xtr.mean(0); yc=train.TARGET_ROA.to_numpy(); ym=yc.mean()
    xc=xtr-xm
    return {'gram':xc.T@xc,'xty':xc.T@(yc-ym),'xva':xva-xm,
            'ybar':ym,'yva':valid.TARGET_ROA.to_numpy()}


def _subset_error(col_indices,alpha,cached):
    errors=[]
    for x in cached:
        G=x['gram'][np.ix_(col_indices,col_indices)]
        b=x['xty'][col_indices]
        coef=np.linalg.solve(G+float(alpha)*np.eye(len(col_indices)),b)
        pred=x['xva'][:,col_indices]@coef+x['ybar']
        errors.append(np.abs(x['yva']-pred).mean())
    return float(np.mean(errors))


def select_features(train_data,direction):
    """Fully training-only forward/backward selection with a nested chronological score."""
    cache=[gram_fold(train_data.iloc[ti],train_data.iloc[vi]) for ti,vi in inner_splits(train_data)]
    assert cache
    cols=list(range(len(FEATURES)))
    wanted=6 if direction=='forward' else 12
    if direction=='forward': cols=[]
    alphas=[0.1,10.,100.]
    while len(cols)!=wanted:
        if direction=='forward': candidates=[cols+[j] for j in range(len(FEATURES)) if j not in cols]
        else: candidates=[[j for j in cols if j!=removed] for removed in cols]
        ranked=[]
        for group in candidates:
            opts=[(_subset_error(group,a,cache),a) for a in alphas]
            best=min(opts)
            ranked.append((best[0],tuple(group),best[1]))
        ranked.sort(key=lambda z:(z[0],z[1]))
        cols=list(ranked[0][1])
    alpha=min(alphas,key=lambda a:_subset_error(cols,a,cache))
    return cols,alpha


def fit_predict_selected(train,valid,columns,alpha):
    xtr,xva=scale_data(train,valid)
    model=Ridge(alpha=alpha)
    model.fit(xtr[:,columns],train.TARGET_ROA)
    return model.predict(xva[:,columns])


def tune_pca(train_data):
    grid=[(n,alpha) for n in (6,12,18) for alpha in (0.1,10.,100.)]
    results=[]
    for n,alpha in grid:
        errors=[]
        for ti,vi in inner_splits(train_data):
            tr=train_data.iloc[ti];va=train_data.iloc[vi];xtr,xva=scale_data(tr,va)
            pca=PCA(n_components=n,random_state=SEED).fit(xtr)
            model=Ridge(alpha=alpha).fit(pca.transform(xtr),tr.TARGET_ROA)
            errors.append(mean_absolute_error(va.TARGET_ROA,model.predict(pca.transform(xva))))
        results.append((float(np.mean(errors)),n,alpha))
    return sorted(results)[0][1:]


def fit_predict_pca(train,valid,n,alpha):
    xtr,xva=scale_data(train,valid)
    pca=PCA(n_components=n,random_state=SEED).fit(xtr)
    model=Ridge(alpha=alpha).fit(pca.transform(xtr),train.TARGET_ROA)
    return model.predict(pca.transform(xva))


def kernel_pca_transform(xtrain,xvalid,k=8,gamma=None,block=256):
    """Full-sample RBF kernel eigenspace computed by block randomized iteration.

    No landmark sampling: each multiplication uses every training bank.
    The eigensolver is iterative; reported relative residuals quantify accuracy.
    """
    n,d=xtrain.shape
    gamma=float(1/d if gamma is None else gamma)
    rng=np.random.default_rng(SEED)

    def raw_matmat(v):
        v=np.asarray(v,dtype=np.float64)
        if v.ndim==1:v=v[:,None]
        out=np.empty((n,v.shape[1]),dtype=np.float64)
        for start in range(0,n,block):
            end=min(start+block,n)
            D=cdist(xtrain[start:end],xtrain,metric='sqeuclidean')
            np.exp(-gamma*D,out=D)
            out[start:end]=D@v
        return out

    def centered_matmat(v):
        v=v-v.mean(axis=0)
        w=raw_matmat(v)
        return w-w.mean(axis=0)

    basis=k+24
    Q,_=np.linalg.qr(centered_matmat(rng.standard_normal((n,basis))),mode='reduced')
    # Iteration count selected before seeing any outcome or outer-fold score.
    for _ in range(7):
        Q,_=np.linalg.qr(centered_matmat(Q),mode='reduced')
    KQ=centered_matmat(Q)
    B=Q.T@KQ
    eigvals_small,U_small=np.linalg.eigh((B+B.T)/2)
    order=np.argsort(eigvals_small)[::-1][:k]
    eigvals=np.asarray(eigvals_small[order]);U=Q@U_small[:,order]
    assert eigvals.min()>0
    U-=U.mean(axis=0)
    U/=np.linalg.norm(U,axis=0)
    KU=raw_matmat(U)
    correction=KU.mean(axis=0)
    resid=float(max(np.linalg.norm(KU[:,j]-correction[j]-eigvals[j]*U[:,j])/eigvals[j] for j in range(k)))
    train_scores=U*np.sqrt(eigvals)
    valid_scores=np.empty((len(xvalid),k),dtype=np.float64)
    for start in range(0,len(xvalid),block):
        end=min(start+block,len(xvalid))
        D=cdist(xvalid[start:end],xtrain,metric='sqeuclidean')
        np.exp(-gamma*D,out=D)
        valid_scores[start:end]=(D@U-correction)/np.sqrt(eigvals)
    return train_scores,valid_scores,resid,eigvals


def fit_predict_full_kernel(train,valid):
    """Legacy matrix-free full-kernel implementation; not used in V10 benchmark."""
    xtr,xva=scale_data(train,valid)
    tr,va,resid,vals=kernel_pca_transform(xtr,xva,k=8)
    # Training-only scaling avoids arbitrarily different regularization across components.
    scaler=StandardScaler();tr=scaler.fit_transform(tr);va=scaler.transform(va)
    model=Ridge(alpha=10.).fit(tr,train.TARGET_ROA)
    return model.predict(va),resid,vals


def model_metrics(y,p):
    return {'MAE':float(mean_absolute_error(y,p)),
            'RMSE':float(np.sqrt(mean_squared_error(y,p))),
            'R2':float(r2_score(y,p))}
