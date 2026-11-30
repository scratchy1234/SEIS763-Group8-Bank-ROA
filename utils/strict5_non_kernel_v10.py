"""V10 research: five chronological inner folds for every 2019--2023 outer year.

Historical predictor years 2011--2023; next-year ROA targets through 2024.
Never reads a 2025 outcome, legacy prediction freeze, or report/presentation.
Train predictor year <= validation predictor year-2 in every split.
This script changes no archived v3-v8 result.
"""
from __future__ import annotations
import json,hashlib,os,sys,time
from pathlib import Path
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils import clean_methods as cm

OUT=ROOT/'results_v10';AUDIT=ROOT/'audit_v10'
YEARS=tuple(range(2019,2024))
MODELS=('Mean','Persistence','Linear','Ridge','DecisionTree','RandomForest','GradientBoosting','Forward6+Ridge','Backward12+Ridge','PCA+Ridge')

def load_development():
    frames=[]
    for year in range(2011,2025):
        path=ROOT/'data'/f'fdic_{year}_q4.csv'
        assert path.is_file(),path
        df=pd.read_csv(path)
        assert df.REPDTE.eq(year*10000+1231).all()
        assert df.CERT.notna().all() and df.CERT.is_unique
        df['YEAR']=year
        frames.append(df)
    panel=pd.concat(frames,ignore_index=True)
    for c in cm.FEATURES:panel[c]=pd.to_numeric(panel[c],errors='coerce')
    dev,fore=cm.paired_development(panel)
    assert len(dev)==73212 and not dev.TARGET_ROA.isna().any()
    assert dev.YEAR.min()==2011 and dev.YEAR.max()==2023
    return dev

def five_inner(train_dev):
    max_year=int(train_dev.YEAR.max());yrs=list(range(max_year-4,max_year+1))
    assert len(yrs)==5
    for year in yrs:
        ti=np.flatnonzero((train_dev.YEAR<=year-2).to_numpy())
        vi=np.flatnonzero((train_dev.YEAR==year).to_numpy())
        assert len(ti)>1000 and len(vi)>1000,(year,len(ti),len(vi))
        assert train_dev.iloc[ti].YEAR.max() <= year-2
        assert train_dev.iloc[vi].YEAR.eq(year).all()
        yield ti,vi

def validate_folds(dev):
    ret=[]
    for yr,ti,vi in cm.outer_splits(dev):
        tr=dev.iloc[ti];v=dev.iloc[vi]
        assert yr in YEARS and tr.YEAR.max()==yr-2 and v.YEAR.eq(yr).all()
        splits=list(five_inner(tr)); assert len(splits)==5
        for it,iv in splits:
            a=tr.iloc[it];b=tr.iloc[iv]
            assert a.YEAR.max()<=b.YEAR.min()-2
            assert a.TARGET_ROA.notna().all() and b.TARGET_ROA.notna().all()
            ret.append({'outer_year':yr,'outer_train_n':len(tr),'outer_val_n':len(v),'inner_val_year':int(b.YEAR.iloc[0]),'inner_train_n':len(a),'inner_val_n':len(b),'inner_train_max_year':int(a.YEAR.max())})
    assert len(ret)==25
    trace=pd.DataFrame(ret)
    AUDIT.mkdir(exist_ok=True)
    trace.to_csv(AUDIT/'ACTUAL_FOLD_TRACE_V10.csv',index=False)
    return trace

def run():
    OUT.mkdir(exist_ok=True);AUDIT.mkdir(exist_ok=True)
    assert not (ROOT/'data'/'fdic_2025_q4.csv').exists()
    check=json.loads((ROOT / 'audit_v10' / 'PRECHECK_V10.json' if (ROOT / 'audit_v10' / 'PRECHECK_V10.json').exists() else ROOT / 'utils' / 'PRECHECK_V10.json').read_text())
    assert check['status']=='compatible' and check['2025_labels_used'] is False
    for record in check['rows_by_year']:
        year=record['year'];p=ROOT/'data'/f'fdic_{year}_q4.csv'
        assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],year
    dev=load_development();trace=validate_folds(dev)
    previous=cm.inner_splits;cm.inner_splits=five_inner
    try:
        for year,idx,vidx in cm.outer_splits(dev):
            fn=OUT/f'fold_{year}_nonkernel_predictions.csv';cn=OUT/f'fold_{year}_nonkernel_choices.json'
            if fn.exists() and cn.exists():
                sub=pd.read_csv(fn)
                assert len(sub)==len(vidx) and set(MODELS).issubset(sub.columns)
                assert sub.YEAR.eq(year).all()
                print('SKIP verified existing',year,flush=True);continue
            tr=dev.iloc[idx];valid=dev.iloc[vidx];y=valid.TARGET_ROA.to_numpy()
            print('BEGIN',year,'train',len(tr),'valid',len(valid),'inner_years',trace[trace.outer_year==year].inner_val_year.tolist(),flush=True)
            preds={'Mean':np.repeat(tr.TARGET_ROA.mean(),len(valid)),'Persistence':valid.ROA.to_numpy()}
            chosen={};st=time.monotonic()
            for name in ('Linear','Ridge','DecisionTree','RandomForest','GradientBoosting'):
                cfg=cm.tune_model(name,tr)
                preds[name]=cm.fit_predict_model(name,cfg,tr,valid)
                chosen[name]=cfg
                print(' ',year,name,'choice',cfg,'MAE',round(float(np.mean(np.abs(y-preds[name]))),5),'time',int(time.monotonic()-st),flush=True)
            for direction,name in (('forward','Forward6+Ridge'),('backward','Backward12+Ridge')):
                cols,alpha=cm.select_features(tr,direction)
                preds[name]=cm.fit_predict_selected(tr,valid,cols,alpha)
                chosen[name]={'features':[cm.FEATURES[c] for c in cols],'alpha':alpha}
                print(' ',year,name,'MAE',round(float(np.mean(np.abs(y-preds[name]))),5),'time',int(time.monotonic()-st),flush=True)
            components,alpha=cm.tune_pca(tr)
            preds['PCA+Ridge']=cm.fit_predict_pca(tr,valid,components,alpha)
            chosen['PCA+Ridge']={'components':components,'alpha':alpha}
            assert tuple(preds)==MODELS
            rec=pd.DataFrame({'CERT':valid.CERT.to_numpy(),'YEAR':valid.YEAR.to_numpy(),'TARGET_ROA':y,**preds})
            assert all(np.isfinite(rec[m]).all() for m in MODELS)
            tmp=fn.with_suffix('.tmp');rec.to_csv(tmp,index=False);tmp.replace(fn)
            cn.write_text(json.dumps({'outer_year':year,'training_years':sorted(tr.YEAR.unique().tolist()),'outer_valid_year':year,'inner_years':trace[trace.outer_year==year].inner_val_year.tolist(),'settings':chosen,'elapsed_seconds':time.monotonic()-st},indent=2)+'\n')
            print('COMPLETE',year,'elapsed',round(time.monotonic()-st,1),'rows',len(rec),flush=True)
    finally:
        cm.inner_splits=previous
    metrics=[]
    for year in YEARS:
        f=OUT/f'fold_{year}_nonkernel_predictions.csv'
        a=pd.read_csv(f)
        assert a.YEAR.eq(year).all() and a.CERT.is_unique
        assert len(a)==len(dev.loc[dev.YEAR==year])
        for name in MODELS:
            metrics.append({'year':year,'model':name,'n':len(a),**cm.model_metrics(a.TARGET_ROA.to_numpy(),a[name].to_numpy())})
    scores=pd.DataFrame(metrics)
    scores.to_csv(OUT/'strict_fivefold_10model_fold_metrics.csv',index=False)
    summary=scores.groupby('model',as_index=False).agg(MAE=('MAE','mean'),RMSE=('RMSE','mean'),R2=('R2','mean'),folds=('year','nunique')).sort_values('MAE')
    summary.to_csv(OUT/'strict_fivefold_10model_summary.csv',index=False)
    audit={'passed':True,'total_data_pairs':len(dev),'folds':5,'inner_folds_each_outer':5,'models':len(MODELS),'metrics':len(scores),'distinct_validation_records':sum(len(pd.read_csv(OUT/f'fold_{i}_nonkernel_predictions.csv')) for i in YEARS),'2025_data_present':False,'inner_validation_years_by_outer':{str(y):trace[trace.outer_year==y].inner_val_year.tolist() for y in YEARS}}
    (AUDIT/'NONKERNEL_V10_QA.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('\nRESULT\n',summary.to_string(index=False),flush=True)
if __name__=='__main__':run()
