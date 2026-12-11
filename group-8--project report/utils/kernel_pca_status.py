"""Summarize only hash-verified full-kernel hyperparameter results."""
import json
from pathlib import Path
import numpy as np
from utils.full_kernel_pca import ROOT,OUT,GAMMAS,hash_rows
from utils.run_kernel_pca_experiments import verify_sources,verify_table,CHECKPOINT_DIR
from utils.run_standard_experiments import load_development

def status():
    raw=verify_sources();dev=load_development();assert len(dev)==73212
    completed=[];pending=[];cp=[]
    for yr in range(2013,2022):
        tr=dev.loc[dev.YEAR<=yr-2];va=dev.loc[dev.YEAR==yr]
        for gamma in GAMMAS:
            suffix='low' if gamma==GAMMAS[0] else 'high'
            stem=f'inner_{yr}_gamma_{suffix}'
            csv=OUT/f'{stem}.csv';meta=OUT/f'{stem}.json'
            if csv.is_file() and meta.is_file():
                result=verify_table(csv,meta,tr,va,gamma)
                md=json.loads(meta.read_text())
                completed.append({'stem':stem,'scores':len(result),
                  'solver':md['solver'],'max_relative_residual':float(md['diagnostics']['max_residual'] if 'max_residual' in md['diagnostics'] else md['diagnostics']['independent_original_kernel_max_residual'])})
            else:
                pending.append(stem)
                f=CHECKPOINT_DIR/f'{stem}_iterates.npz'
                if f.is_file():
                    with np.load(f,allow_pickle=False) as x:
                        cp.append({'stem':stem,'iterations':int(x['iterations']),
                          'max_relative_residual':float(np.max(x['residual']))})
    assert sum(x['scores'] for x in completed)==len(completed)*9
    outer=[]
    for yr in range(2019,2024):
        f=OUT/f'fold_{yr}_full_kernel_predictions.csv';m=OUT/f'fold_{yr}_full_kernel_meta.json'
        if f.is_file() and m.is_file():outer.append(yr)
    final_path=ROOT/'verification'/'final_model_verification.json'
    final_pass=bool(final_path.exists() and json.loads(final_path.read_text()).get('completed') is True and json.loads(final_path.read_text()).get('validated_model_year_scores')==55)
    return {'status':'VERIFIED_COMPLETE' if final_pass else ('INCOMPLETE' if len(completed)<18 or len(outer)<5 else 'READY_FOR_FINAL_AUDIT'),
       'historical_data_sources_validated':len(raw),
       'completed_inner_year_gamma_pairs':len(completed),'total_inner_year_gamma_pairs':18,
       'completed_inner_scores':len(completed)*9,'required_inner_scores':162,
       'certified_inner_results':completed,'unfinished_pairs':pending,
       'intermediate_eigensolver_checkpoints_not_certified':cp,
       'outer_years_with_saved_predictions':outer,
       'full_11_model_final_verified':final_pass}

if __name__=='__main__':
  out=status();audit=ROOT/'verification';audit.mkdir(exist_ok=True)
  p=audit/'kernel_pca_progress.json';p.write_text(json.dumps(out,indent=2)+'\n')
  print(json.dumps({k:v for k,v in out.items() if k not in ('certified_inner_results','unfinished_pairs')},indent=2))
