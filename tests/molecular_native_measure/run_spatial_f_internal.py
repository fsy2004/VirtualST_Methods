"""F-only spatial transfer-shrinkage conduct: ten100-step fits, no H access."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from virtualst.stagewise_native_risk import BaseReference,NativeBatch
from virtualst.cached_native_io import load_cached_case,read_native_panel,combine_cached_features
from virtualst.molecular_spatial_field import SpatialConfig,fit_transfer_spatial_field

F=('A1','B1','C1','D1')
LIMITS=dict(wall_seconds=120,rss_bytes=2_000_000_000,threads=1,families=2,
            fits_per_family=5,steps_per_fit=100,total_adam_updates=1000)


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def execute(args):
    started=time.monotonic()
    def check():
        if time.monotonic()-started>LIMITS['wall_seconds']: raise TimeoutError('F-only120second cap reached')
    root=Path(__file__).resolve().parents[2]
    intake=json.loads(args.intake.read_text(encoding='utf8'))
    rows={r['case_id']:r for r in intake['cases'] if r['case_id'] in F}
    if set(rows)!=set(F): raise ValueError('Exact four declared F cases required')
    symbols=tuple(intake['fixed_panel_symbols'])
    genes=tuple(next(r['ensembl'] for r in intake['kang_gene_mapping'] if r['symbol']==s) for s in symbols)
    if len(genes)!=15 or 'USP18' in symbols: raise ValueError('Declared fixed15gene panel required')
    base=BaseReference(intake['weight_sha256_recorded'],intake['encoder'],
                       'frozen-native-crop-no-added-context',intake['derivation'])
    cases=[]; panels=[]; groups=[]; scenes=[]; pins={}
    # No branch in this driver opens an H feature, H count or H score artifact.
    for cid in F:
        check(); row=rows[cid]; pins[cid]={}
        for kind in ('features','selection','counts'):
            pin=row['fresh_identity']['pins'][kind]; path=root/pin['path']
            if sha(path)!=pin['sha256']: raise ValueError('F input hash mismatch '+cid+':'+kind)
            pins[cid][kind]=pin
        case=load_cached_case(root/row['feature_path'],root/row['selection']['path'],cid,row['patient_id'],base)
        panel=read_native_panel(root/row['count_source']['path'],case,symbols,genes,role='fit')
        cases.append(case); panels.append(panel)
        groups.extend([case.group_id]*len(case.spot_ids)); scenes.extend([cid]*len(case.spot_ids))
    features=combine_cached_features(cases)
    targets=np.concatenate([p.targets for p in panels]); mask=np.concatenate([p.mask for p in panels])
    batch=NativeBatch(features,targets,mask,tuple(groups),genes,features.row_ids)
    with np.load(args.kang_profiles,allow_pickle=False) as saved:
        columns=[tuple(saved['gene_ids'].tolist()).index(g) for g in genes]
        molecular=saved['raw_profiles'][:,:,columns].copy()
    control=molecular[0].mean(0); delta=(molecular[1]-molecular[0]).mean(0)
    ratio=np.zeros(len(genes)); np.divide(delta,control,out=ratio,where=control>0)
    unsupported=[genes[i] for i in range(len(genes)) if control[i]==0]
    cfg=SpatialConfig()
    if asdict(cfg)!=dict(hidden=8,steps=100,learning_rate=.01,seed=17,ridge=1e-6,checkpoint_every=10,alpha_ridge=0.):
        raise ValueError('Default configuration drift from declared fixed work')
    write(args.output/'inputs.json',dict(source_commit=args.source_commit,F_cases=F,pins=pins,
        native_audits={c.case_id:p.audit for c,p in zip(cases,panels)},gene_ids=genes,symbols=symbols,
        molecular_source=dict(path=str(args.kang_profiles),sha256=sha(args.kang_profiles)),
        program_ratio=ratio.tolist(),unsupported_source_dimensions=unsupported,configuration=asdict(cfg),limits=LIMITS,
        scope='Internal F-only learning and group transfer shrinkage; no H inference/truth or independent validation'))
    results={}
    for family,program_ratio in [('molecular',ratio),('free_gene',None)]:
        check()
        fitted=fit_transfer_spatial_field(batch,tuple(scenes),cfg,program_ratio=program_ratio)
        model_path=args.output/(family+'_model.npz'); fitted.model.save(model_path)
        write(args.output/(family+'_history.json'),fitted.history)
        group_scores={}; budget_errors={}
        for case,panel in zip(cases,panels):
            # F-only diagnostic, not a held-H prediction export.
            predicted=fitted.model.predict_scene(case.features,scene_id=case.case_id,complete_row_ids=case.features.row_ids).values
            residual=predicted[panel.mask]-panel.targets[panel.mask]
            constant=np.broadcast_to(fitted.model.mean_counts,predicted.shape)
            baseline_error=constant[panel.mask]-panel.targets[panel.mask]
            group_scores[case.group_id]=dict(fitted_mse=float(np.mean(residual**2)),constant_mse=float(np.mean(baseline_error**2)))
            budget_errors[case.case_id]=float(np.max(np.abs(predicted.mean(0)-fitted.model.mean_counts)))
        transfer,refit=fitted.history
        results[family]=dict(status=fitted.status,final_alpha=fitted.model.alpha,
            transfer=transfer,refit=refit,
            refit_status='COMPLETE' if refit['refit_alpha']>0 else 'STALLED_VALID',
            F_group_scores=group_scores,equal_Fgroup_mse=float(np.mean([v['fitted_mse'] for v in group_scores.values()])),
            equal_Fgroup_constant_mse=float(np.mean([v['constant_mse'] for v in group_scores.values()])),
            scene_mean_budget_max_error=budget_errors,model=dict(path=str(model_path),sha256=sha(model_path)))
        write(args.output/'progress.json',dict(completed_families=results,elapsed_seconds=time.monotonic()-started))
        check()
    report=dict(status='COMPLETE',source_commit=args.source_commit,limits=LIMITS,configuration=asdict(cfg),
                elapsed_seconds=time.monotonic()-started,results=results,H_access=False,
                interpretation='All four original F groups remain fitting/development material. Cross-fit A/B/alpha and all-F scores exercise shrinkage conduct only; alpha0 and constant output are valid. No H benefit is estimated or claimed.')
    write(args.output/'result.json',report)
    print(json.dumps(dict(status='COMPLETE',elapsed_seconds=report['elapsed_seconds'],families={k:dict(status=v['status'],alpha=v['final_alpha'],F_mse=v['equal_Fgroup_mse']) for k,v in results.items()}),indent=2))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--intake',type=Path,required=True); parser.add_argument('--kang-profiles',type=Path,required=True)
    parser.add_argument('--source-commit',required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True); status=args.output/'status.json'
    if status.exists(): raise FileExistsError('Use fresh retained output directory')
    write(status,dict(status='STARTED',limits=LIMITS))
    try:
        execute(args); write(status,dict(status='COMPLETE'))
    except Exception as error:
        write(status,dict(status='DEADLINE' if isinstance(error,TimeoutError) else 'ERROR',type=type(error).__name__,message=str(error)))
        (args.output/'error.txt').write_text(traceback.format_exc(),encoding='utf8'); raise


if __name__=='__main__': main()
