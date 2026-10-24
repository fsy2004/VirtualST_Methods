"""One locked adaptive H-development comparison with held RNA read after sealing."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import numpy as np
from virtualst.stagewise_native_risk import BaseReference
from virtualst.molecular_native_measure import MolecularBank, Config, fit_measure, fit_metric_native
from virtualst.molecular_bank_io import fit_contrast_program
from virtualst.cached_native_io import load_cached_case,read_native_panel,forward_program_scale,combine_cached_features

F=('A1','B1','C1','D1'); H=('E1','F1','G2','H1')
ARMS=('Fgene_mean','anchor','identity','diagonal_contrast','full_contrast','endpoint','basal_pc1')


def write(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def direction(vector):
    norm=float(np.linalg.norm(vector))
    return vector/norm if norm>0 else np.zeros_like(vector)


def execute(args):
    started=time.monotonic(); last_model=None
    def check():
        if time.monotonic()-started>180: raise TimeoutError('Declared180second work cap reached')
    root=Path(__file__).resolve().parents[2]
    intake=json.loads(args.intake.read_text(encoding='utf8'))
    by_case={row['case_id']:row for row in intake['cases']}
    symbols=tuple(intake['fixed_panel_symbols'])
    gene_ids=tuple(next(row['ensembl'] for row in intake['kang_gene_mapping'] if row['symbol']==s) for s in symbols)
    if len(symbols)!=15 or 'USP18' in symbols: raise ValueError('Locked15gene panel mismatch')
    base=BaseReference(intake['weight_sha256_recorded'],intake['encoder'],
                       'frozen-native-crop-no-added-context',intake['derivation'])
    cached={}; pins={}; fit_audit={}
    for cid in F+H:
        check(); row=by_case[cid]
        pins[cid]={}
        for label in ('features','selection'):
            pin=row['fresh_identity']['pins'][label]; path=root/pin['path']
            actual=digest(path)
            if actual!=pin['sha256']: raise ValueError('Input hash mismatch '+cid+':'+label)
            pins[cid][label]=dict(pin,verified_sha256=actual)
        cached[cid]=load_cached_case(root/row['feature_path'],root/row['selection']['path'],cid,row['patient_id'],base)
    train=combine_cached_features([cached[cid] for cid in F])
    panels=[]; groups=[]
    for cid in F:
        row=by_case[cid]; path=root/row['count_source']['path']
        if digest(path)!=row['count_source']['sha256']: raise ValueError('F count hash mismatch '+cid)
        panel=read_native_panel(path,cached[cid],symbols,gene_ids,role='fit')
        panels.append(panel); groups.extend([cached[cid].group_id]*len(panel.row_ids)); fit_audit[cid]=panel.audit
    targets=np.concatenate([p.targets for p in panels]); mask=np.concatenate([p.mask for p in panels])
    groups=tuple(groups)
    # Existing measured donor profiles are the molecular source; no new MTX read.
    with np.load(args.kang_profiles,allow_pickle=False) as data:
        source_genes=tuple(data['gene_ids'].tolist()); source=data['raw_profiles'].copy()
        source_donors=tuple(data['donors'].tolist())
    columns=[source_genes.index(g) for g in gene_ids]; source=source[:,:,columns]
    d,transport=forward_program_scale(targets,mask,groups,gene_ids,source[0].mean(0))
    fit_mean=np.asarray(transport['native_means'],dtype=float)
    if not np.isfinite(fit_mean).all(): raise ValueError('F gene-mean comparator requires observed fitting-group means')
    write(args.output/'Fgene_mean.json',dict(gene_ids=gene_ids,values=fit_mean.tolist(),rule='equal-F-reported-group observed gene means'))
    program=fit_contrast_program(source[0],source[1],source_donors,gene_ids,source_donors,
                                 'Kang-saved-profiles:'+digest(args.kang_profiles),units='original_mean_umi')
    program.save(args.output/'source_contrast_program.json')
    contrast=direction(program.mean_contrast*d)
    endpoint=direction(source[1].mean(0)*d)
    controls_native=source[0]*d
    _,singular,right=np.linalg.svd(controls_native-controls_native.mean(0),full_matrices=False)
    pc=direction(right[0]) if singular[0]>0 else np.zeros(len(gene_ids))
    g=len(gene_ids); ident=np.eye(g)
    full=ident+g*np.outer(contrast,contrast)
    matrices={'identity':ident,'diagonal_contrast':np.diag(np.diag(full)),
              'full_contrast':full,'endpoint':ident+g*np.outer(endpoint,endpoint),
              'basal_pc1':ident+g*np.outer(pc,pc)}
    write(args.output/'fit_inputs.json',dict(source_commit=args.source_commit,feature_pins=pins,
        fit_count_audit=fit_audit,panel_symbols=symbols,gene_ids=gene_ids,
        kang_profiles=dict(path=str(args.kang_profiles),sha256=digest(args.kang_profiles),donors=source_donors),
        coordinate_transport=transport,arms=ARMS,fit_cases=F,held_cases=H,
        limits=dict(adam_updates=1500,wall_seconds=180,rss_bytes=2_000_000_000,threads=1),
        interpretation='All cases adaptive development; donor independence/pretraining overlap unknown. MeasuredPBMC program transfer to breast tissue is an assumption, not a validatedJacobian.'))
    np.savez_compressed(args.output/'geometry.npz',scale=d,axis_contrast=contrast,axis_endpoint=endpoint,axis_basal_pc1=pc,
                        **{'metric_'+name:matrix for name,matrix in matrices.items()})
    bank=MolecularBank(np.eye(g)[None],('basal',),gene_ids,gene_ids,'native-positive-identity-head')
    cfg=Config(hidden=8,steps=250,learning_rate=.03,seed=17,ridge=1e-6)
    check(); anchor=fit_measure(train,targets,mask,groups,gene_ids,bank,cfg)
    models={'anchor':anchor.model}; histories={'anchor':anchor.history}
    anchor.model.save(args.output/'anchor.npz'); last_model='anchor'
    write(args.output/'progress.json',dict(phase='anchor_fitted',last_model=last_model))
    check()
    for name,matrix in matrices.items():
        check()
        metric=np.broadcast_to(matrix,(len(targets),g,g))
        fitted=fit_metric_native(train,targets,mask,groups,gene_ids,anchor.model,metric,cfg)
        fitted.model.save(args.output/(name+'.npz'))
        models[name]=fitted.model; histories[name]=fitted.history; last_model=name
        write(args.output/'progress.json',dict(phase='continuation_fitted',last_model=last_model,completed_arms=list(models)))
        check()
    # Complete ALL28 logical held predictions (six models plus one constant)
    # before ANY held count-value read; the mean comparator adds no fitting.
    sealed_files={}
    for cid in H:
        check(); predictions={name:model.predict(cached[cid].features) for name,model in models.items()}
        predictions['Fgene_mean']=np.broadcast_to(fit_mean,(len(cached[cid].spot_ids),g)).copy()
        if any(p.shape!=(len(cached[cid].spot_ids),g) or not np.isfinite(p).all() for p in predictions.values()):
            raise ValueError('Invalid prediction before seal')
        path=args.output/(cid+'_predictions.npz')
        np.savez_compressed(path,**predictions,row_ids=np.array(cached[cid].features.row_ids),gene_ids=np.array(gene_ids))
        sealed_files[cid]=dict(path=str(path.resolve()),sha256=digest(path))
    check(); seal=args.output/'prediction_seal.json'
    write(seal,dict(status='PREDICTIONS_SEALED',case_ids=H,arms=ARMS,files=sealed_files,
                    source_commit=args.source_commit,elapsed_seconds=time.monotonic()-started))
    scores={name:[] for name in ARMS}; projected={name:[] for name in ARMS}; held_audit={}
    for cid in H:
        check(); row=by_case[cid]; path=root/row['count_source']['path']
        if digest(path)!=row['count_source']['sha256']: raise ValueError('H count hash mismatch '+cid)
        truth=read_native_panel(path,cached[cid],symbols,gene_ids,role='score',prediction_seal=seal)
        held_audit[cid]=truth.audit
        np.savez_compressed(args.output/(cid+'_truth.npz'),targets=truth.targets,mask=truth.mask,row_ids=np.array(truth.row_ids),gene_ids=np.array(gene_ids))
        with np.load(sealed_files[cid]['path'],allow_pickle=False) as saved:
            for name in ARMS:
                err=saved[name][truth.mask]-truth.targets[truth.mask]
                scores[name].append(float(np.mean(err*err)))
                complete=truth.mask.all(axis=1)
                secondary=None
                if np.any(contrast) and complete.any():
                    residual=saved[name][complete]-truth.targets[complete]
                    secondary=float(np.mean((residual@contrast)**2))
                projected[name].append(secondary)
    result=dict(status='COMPLETE',source_commit=args.source_commit,elapsed_seconds=time.monotonic()-started,
                cases=H,reported_groups=[cached[c].group_id for c in H],arms=ARMS,
                native_group_mse=scores,equal_group_native_mse={n:float(np.mean(v)) for n,v in scores.items()},
                program_projected_error=projected,held_count_audit=held_audit,fit_histories=histories,
                configuration=vars(cfg),work=dict(anchor_steps=250,continuation_steps=1250,total_adam_steps=1500,encoder_forwards=0),
                prediction_seal=dict(path=str(seal),sha256=digest(seal)),
                interpretation='Primary actual native count MSE on four adaptive reported H groups. Program projection is secondary geometry, not measured stimulated truth. Allarms/cases retained; no hyperparameter or gene rescue.')
    write(args.output/'result.json',result)
    print(json.dumps(dict(status='COMPLETE',equal_group_native_mse=result['equal_group_native_mse'],elapsed_seconds=result['elapsed_seconds']),indent=2))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--intake',type=Path,required=True); parser.add_argument('--kang-profiles',type=Path,required=True)
    parser.add_argument('--source-commit',required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    status=args.output/'status.json'
    if status.exists(): raise FileExistsError('Use fresh retained output directory')
    write(status,dict(status='STARTED'))
    try:
        execute(args); write(status,dict(status='COMPLETE'))
    except Exception as error:
        write(status,dict(status='DEADLINE' if isinstance(error,TimeoutError) else 'ERROR',error_type=type(error).__name__,message=str(error)))
        (args.output/'error.txt').write_text(traceback.format_exc(),encoding='utf8'); raise


if __name__=='__main__': main()
