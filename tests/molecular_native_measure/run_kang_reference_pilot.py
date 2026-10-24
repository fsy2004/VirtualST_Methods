"""Locked RNA-input Kang donor-response pilot; no H inference or tuning search."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import traceback
import numpy as np
import pandas as pd
from virtualst.molecular_bank_io import (
    read_10x_mtx, concatenate_counts, fit_reference_scale, build_reference_bank,
)

SYMBOLS=('ISG15','IFIT1','IFIT2','IFIT3','IFI6','MX1','MX2','OAS1','OAS2','OAS3','STAT1','IRF7','IFITM1','IFITM3','RSAD2','USP18')
DONORS=('101','1015','1016','1039','107','1244','1256','1488')
LINEAGE='CD14+ Monocytes'
ARMS=('training_mean','mean_delta','identity','diagonal_ridge','full_ridge')


def pin(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    return dict(path=str(path),bytes=path.stat().st_size,sha256=digest.hexdigest())


def execute(data,output):
    names=('GSM2560248_2.1.mtx.gz','GSM2560249_2.2.mtx.gz','GSM2560248_barcodes.tsv.gz',
           'GSM2560249_barcodes.tsv.gz','GSE96583_batch2.genes.tsv.gz',
           'GSE96583_batch2.total.tsne.df.tsv.gz','declared_stim_barcode_map.tsv','annotation_identity.json')
    source_pins={name:pin(data/name) for name in names}
    genes=pd.read_csv(data/names[4],sep='\t',header=None,dtype=str)
    mapping=[]
    for symbol in SYMBOLS:
        ids=genes.loc[genes[1]==symbol,0].tolist()
        if len(ids)!=1: raise ValueError('Predeclared symbol is absent/ambiguous: '+symbol)
        mapping.append(ids[0])
    gene_ids=tuple(mapping)
    identity=json.loads((data/'annotation_identity.json').read_text(encoding='utf-8'))
    if source_pins['declared_stim_barcode_map.tsv']['sha256']!=identity['map_sha256']:
        raise ValueError('Declared annotation-map content identity mismatch')
    map_table=pd.read_csv(data/'declared_stim_barcode_map.tsv',sep='\t',dtype=str)
    if map_table['raw_barcode'].duplicated().any() or not (map_table['condition']=='stim').all():
        raise ValueError('Declared mapping schema/condition')
    barcode_map=dict(zip(map_table['raw_barcode'],map_table['annotation_barcode']))
    tables=[]; intake=[]
    for condition,mtx,barcodes in [('ctrl',names[0],names[2]),('stim',names[1],names[3])]:
        options=dict(source_id='GSE96583:batch2:measured',condition_label=condition,barcode_column='barcode',
                     group_column='ind',state_column='cell',annotation_condition_column='stim',
                     annotation_index_is_barcode=True,annotation_filters={'cell':LINEAGE,'multiplets':'singlet'},
                     gene_ids=gene_ids,max_dense_entries=1_000_000)
        if condition=='stim': options.update(barcode_map=barcode_map,barcode_map_id=identity['mapping_id'])
        table=read_10x_mtx(data/mtx,data/names[4],data/barcodes,data/names[5],**options)
        tables.append(table)
        intake.append(dict(condition=condition,selected_cells=len(table.row_ids),matrix_location=table.matrix_location,
                           donor_counts={d:table.groups.count(d) for d in DONORS},full_matrix_audit=table.intake_audit))
    counts=concatenate_counts(tables)
    if set(counts.groups)!=set(DONORS): raise ValueError('Unexpected donor set; no post-outcome donor rescue')
    coverage={d:{c:sum(g==d and q==c for g,q in zip(counts.groups,counts.conditions)) for c in ('ctrl','stim')} for d in DONORS}
    (output/'intake_audit.json').write_text(json.dumps(dict(source_pins=source_pins,annotation_mapping=identity,
        panel=dict(symbols=SYMBOLS,stable_gene_ids=gene_ids),intake=intake,coverage=coverage),indent=2)+'\n',encoding='utf8')
    if any(n<20 for d in coverage.values() for n in d.values()): raise ValueError('Locked donor coverage threshold failed')
    raw=np.stack([[counts.values[np.array([g==d and c==q for g,c in zip(counts.groups,counts.conditions)])].mean(0)
                   for d in DONORS] for q in ('ctrl','stim')])
    predictions=np.full((len(ARMS),8,16),np.nan); scores=np.full((len(ARMS),8),np.nan)
    masks=np.zeros((8,16),bool); folds=[]
    for held_i,held in enumerate(DONORS):
        fit_idx=[i for i in range(8) if i!=held_i]; fit_groups=tuple(DONORS[i] for i in fit_idx)
        eligible=raw[0,fit_idx].mean(0)>0
        if eligible.sum()<8: raise ValueError('F-control-positive eligible panel below8: '+held)
        masks[held_i]=eligible
        subset=dataclasses.replace(counts,values=counts.values[:,eligible],gene_ids=tuple(np.array(gene_ids)[eligible]))
        scale=fit_reference_scale(subset,fit_groups,'ctrl',target_total=1e4)
        bank=build_reference_bank(subset,scale,DONORS,(LINEAGE,),('ctrl','stim'))
        x=bank.bank.values[0,fit_idx]; y=bank.bank.values[1,fit_idx]
        test=bank.bank.values[0,held_i]
        xm=x.mean(0); ym=y.mean(0); xs=x.std(0); xs=np.where(xs>0,xs,1.)
        z=(x-xm)/xs; ztest=(test-xm)/xs; centered=y-ym
        # Locked source objective: ||Yc-ZB||_F²/(2*nF)+lambda*||B||_F²/2.
        ridge_penalty=len(fit_idx)*1.
        full=np.linalg.solve(z.T@z+ridge_penalty*np.eye(len(xm)),z.T@centered)
        diag=np.sum(z*centered,axis=0)/(np.sum(z*z,axis=0)+ridge_penalty)
        candidates=[ym,test+(y-x).mean(0),test,ym+ztest*diag,ym+ztest@full]
        details={}
        for arm_i,(arm,pred) in enumerate(zip(ARMS,candidates)):
            raw_prediction=np.maximum(pred,0.)/scale.factor
            predictions[arm_i,held_i,eligible]=raw_prediction
            scores[arm_i,held_i]=np.mean((raw_prediction-raw[1,held_i,eligible])**2)
            details[arm]=dict(mse_original_mean_umi=float(scores[arm_i,held_i]),clipped_genes=int((pred<0).sum()))
        folds.append(dict(held_donor=held,fit_donors=fit_groups,genes=list(np.array(gene_ids)[eligible]),
                          excluded_genes=list(np.array(gene_ids)[~eligible]),scale_factor=scale.factor,
                          fit_control_panel_totals=scale.control_totals,cells=coverage[held],scores=details))
    report=dict(status='COMPLETE',scope='Measured RNA-input donor/lineage response pilot; not H-only or VirtualST efficacy',
                source_pins=source_pins,annotation_mapping=identity,intake=intake,coverage=coverage,
                panel=dict(symbols=SYMBOLS,stable_gene_ids=gene_ids),
                protocol=dict(lineage=LINEAGE,quality='singlet',donors=DONORS,minimum_cells_per_condition=20,
                              lambda_ridge=1.,objective='sum of squared response residuals/(2*nF) + lambda*sum(coefficients²)/2; donor-average, gene sum',
                              score_units='original mean UMI per selected cell; undo F common scale',controls=ARMS),
                folds=folds,equal_donor_mse={arm:float(scores[i].mean()) for i,arm in enumerate(ARMS)},
                interpretation='Every donor and control retained. Eight donor means are inference units; cells estimate means. This adaptive first source pilot cannot establish tissue transport, capture calibration, or causal regulatory Jacobians.')
    np.savez_compressed(output/'profiles_predictions.npz',raw_profiles=raw,predictions=predictions,
                        fold_masks=masks,donor_mse=scores,donors=np.array(DONORS),gene_ids=np.array(gene_ids),arms=np.array(ARMS))
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='COMPLETE',equal_donor_mse=report['equal_donor_mse'],output=str(output)),indent=2))


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--data-root',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    status=args.output/'status.json'
    if status.exists(): raise FileExistsError('Use fresh output directory; prior run retained')
    status.write_text(json.dumps({'status':'STARTED'})+'\n')
    try:
        execute(args.data_root,args.output)
        status.write_text(json.dumps({'status':'COMPLETE'})+'\n')
    except Exception as error:
        status.write_text(json.dumps({'status':'ERROR','type':type(error).__name__,'message':str(error)})+'\n')
        (args.output/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise


if __name__=='__main__': main()
