"""Saved-profile donor-held rank-one geometry; oracle projections are not forecasts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from virtualst.molecular_bank_io import fit_contrast_program

ARMS=('contrast_mean','equal_genes','basal_mean','basal_pc1','stimulated_mean')


def unit(vector):
    norm=float(np.linalg.norm(vector))
    return vector/norm if norm>0 else np.zeros_like(vector)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--profiles',type=Path,required=True); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'result.json').exists(): raise FileExistsError('Use a fresh retained output directory')
    payload=args.profiles.read_bytes()
    source_id='saved-Kang-profile-sha256:'+hashlib.sha256(payload).hexdigest()
    with np.load(args.profiles,allow_pickle=False) as data:
        profiles=data['raw_profiles'].copy(); masks=data['fold_masks'].copy()
        donors=tuple(data['donors'].tolist()); genes=tuple(data['gene_ids'].tolist())
    if len(donors)!=8 or profiles.shape!=(2,8,16) or masks.shape!=(8,16):
        raise ValueError('Expected exact first-pilot eight-donor/sixteen-gene saved scope')
    projections=np.full((5,8,16),np.nan); directions=np.full_like(projections,np.nan)
    held_contrasts=np.full((8,16),np.nan); captured=np.full((5,8),np.nan)
    residual_mse=np.full((5,8),np.nan); folds=[]
    for held_i,held in enumerate(donors):
        panel=masks[held_i].astype(bool); panel_genes=tuple(np.array(genes)[panel])
        fit_idx=[i for i in range(8) if i!=held_i]; fit_groups=tuple(donors[i] for i in fit_idx)
        control=profiles[0][:,panel]; stimulated=profiles[1][:,panel]
        program=fit_contrast_program(control,stimulated,donors,panel_genes,fit_groups,
                                     source_id,units='original_mean_umi')
        program.save(args.output/f'program_{held}.json')
        centered=control[fit_idx]-control[fit_idx].mean(0)
        _,singular,right=np.linalg.svd(centered,full_matrices=False)
        pc=right[0] if singular[0]>0 else np.zeros(len(panel_genes))
        axes=(program.direction,unit(np.ones(len(panel_genes))),unit(control[fit_idx].mean(0)),
              unit(pc),unit(stimulated[fit_idx].mean(0)))
        delta=stimulated[held_i]-control[held_i]
        held_contrasts[held_i,panel]=delta
        energy=float(delta@delta); scores={}
        for arm_i,(arm,axis) in enumerate(zip(ARMS,axes)):
            # Held response enters this scalar ONLY to assess geometric span.
            # It is forbidden as a deployable predicted response amplitude.
            projection=program.project(delta) if arm=='contrast_mean' else float(delta@axis)*axis
            directions[arm_i,held_i,panel]=axis
            projections[arm_i,held_i,panel]=projection
            residual_mse[arm_i,held_i]=np.mean((delta-projection)**2)
            fraction=float(projection@projection)/energy if energy>0 else None
            if fraction is not None: captured[arm_i,held_i]=fraction
            scores[arm]=dict(captured_energy_fraction=fraction,
                             normalized_shape_residual=None if energy==0 else float(np.sum((delta-projection)**2)/energy),
                             raw_contrast_residual_mse=float(residual_mse[arm_i,held_i]),
                             axis_nonzero=bool(np.linalg.norm(axis)>0),
                             oracle_amplitude=float(delta@axis))
        folds.append(dict(held_donor=held,fit_donors=fit_groups,genes=panel_genes,
                          gene_count=len(panel_genes),held_contrast_energy=energy,
                          program_identifiable=program.identifiable_direction,
                          metric_trace=float(np.trace(program.metric(kappa=1.))),scores=scores))
    aggregates={}
    for i,arm in enumerate(ARMS):
        valid=np.isfinite(captured[i])
        aggregates[arm]=dict(equal_donor_captured_energy=None if not valid.any() else float(captured[i,valid].mean()),
                             defined_energy_donors=int(valid.sum()),
                             equal_donor_raw_contrast_residual_mse=float(residual_mse[i].mean()))
    report=dict(status='COMPLETE',scope='Adaptive saved-profile molecular program geometry, not forecast MSE or H benefit',
                source=dict(path=str(args.profiles),bytes=len(payload),sha256=source_id.split(':')[-1]),
                predeclared=dict(donors=donors,rank=1,kappa=1.,metric='I+G*u*uT',arms=ARMS,
                                 panel_policy='Exact original first-pilot fold masks, including fifteen-gene fold',
                                 inference_unit='donor; equal donor averages',new_count_reads=0,new_neural_fits=0),
                folds=folds,aggregates=aggregates,
                interpretation='Held contrast supplies oracle projection amplitude only for span quality. Similarity to stimulated-mean axis can explain a contrast-program score; all five axes remain reported. This does not validate donor response prediction, causal Jacobians, or VirtualST accuracy.')
    np.savez_compressed(args.output/'geometry.npz',directions=directions,oracle_projections=projections,
                        held_contrasts=held_contrasts,captured_energy=captured,raw_contrast_residual_mse=residual_mse,
                        fold_masks=masks,donors=np.array(donors),gene_ids=np.array(genes),arms=np.array(ARMS))
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='COMPLETE',aggregates=aggregates),indent=2))


if __name__=='__main__': main()
