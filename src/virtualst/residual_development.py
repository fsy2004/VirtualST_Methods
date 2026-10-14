"""One fixed frozen-base explicit/local-Fisher/implicit residual comparison."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import time
import traceback

import numpy as np
import psutil
import torch

from .cohort import freeze_panel, load_cached_image
from .data import persist_prediction
from .development import (ASSAY, SUPPORT, ROOT, GlobalBudgetExceeded, digest,
                          write_json, save_model, load_model, count_metrics,
                          prediction_barrier, _counts)
from .model import CountQueryEstimator, Prediction
from .observation import native_count_score

ARMS=('residual_explicit','residual_tangent','residual_state')


def verify_pins(root, pins):
    for item in pins:
        target=(Path(root)/item['path']).resolve()
        if not target.is_relative_to(Path(root).resolve()):
            raise ValueError('source path escapes repository')
        if target.stat().st_size != item['bytes'] or digest(target) != item['sha256']:
            raise ValueError('frozen input/source identity differs: '+item['path'])


def verify_shared_base(model, base):
    """Frozen model values, including all scaler/prior buffers, remain exact."""
    current=model.state_dict()
    for name,value in base.state_dict().items():
        if name != '_extra_state' and (name not in current or not torch.equal(value,current[name])):
            raise ValueError('frozen base changed: '+name)
    if model.scaler.fit_groups != base.scaler.fit_groups:
        raise ValueError('frozen scaler ancestry changed')
    for name,p in model.named_parameters():
        if p.requires_grad and not name.startswith(('residual_drive.','edge_logit','skew_raw')):
            raise ValueError('undeclared trainable base parameter: '+name)


@torch.no_grad()
def compare_base_field(prediction, path, expected_sha256):
    if digest(path) != expected_sha256:
        raise ValueError('old base field identity differs')
    with np.load(path,allow_pickle=False) as prior:
        if (tuple(prior['support_ids'].tolist()) != prediction.support_ids
                or tuple(prior['gene_ids'].tolist()) != prediction.gene_ids):
            raise ValueError('inherited base field order differs')
        reference=torch.from_numpy(prior['mean'].copy())
    if not torch.allclose(prediction.mean,reference,rtol=1e-12,atol=1e-12):
        raise ValueError('inherited base predictions changed')
    return float((prediction.mean-reference).abs().max())


@torch.no_grad()
def mechanism_diagnostics(prediction, base_prediction, model):
    """Image/model-only amplitudes, not additional outcome endpoints."""
    q=model.descriptors
    q=q+model.adapter_bound*torch.tanh(q@model.gene_adapter)
    qa=q[model.anchor_index]
    # The frozen nonlinear base has the identical readout loading and offsets.
    eta0=base_prediction.log_mean[:,model.anchor_index]
    rates=eta0.exp()*model.alpha
    blocks=torch.einsum('ng,gk,gl->nkl',rates,qa,qa)
    eig=torch.linalg.eigvalsh(blocks)/model.mu
    delta=prediction.state-base_prediction.state
    change=delta@qa.T
    moment=(rates*change.expm1())@qa
    nonlinear=(rates*(change.expm1()-change))@qa
    denominator=float((model.mu*delta).norm())
    return dict(correction_state_norm=float(delta.norm()),
        base_anchor_curvature_over_mu_min=float(eig.min()),
        base_anchor_curvature_over_mu_max=float(eig.max()),
        base_anchor_curvature_over_mu_mean_trace=float(eig.sum(1).mean()),
        base_anchor_curvature_over_mu_mean_trace_per_coordinate=float(eig.sum(1).mean()/qa.shape[1]),
        max_abs_anchor_log_correction=float(change.abs().max()),
        moment_to_mu_correction_norm=None if denominator==0 else float(moment.norm())/denominator,
        nonlinear_remainder_to_mu_correction_norm=None if denominator==0 else float(nonlinear.norm())/denominator,
        mean_field_relative_l2_to_base=float((prediction.mean-base_prediction.mean).norm()/base_prediction.mean.norm()))


def _residual_from_base(base, family):
    spec=base.configuration()
    kwargs={key:spec[key] for key in ('assay','support','prior_source','prior_fit_groups',
        'mu','adapter_bound','spatial_bound','skew_bound','context_bound','hidden_width')}
    model=CountQueryEstimator(spec['feature_width'],base.gene_ids,base.descriptors,
        base.anchor_genes,family=family,options=base.options,**kwargs)
    model.anchor_to_direct(base)
    names=model.configure_residual_training()
    verify_shared_base(model,base)
    return model,names


def run(config, *, root=ROOT):
    root=Path(root).resolve()
    if tuple(config['arms']) != ARMS or config['seed'] != 20261014:
        raise ValueError('fixed residual arm/seed schedule differs')
    output=(root/config['output']).resolve()
    if not output.is_relative_to(root/'work/residual_development_20261014'):
        raise ValueError('residual output outside declared ignored area')
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    start=time.perf_counter()
    process=psutil.Process()
    peak_rss=0
    peak_output=0

    def guard(arm_start=None, *, files=False):
        nonlocal peak_rss,peak_output
        peak_rss=max(peak_rss,process.memory_info().rss)
        if peak_rss>config['rss_bytes'] or time.perf_counter()-start>config['total_seconds']:
            raise GlobalBudgetExceeded('residual invocation memory/wall limit')
        if files:
            peak_output=max(peak_output,sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
            if peak_output>config['output_bytes']:
                raise GlobalBudgetExceeded('residual invocation output limit')
        if arm_start is not None and time.perf_counter()-arm_start>config['arm_seconds']:
            raise TimeoutError('residual arm wall limit')

    record=dict(schema='virtualst.residual_development_attempt.v1',status='STARTED',
                config=config,training=[],predictions=[],held_truth_opened=False)
    write_json(output/'started.json',record)
    try:
        verify_pins(root,config['code_pins']+config['test_pins']+
            [config['protocol'],config['contract'],config['parent_config'],
             config['base_checkpoint'],config['parent_panel'],config['parent_result'],config['parent_prior']])
        contract=json.loads((root/config['contract']['path']).read_text(encoding='utf-8'))
        inventory={x['section']:x for x in contract['observed_inventory']}
        fit_ids,eval_ids=tuple(config['fit_sections']),tuple(config['eval_sections'])
        if len(set(fit_ids+eval_ids)) != len(fit_ids+eval_ids):
            raise ValueError('duplicate or overlapping case roles')
        fit_groups={inventory[s]['source_group'] for s in fit_ids}
        if fit_groups & {inventory[s]['source_group'] for s in eval_ids}:
            raise ValueError('source groups overlap')
        panel=json.loads((root/config['parent_panel']['path']).read_text(encoding='utf-8'))
        genes=freeze_panel([inventory[s] for s in fit_ids],root,cap=config['genes'],seed=config['seed'])
        if (tuple(panel['gene_ids'])!=genes or len(genes)!=config['genes']
                or tuple(panel['fit_sections'])!=fit_ids):
            raise ValueError('fixed fitting-header panel differs')
        anchors=tuple(panel['anchor_genes'])
        write_json(output/'panel_before_counts.json',dict(gene_ids=genes,anchor_genes=anchors,
            fit_sections=fit_ids,eval_sections=eval_ids,fit_source_groups=sorted(fit_groups),
            inherited_panel_sha256=config['parent_panel']['sha256']))
        base_path=root/config['base_checkpoint']['path']
        base=load_model(base_path,expected_sha256=config['base_checkpoint']['sha256'])
        if (base.family!='direct_mlp' or base.gene_ids!=genes or base.anchor_genes!=anchors
                or len(anchors)!=config['anchors'] or base.descriptors.shape[1]!=config['coordinates']
                or set(base.scaler.fit_groups)!=fit_groups or not set(base.prior_fit_groups)<=fit_groups
                or base.assay!=ASSAY or base.support!=SUPPORT):
            raise ValueError('base observation/panel/ancestry differs')
        base.requires_grad_(False)
        shutil.copyfile(base_path,output/'base_model.npz')
        images={}
        for s in fit_ids+eval_ids:
            images[s]=load_cached_image(inventory[s],root,assay=ASSAY,support=SUPPORT)
            guard()
        write_json(output/'image_intake.json',[dict(section=s,source_group=images[s].source_group,
            nodes=len(images[s].support_ids),edges=len(images[s].edges),
            ancestry=json.loads(images[s].feature_source)) for s in fit_ids+eval_ids])
        base_predictions={s:base.predict(images[s]) for s in fit_ids+eval_ids}
        entries=[]
        old_fields={x['case']:x for x in config['base_fields']}
        base_agreement={}
        for s in eval_ids:
            previous=old_fields[s]
            base_agreement[s]=compare_base_field(base_predictions[s],root/previous['path'],previous['sha256'])
            path=output/('base_'+s+'.npz')
            persist_prediction(base_predictions[s],path,model_id=config['base_checkpoint']['sha256'])
            entries.append(dict(arm='base',case=s,path=path.name,sha256=digest(path),
                                model_id=config['base_checkpoint']['sha256']))
        with np.load(root/config['parent_prior']['path'],allow_pickle=False) as prior:
            baseline=torch.from_numpy(prior['baseline'].copy())
        if baseline.shape!=(len(genes),) or not torch.isfinite(baseline).all() or torch.any(baseline<=0):
            raise ValueError('inherited constant baseline invalid')
        for s in eval_ids:
            image=images[s]
            eta=baseline.log().expand(len(image.support_ids),-1)
            constant=Prediction(s,image.support_ids,genes,eta,
                torch.zeros_like(base_predictions[s].state),dict(converged=True,training_only_constant=True))
            path=output/('constant_'+s+'.npz')
            model_id='constant:'+config['parent_prior']['sha256']
            persist_prediction(constant,path,model_id=model_id)
            entries.append(dict(arm='constant',case=s,path=path.name,sha256=digest(path),model_id=model_id))
        write_json(output/'base_intake.json',dict(base_sha256=config['base_checkpoint']['sha256'],
            base_prediction_max_absolute_difference=base_agreement,
            historical_base_fit_seconds=config['historical_base_fit_seconds'],
            adaptive_base_selection=True,base_refitted=False))
        guard(files=True)
        # Only fitting-role numeric counts are now opened for residual optimization.
        training=[(images[s],_counts(inventory[s],images[s],genes,root)) for s in fit_ids]
        group_sections=Counter(image.source_group for image,_ in training)
        unavailable={}
        for family in ARMS:
            arm_start=time.perf_counter()
            arm=dict(arm=family,status='STARTED',steps=0,history=[])
            record['training'].append(arm)
            try:
                torch.manual_seed(config['seed'])
                model,names=_residual_from_base(base,family)
                arm.update(configuration=model.configuration(),trainable_names=names)
                parameters=[p for p in model.parameters() if p.requires_grad]
                optimizer=torch.optim.AdamW(parameters,lr=config['learning_rate'],weight_decay=config['weight_decay'])
                for step in range(config['steps']):
                    guard(arm_start)
                    optimizer.zero_grad()
                    losses=[]
                    diagnostics=[]
                    for image,observed in training:
                        prediction=model(image)
                        losses.append(native_count_score(prediction.log_mean,observed)/
                            (len(group_sections)*group_sections[image.source_group]))
                        diagnostics.append(prediction.diagnostics['solver'])
                        guard(arm_start)
                    loss=sum(losses)
                    loss.backward()
                    gradient=float(torch.nn.utils.clip_grad_norm_(parameters,config['gradient_clip'],error_if_nonfinite=True))
                    optimizer.step()
                    arm['steps']=step+1
                    arm['history'].append(dict(step=step+1,loss=float(loss.detach()),gradient_norm=gradient,
                        maximum_root_residual=max((d['residual'] for d in diagnostics if 'residual' in d),default=None),
                        correction_norm_mean=sum(d.get('correction_state_norm',0.) for d in diagnostics)/len(diagnostics),
                        forward_krylov_matvecs=sum(h['linear']['matvecs'] for d in diagnostics for h in d.get('history',[])),
                        adjoint_krylov_matvecs=sum(d.get('adjoint',{}).get('matvecs',0) for d in diagnostics)))
                    if (step+1)%10==0:
                        print(json.dumps(dict(arm=family,step=step+1,loss=float(loss.detach()),seconds=round(time.perf_counter()-arm_start,2))),flush=True)
                verify_shared_base(model,base)
                arm['fit_seconds']=time.perf_counter()-arm_start
                arm['historical_base_plus_residual_fit_seconds']=arm['fit_seconds']+config['historical_base_fit_seconds']
                path=output/(family+'_model.npz')
                model_id=save_model(model,path)
                restored=load_model(path,expected_sha256=model_id)
                restored_names=restored.configure_residual_training()
                if tuple(restored_names)!=tuple(names):raise ValueError('restored training scope differs')
                verify_shared_base(restored,base)
                arm_entries=[]
                predict_start=time.perf_counter()
                arm_diagnostics=[]
                for s in eval_ids:
                    guard(arm_start)
                    prediction=restored.predict(images[s])
                    details=mechanism_diagnostics(prediction,base_predictions[s],restored)
                    arm_diagnostics.append(dict(case=s,**details))
                    path=output/(family+'_'+s+'.npz')
                    persist_prediction(prediction,path,model_id=model_id,
                        metadata=dict(assay=ASSAY,support=SUPPORT,mechanism=details,base_sha256=config['base_checkpoint']['sha256']))
                    arm_entries.append(dict(arm=family,case=s,path=path.name,sha256=digest(path),model_id=model_id))
                    guard(arm_start,files=True)
                entries.extend(arm_entries)
                arm.update(status='COMPLETE',model_sha256=model_id,prediction_seconds=time.perf_counter()-predict_start,
                    base_unchanged=True,mechanism_diagnostics=arm_diagnostics)
            except Exception as exc:
                if isinstance(exc,GlobalBudgetExceeded):raise
                arm.update(status='FAILED',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc(),
                           elapsed_seconds=time.perf_counter()-arm_start)
                unavailable[family]=arm['error']
            write_json(output/(family+'_attempt.json'),arm)
            guard(files=True)
        prediction_barrier(entries,(*ARMS,'base','constant'),eval_ids,output,unavailable)
        record['predictions']=entries
        write_json(output/'prediction_barrier.json',dict(status='ALL_PLANNED_AVAILABLE_FIELDS_PERSISTED',
            entries=entries,unavailable=unavailable,held_truth_opened=False))
        guard(files=True)
        record['held_truth_opened']=True
        evaluation={s:_counts(inventory[s],images[s],genes,root) for s in eval_ids}
        metrics=[]
        for item in entries:
            guard()
            with np.load(output/item['path'],allow_pickle=False) as saved:
                if tuple(saved['support_ids'].tolist())!=images[item['case']].support_ids or tuple(saved['gene_ids'].tolist())!=genes:
                    raise ValueError('persisted native/query order differs')
                metadata=json.loads(str(saved['metadata_json']))
                if metadata['case_id']!=item['case'] or metadata['model_id']!=item['model_id']:
                    raise ValueError('persisted model/case identity differs')
                mean=torch.from_numpy(saved['mean'].copy())
            metrics.append(dict(arm=item['arm'],**count_metrics(mean,evaluation[item['case']],images[item['case']])))
        averages={}
        for family in (*ARMS,'base','constant'):
            rows=[x for x in metrics if x['arm']==family]
            if rows:
                averages[family]={k:sum(x[k] for x in rows)/len(rows)
                    for k in ('poisson_deviance','count_mse','graph_difference_mse')}
        guard(files=True)
        record.update(status='COMPLETE' if not unavailable else 'COMPLETE_WITH_FAILED_ARMS',
            unavailable=unavailable,metrics=metrics,source_group_means=averages,
            elapsed_seconds=time.perf_counter()-start,peak_rss_bytes=peak_rss,output_bytes_before_final_record=peak_output,
            interpretation='One adaptive common-base residual comparison;no confirmation/population significance;no outcome-driven retry')
        write_json(output/'result.json',record)
        print(json.dumps(dict(status=record['status'],means=averages,elapsed_seconds=record['elapsed_seconds'],output=str(output))),flush=True)
        return record
    except Exception as exc:
        record.update(status='FAILED',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc(),
            elapsed_seconds=time.perf_counter()-start,peak_rss_bytes=peak_rss)
        write_json(output/'result.json',record)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    run(json.loads(Path(args.config).read_text(encoding='utf-8')))
