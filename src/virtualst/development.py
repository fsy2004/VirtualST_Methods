"""One finite native-count development run; no experiment/tuning framework."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import traceback
import zipfile

import numpy as np
import psutil
import torch

from .cohort import load_cached_image, freeze_panel
from .data import load_her2st_counts, persist_prediction
from .model import CountQueryEstimator, Prediction, fit_count_prior
from .observation import native_count_score
from .solver import SolverOptions


ROOT = Path(__file__).resolve().parents[2]
ASSAY = 'HER2ST original array; author-retained UMI catalogue'
SUPPORT = 'author selected native capture locations'
ARMS = ('direct', 'direct_mlp', 'monotone', 'state')


class GlobalBudgetExceeded(TimeoutError):
    """Abort the invocation, rather than classifying one model as unavailable."""


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def save_model(model, path):
    arrays = {}
    extra = None
    for name, tensor in model.state_dict().items():
        if name == '_extra_state':
            extra = tensor
        else:
            arrays[name] = tensor.detach().cpu().numpy()
    arrays['configuration_json'] = np.asarray(json.dumps(model.configuration(), sort_keys=True))
    arrays['extra_state_json'] = np.asarray(json.dumps(extra, sort_keys=True))
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return digest(path)


def load_model(path, *, expected_sha256):
    """Read an own-run no-pickle fitted artifact, verifying its recorded identity."""
    path = Path(path)
    if path.stat().st_size > 32*1024*1024 or digest(path) != expected_sha256:
        raise ValueError('fitted model identity/byte limit differs')
    with zipfile.ZipFile(path) as archive:
        if sum(x.file_size for x in archive.infolist()) > 32*1024*1024:
            raise ValueError('fitted model uncompressed byte limit')
    with np.load(path, allow_pickle=False) as saved:
        spec = json.loads(str(saved['configuration_json']))
        extra = json.loads(str(saved['extra_state_json']))
        q = torch.from_numpy(saved['descriptors'].copy())
        kwargs = {key:spec[key] for key in ('assay','support','prior_source','prior_fit_groups',
            'family','mu','adapter_bound','spatial_bound','skew_bound','context_bound','hidden_width')}
        kwargs['options'] = SolverOptions(**spec['solver_options'])
        model = CountQueryEstimator(spec['feature_width'], tuple(spec['gene_ids']), q,
                                    tuple(spec['anchor_genes']), **kwargs)
        state = {key:torch.from_numpy(saved[key].copy()) for key in saved.files
                 if key not in ('configuration_json', 'extra_state_json')}
        state['_extra_state'] = extra
        model.load_state_dict(state)
    return model


def count_metrics(mean, observation, image):
    """Same native observed mask for every arm; source-group scores are outer units."""
    if mean.shape != observation.counts.shape or not torch.isfinite(mean).all() or torch.any(mean <= 0):
        raise ValueError('finite positive native mean field required')
    mask, y = observation.observed, observation.counts
    value, truth = mean[mask], y[mask]
    if truth.numel() == 0:
        raise ValueError('no observed evaluation cells')
    log_y = truth.clamp_min(1).log()
    deviance = 2*(value-truth+truth*(log_y-value.log()))
    result = dict(case_id=image.case_id, source_group=image.source_group,
        observed_cells=int(mask.sum()), native_nodes=len(image.support_ids),
        poisson_deviance=float(deviance.mean()), count_mse=float(((value-truth)**2).mean()))
    i, j = image.edges.unbind(1)
    pairs = mask[i] & mask[j]
    if pairs.any():
        difference = ((mean[i]-mean[j]) - (y[i]-y[j]))[pairs]
        result['graph_difference_mse'] = float((difference**2).mean())
        result['observed_edge_gene_pairs'] = int(pairs.sum())
    else:
        result['graph_difference_mse'] = None
        result['observed_edge_gene_pairs'] = 0
    return result


def prediction_barrier(entries, arms, case_ids, output, unavailable):
    """No evaluator intake until all planned arms have persisted or failed."""
    expected = {(arm, case) for arm in arms if arm not in unavailable for case in case_ids}
    observed = {(x['arm'], x['case']) for x in entries}
    if observed != expected or len(entries) != len(expected):
        raise ValueError('complete planned prediction set absent before evaluation')
    for item in entries:
        path = Path(output)/item['path']
        if not path.is_file() or digest(path) != item['sha256']:
            raise ValueError('persisted prediction identity differs before evaluator intake')


def _counts(record, image, genes, root):
    return load_her2st_counts(Path(root)/record['counts']['path'],
        support_ids=image.support_ids, gene_ids=genes,
        expected_sha256=record['counts']['sha256'], assay=image.assay,
        support=image.support, source=f"HER2ST/{record['section']}; {record['source_group']}")


def run(config, *, root=ROOT):
    root = Path(root).resolve()
    start = time.perf_counter()
    torch.set_num_threads(1)
    if config['seed'] != 20261014 or tuple(config['arms']) != ARMS:
        raise ValueError('this finite invocation uses its frozen seed/arm schedule')
    output = (root/config['output']).resolve()
    if not output.is_relative_to(root/'work/count_development_20261014'):
        raise ValueError('run artifacts must stay in the ignored declared local work area')
    output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    peak_rss = 0
    peak_output = 0

    def guard(arm_start=None, *, check_output=False):
        nonlocal peak_rss, peak_output
        peak_rss = max(peak_rss, process.memory_info().rss)
        if peak_rss > config['rss_bytes'] or time.perf_counter()-start > config['total_seconds']:
            raise GlobalBudgetExceeded('declared invocation memory/wall limit')
        if check_output:
            peak_output=max(peak_output,sum(p.stat().st_size for p in output.rglob('*') if p.is_file()))
            if peak_output > config['output_bytes']:
                raise GlobalBudgetExceeded('declared invocation output-byte limit')
        if arm_start is not None and time.perf_counter()-arm_start > config['arm_seconds']:
            raise TimeoutError('declared per-arm wall limit')

    record = dict(schema='virtualst.count_development_attempt.v1', status='STARTED',
                  config=config, held_truth_opened=False, training=[], predictions=[])
    # Persist a STARTED record even if loading/fit later fails.
    write_json(output/'started.json', record)
    try:
        for item in config['code_pins']:
            if digest(root/item['path']) != item['sha256']:
                raise ValueError('code changed after prospective freeze: '+item['path'])
        contract_path = root/config['contract']['path']
        if digest(contract_path) != config['contract']['sha256']:
            raise ValueError('native source contract changed after freeze')
        contract = json.loads(contract_path.read_text(encoding='utf-8'))
        by_id = {x['section']:x for x in contract['observed_inventory']}
        fit_ids, eval_ids = tuple(config['fit_sections']), tuple(config['eval_sections'])
        if set(fit_ids) & set(eval_ids) or len(set(fit_ids+eval_ids)) != len(fit_ids+eval_ids):
            raise ValueError('case role overlap')
        fit_groups = {by_id[s]['source_group'] for s in fit_ids}
        if fit_groups & {by_id[s]['source_group'] for s in eval_ids}:
            raise ValueError('source-group role overlap')
        genes = freeze_panel([by_id[s] for s in fit_ids], root,
                             cap=config['genes'], seed=config['seed'])
        if len(genes) != config['genes']:
            raise ValueError('fixed panel size unavailable')
        # Hash-selected panel retains lexical order; anchors have their own fixed hash.
        selected_anchors = set(sorted(genes, key=lambda g:sha256(
            (str(config['seed'])+'\0anchor\0'+g).encode()).digest())[:config['anchors']])
        anchors = tuple(g for g in genes if g in selected_anchors)
        write_json(output/'panel_before_counts.json', dict(gene_ids=genes,anchor_genes=anchors,
                   fit_sections=fit_ids,fit_source_groups=sorted(fit_groups),seed=config['seed'],
                   policy='fit-header hash subset with lexical output order; independent anchor hash'))
        images = {}
        for section in fit_ids+eval_ids:
            images[section] = load_cached_image(by_id[section], root, assay=ASSAY, support=SUPPORT)
            guard()
        write_json(output/'image_intake.json', [dict(section=s,source_group=images[s].source_group,
            nodes=len(images[s].support_ids),edges=len(images[s].edges),feature_width=images[s].features.shape[1],
            ancestry=json.loads(images[s].feature_source)) for s in fit_ids+eval_ids])
        training = [(images[s], _counts(by_id[s], images[s], genes, root)) for s in fit_ids]
        group_sections = Counter(image.source_group for image,_ in training)
        prior = fit_count_prior(training, genes, anchors, coordinates=config['coordinates'], ridge=.1)
        with (output/'training_prior.npz').open('xb') as handle:
            np.savez_compressed(handle, **{k:v.numpy() for k,v in prior.items() if isinstance(v,torch.Tensor)})
        write_json(output/'prior_ancestry.json', dict(fit_groups=prior['fit_groups'],construction=prior['construction'],
            gene_ids=genes,anchor_genes=anchors,ridge=prior['ridge'],
            prior_sha256=digest(output/'training_prior.npz'),
            max_initial_curvature_eigenvalue=float(torch.linalg.eigvalsh(prior['initial_curvature']).max()),
            native_observed_cells={x.case_id:int(y.observed.sum()) for x,y in training},
            no_held_counts=True,outer_score='unweighted native count mean score'))
        guard(check_output=True)
        shared_context = None
        entries, unavailable = [], {}
        for family in ARMS:
            arm_start = time.perf_counter()
            arm = dict(arm=family,status='STARTED',steps=0,history=[])
            record['training'].append(arm)
            try:
                torch.manual_seed(config['seed'])
                model = CountQueryEstimator(images[fit_ids[0]].features.shape[1], genes,
                    prior['descriptors'], anchors, assay=ASSAY,support=SUPPORT,
                    prior_source='training_prior.npz:'+digest(output/'training_prior.npz'),
                    prior_fit_groups=prior['fit_groups'],family=family,hidden_width=config['hidden_width'],
                    options=SolverOptions(**config['solver']))
                model.fit_preprocessing([x for x,_ in training])
                with torch.no_grad():
                    model.intercept.copy_(prior['baseline'].log())
                    model.alpha.copy_(prior['alpha'])
                    if shared_context is None:
                        shared_context=model.context_projection.weight.detach().clone()
                    model.context_projection.weight.copy_(shared_context)
                    if family in ('state','monotone'):
                        model.drive_transform.copy_(torch.eye(config['coordinates'],dtype=torch.float64)
                                                    +prior['initial_curvature']/model.mu)
                    if family == 'monotone':
                        model.potential_weights.copy_(prior['potential_weights'])
                arm['configuration']=model.configuration()
                optimizer = torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],
                                              weight_decay=config['weight_decay'])
                for step in range(config['steps']):
                    guard(arm_start)
                    optimizer.zero_grad()
                    losses=[]
                    diagnostics=[]
                    for image, observed in training:
                        prediction=model(image)
                        losses.append(native_count_score(prediction.log_mean,observed)
                                      /(len(group_sections)*group_sections[image.source_group]))
                        diagnostics.append(prediction.diagnostics)
                        guard(arm_start)
                    loss=sum(losses)
                    loss.backward()
                    gradient=float(torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True))
                    optimizer.step()
                    arm['steps']=step+1
                    numerical=[d['solver'] for d in diagnostics if 'residual' in d['solver']]
                    arm['history'].append(dict(step=step+1,loss=float(loss.detach()),gradient_norm=gradient,
                        maximum_root_residual=max((d['residual'] for d in numerical),default=None),
                        forward_krylov_matvecs=sum(h['linear']['matvecs'] for d in numerical for h in d['history']),
                        adjoint_krylov_matvecs=sum(d.get('adjoint',{}).get('matvecs',0) for d in numerical)))
                    if (step+1)%10 == 0:
                        print(json.dumps(dict(arm=family,step=step+1,loss=float(loss.detach()),seconds=round(time.perf_counter()-arm_start,2))),flush=True)
                arm['fit_seconds']=time.perf_counter()-arm_start
                model_path=output/(family+'_model.npz')
                model_id=save_model(model,model_path)
                # Reload own fitted state, so predictions use the persisted model.
                restored=load_model(model_path,expected_sha256=model_id)
                arm_entries=[]
                predict_start=time.perf_counter()
                for section in eval_ids:
                    guard(arm_start)
                    prediction=restored.predict(images[section])
                    path=output/(family+'_'+section+'.npz')
                    persist_prediction(prediction,path,model_id=model_id,
                        metadata=dict(assay=ASSAY,support=SUPPORT,source_group=images[section].source_group))
                    arm_entries.append(dict(arm=family,case=section,path=path.name,
                                            sha256=digest(path),model_id=model_id))
                    guard(arm_start,check_output=True)
                entries.extend(arm_entries)
                arm.update(status='COMPLETE',model_sha256=model_id,
                    prediction_seconds=time.perf_counter()-predict_start)
            except Exception as exc:
                if isinstance(exc,GlobalBudgetExceeded):
                    raise
                arm.update(status='FAILED',error=type(exc).__name__+': '+str(exc),
                           elapsed_seconds=time.perf_counter()-arm_start,traceback=traceback.format_exc())
                unavailable[family]=arm['error']
            write_json(output/(family+'_attempt.json'),arm)
            guard(check_output=True)
        # The training-only constant baseline is part of the complete field barrier.
        for section in eval_ids:
            guard(check_output=True)
            image=images[section]
            eta=prior['baseline'].log().expand(len(image.support_ids),-1)
            prediction=Prediction(section,image.support_ids,genes,eta,
                torch.zeros((len(image.support_ids),config['coordinates']),dtype=torch.float64),
                dict(converged=True,training_only_constant=True))
            path=output/('constant_'+section+'.npz')
            persist_prediction(prediction,path,model_id='constant:'+digest(output/'training_prior.npz'))
            entries.append(dict(arm='constant',case=section,path=path.name,sha256=digest(path),
                                model_id='constant:'+digest(output/'training_prior.npz')))
        prediction_barrier(entries,(*ARMS,'constant'),eval_ids,output,unavailable)
        record['predictions']=entries
        write_json(output/'prediction_barrier.json',dict(status='ALL_PLANNED_AVAILABLE_FIELDS_PERSISTED',
            unavailable=unavailable,entries=entries,held_truth_opened=False))
        guard(check_output=True)
        # First numeric held-out count intake occurs after the preceding barrier.
        record['held_truth_opened']=True
        evaluation={s:_counts(by_id[s],images[s],genes,root) for s in eval_ids}
        metrics=[]
        for item in entries:
            guard()
            with np.load(output/item['path'],allow_pickle=False) as stored:
                if tuple(stored['support_ids'].tolist()) != images[item['case']].support_ids or tuple(stored['gene_ids'].tolist()) != genes:
                    raise ValueError('persisted prediction native/query order differs')
                metadata=json.loads(str(stored['metadata_json']))
                if metadata['model_id'] != item['model_id'] or metadata['case_id'] != item['case']:
                    raise ValueError('persisted model/case identity differs')
                mean=torch.from_numpy(stored['mean'].copy())
            scores=count_metrics(mean,evaluation[item['case']],images[item['case']])
            metrics.append(dict(arm=item['arm'],**scores))
        averages={}
        for family in (*ARMS,'constant'):
            rows=[x for x in metrics if x['arm']==family]
            if rows:
                averages[family]={key:sum(x[key] for x in rows)/len(rows)
                    for key in ('poisson_deviance','count_mse','graph_difference_mse')}
        guard(check_output=True)
        record.update(status='COMPLETE' if not unavailable else 'COMPLETE_WITH_FAILED_ARMS',
            metrics=metrics,source_group_means=averages,unavailable=unavailable,
            elapsed_seconds=time.perf_counter()-start,peak_rss_bytes=peak_rss,
            output_bytes_before_final_record=peak_output,
            interpretation='Single fixed adaptive development split; no independent confirmation or population significance')
        write_json(output/'result.json',record)
        print(json.dumps(dict(status=record['status'],source_group_means=averages,
                              elapsed_seconds=record['elapsed_seconds'],output=str(output))),flush=True)
        return record
    except Exception as exc:
        record.update(status='FAILED',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc(),
                      elapsed_seconds=time.perf_counter()-start,peak_rss_bytes=peak_rss)
        write_json(output/'result.json',record)
        raise


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    run(json.loads(Path(args.config).read_text(encoding='utf-8')))
