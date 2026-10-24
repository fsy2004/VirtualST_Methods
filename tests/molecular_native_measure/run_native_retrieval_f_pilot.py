"""Frozen F-only three-arm native retrieval discriminator; no H/RNA reference reader."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import ctypes
from ctypes import wintypes
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]


def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8'); temp.replace(path)


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def pinned(entry):
    path=(ROOT/entry['path']).resolve()
    if not path.is_relative_to(ROOT) or sha(path)!=entry['sha256']: raise ValueError('Frozen identity mismatch: '+entry['path'])
    return path


def worker(args,card):
    import numpy as np
    sys.path.insert(0,str(ROOT/'src'))
    from virtualst.cached_native_io import load_cached_case,read_native_panel,combine_cached_features
    from virtualst.stagewise_native_risk import BaseReference,NativeBatch
    from virtualst.stagewise_native_risk.core import line_candidate
    from virtualst.molecular_spatial_field import SpatialConfig,_subset,_group_mean
    from virtualst import native_measure_retrieval as nr
    from virtualst import direct_native_field as dn
    out=args.output
    work=dict(attempted_fits=0,completed_fits=0,completed_adam_updates=0,
        attempted_joint_backwards=0,completed_joint_backwards=0,completed_episode_banks=0,
        completed_inference_banks=0,completed_episode_preparations=0,
        score_calls=0,score_pairs=0,score_pair_coordinates=0,probability_calls=0,probability_elements=0,
        mixture_calls=0,mixture_query_rows=0,completed_outer_predictions=0,
        completed_fixed_mixture_builds=0,cumulative_fixed_cache_bytes=0)
    state=dict(phase='input',arm=None,fit=None,in_progress_fit_gradient_calls=0,
        in_progress_known_adam_updates=0,in_progress_adam_upper_bound=0,
        bank_role='inference',cache_preparation_in_progress=False)
    def progress(): write(out/'progress.json',dict(state=state,work=work))
    progress()
    # Observational wrappers call the exact frozen functions without changing inputs/results.
    def observe_gradient(original):
        def wrapped(*values,**kwargs):
            work['attempted_joint_backwards']+=1
            state['in_progress_known_adam_updates']=state['in_progress_fit_gradient_calls']
            state['in_progress_fit_gradient_calls']+=1
            progress()
            result=original(*values,**kwargs)
            work['completed_joint_backwards']+=1
            step=state['in_progress_fit_gradient_calls']-1
            if step % 10 == 0 or step == 100:
                diagnostic=dict(step=step,objective=float(result[0]),
                    gradient_norm=float(np.sqrt(sum(np.sum(g*g) for g in result[1]))),
                    status='completed_gradient_checkpoint_not_yet_selected_model',
                    completed_joint_backwards=work['completed_joint_backwards'])
                with (out/state['arm']/(state['fit']+'_checkpoint_progress.jsonl')).open('a',encoding='utf8') as handle:
                    handle.write(json.dumps(diagnostic,allow_nan=False)+'\n')
                    handle.flush()
            progress()
            return result
        return wrapped
    nr.retrieval_objective_gradient=observe_gradient(nr.retrieval_objective_gradient)
    dn.direct_native_objective_gradient=observe_gradient(dn.direct_native_objective_gradient)
    old_bank=nr.build_reference_bank
    def build_bank(*values,**kwargs):
        result=old_bank(*values,**kwargs)
        key='completed_episode_banks' if state['bank_role']=='episode' else 'completed_inference_banks'
        work[key]+=1; progress(); return result
    nr.build_reference_bank=build_bank
    old_prepare=nr.prepare_episodes
    def prepare(*values,**kwargs):
        state['bank_role']='episode'; state['cache_preparation_in_progress']=True; progress()
        try:
            result=old_prepare(*values,**kwargs)
            work['completed_episode_preparations']+=1
            caches=[ep.fixed_mixture for ep in result if ep.fixed_mixture is not None]
            work['completed_fixed_mixture_builds']+=len(caches)
            work['cumulative_fixed_cache_bytes']+=sum(value.nbytes for value in caches)
            state['current_fit_fixed_cache_bytes']=sum(value.nbytes for value in caches)
            return result
        finally:
            state['bank_role']='inference'; state['cache_preparation_in_progress']=False; progress()
    nr.prepare_episodes=prepare
    old_scores=nr._scores
    def scores(query,keys):
        result=old_scores(query,keys); work['score_calls']+=1
        pairs=len(query)*len(keys); work['score_pairs']+=pairs
        work['score_pair_coordinates']+=pairs*query.shape[1]
        if state['cache_preparation_in_progress']: progress()
        return result
    nr._scores=scores
    old_probability=nr._probability
    def probability(values,columns):
        result=old_probability(values,columns); work['probability_calls']+=1
        work['probability_elements']+=len(values)*len(columns); return result
    nr._probability=probability
    old_mixture=nr._mixture
    def mixture(values,bank):
        result=old_mixture(values,bank); work['mixture_calls']+=1; work['mixture_query_rows']+=len(values)
        if state['cache_preparation_in_progress']: progress()
        return result
    nr._mixture=mixture
    if [r['case_id'] for r in card['cases']]!=['A1','B1','C1','D1'] or len(card['gene_ids'])!=15:
        raise ValueError('Four exact F cases and fixed fifteen genes required')
    base=BaseReference(**card['base_reference']); cases=[]; panels=[]; groups=[]; scenes=[]
    genes,symbols=tuple(card['gene_ids']),tuple(card['symbols'])
    for row in card['cases']:
        paths={kind:pinned(entry) for kind,entry in row['pins'].items()}
        case=load_cached_case(paths['features'],paths['selection'],row['case_id'],row['group_id'],base)
        panel=read_native_panel(paths['counts'],case,symbols,genes,role='fit')
        cases.append(case); panels.append(panel); groups.extend([case.group_id]*len(case.spot_ids)); scenes.extend([case.case_id]*len(case.spot_ids))
    features=combine_cached_features(cases); targets=np.concatenate([p.targets for p in panels]); mask=np.concatenate([p.mask for p in panels])
    groups,scenes=tuple(groups),tuple(scenes); unique=tuple(dict.fromkeys(groups))
    if len(unique)!=4: raise ValueError('Four reported groups required')
    batch=NativeBatch(features,targets,mask,groups,genes,features.row_ids)
    np.savez_compressed(out/'native_inputs.npz',targets=targets,mask=mask,row_ids=np.asarray(batch.row_ids),
        groups=np.asarray(groups),scenes=np.asarray(scenes),gene_ids=np.asarray(genes),symbols=np.asarray(symbols))
    write(out/'input_audits.json',dict(audits=[p.audit for p in panels],source_commit=args.source_commit,
        card_sha256=sha(args.card),gene_ids=genes,symbols=symbols,H_access=False))
    common=np.empty_like(targets)
    for group in unique:
        held=np.array([g==group for g in groups]); common[held]=_group_mean(_subset(batch,~held))
    np.savez_compressed(out/'common_fold_baselines.npz',baselines=common)
    def score(pred):
        by_group={}
        for group in unique:
            rows=np.array([g==group for g in groups]); residual=pred[rows][mask[rows]]-targets[rows][mask[rows]]
            if not np.isfinite(residual).all(): raise FloatingPointError('nonfinite scored predictions')
            by_group[group]=float(np.mean(residual*residual))
        return dict(equal_group_mse=float(np.mean(list(by_group.values()))),group_mse=by_group)
    def prediction(model,query):
        value=model.predict(query.features)
        return value.values if hasattr(value,'values') else value
    def model_record(model,path):
        model.save(path)
        record=dict(path=str(path.relative_to(out)),sha256=sha(path),serialized_bytes=path.stat().st_size,
                    parameter_bytes=sum(p.nbytes for p in model.params),stored_parameters=sum(p.size for p in model.params))
        if hasattr(model,'bank'):
            bank=model.bank
            names=('counts','mask','molecular_inputs','image_mean','image_scale','molecular_mean','molecular_scale','pooled_mean')
            array_bytes=sum(getattr(bank,key).nbytes for key in names)
            if bank.image_atoms is not None: array_bytes+=bank.image_atoms.nbytes
            record.update(reference_atoms=len(bank.atom_ids),reference_array_bytes=array_bytes,
                          reference_keys_bytes=model.reference_keys.nbytes,
                          bank_metadata_note='IDs/JSON overhead excluded from array bytes; serialized_bytes includes saved metadata')
        else: record.update(reference_atoms=0,reference_array_bytes=0,reference_keys_bytes=0)
        return record
    summaries={}
    for arm in card['arms']:
        name=arm['name']; directory=out/name; directory.mkdir()
        candidates=np.full_like(targets,np.nan); baselines=np.full_like(targets,np.nan); done=np.zeros(len(targets),bool)
        models=[]; fits=[]; start_work=work.copy(); started=time.monotonic()
        config=nr.RetrievalConfig(**arm['config']) if arm['family']=='retrieval' else SpatialConfig(**arm['config'])
        def fit(current,label):
            state.update(phase='fit',arm=name,fit=label,current_fit_fixed_cache_bytes=0,in_progress_fit_gradient_calls=0,
                in_progress_known_adam_updates=0,in_progress_adam_upper_bound=config.steps)
            work['attempted_fits']+=1; progress(); before=work.copy(); tick=time.monotonic()
            result=nr.fit_retrieval_field(current,config) if arm['family']=='retrieval' else dn.fit_direct_native_field(current,config)
            work['completed_fits']+=1; work['completed_adam_updates']+=config.steps
            state.update(phase='save_completed_fit',in_progress_known_adam_updates=0,in_progress_adam_upper_bound=0)
            fit_work=getattr(result,'work',None)
            if fit_work is None: fit_work=next(h for h in result.history if h.get('event')=='work')
            # Save each completed selected checkpoint and its full diagnostics exactly once.
            path=directory/(label+'_model.npz'); model_info=model_record(result.model,path)
            write(directory/(label+'_history.json'),dict(status=result.status,history=result.history,source_work=fit_work,
                observed_work={k:work[k]-before[k] for k in work},model=model_info,
                fit_and_save_seconds=time.monotonic()-tick))
            progress(); return result,model_info,fit_work
        for index,group in enumerate(unique):
            held=np.array([g==group for g in groups]); current=_subset(batch,~held); query=_subset(batch,held)
            result,model_info,fit_work=fit(current,f'fold_{index}')
            model=result.model
            if hasattr(model,'bank'):
                if group in model.bank.groups or set(query.row_ids)&set(model.bank.source_row_ids):
                    raise ValueError('Outer query leakage into fitted reference bank')
                mean=model.bank.pooled_mean
            else: mean=model.mean_counts
            np.testing.assert_allclose(mean,common[held][0],rtol=1e-13,atol=1e-13)
            state['phase']='outer_prediction'; progress()
            candidates[held]=prediction(model,query); baselines[held]=mean; done[held]=True
            work['completed_outer_predictions']+=len(query.row_ids)
            np.savez_compressed(directory/'crossfit_partial.npz',valid_rows=done,predictions=candidates,baselines=baselines)
            models.append(model_info); fits.append(dict(held_group=group,alpha=model.alpha,status=result.status,
                history_path=f'{name}/fold_{index}_history.json',source_work=fit_work))
            progress()
        trial=line_candidate(targets,baselines,candidates,mask,groups,config.alpha_ridge)
        alpha=trial['alpha'] if trial['admissible'] else 0.; selected=baselines+alpha*(candidates-baselines)
        np.savez_compressed(directory/'crossfit.npz',predictions=candidates,baselines=baselines,selected=selected,
            transfer_alpha=alpha,targets=targets,mask=mask,row_ids=np.asarray(batch.row_ids),groups=np.asarray(groups),
            scenes=np.asarray(scenes),gene_ids=np.asarray(genes))
        refit,model_info,fit_work=fit(batch,'all_F_unshrunk'); models.append(model_info)
        final=replace(refit.model,alpha=refit.model.alpha*alpha)
        final_info=model_record(final,directory/'model.npz')
        # No all-F-on-own-bank generalization score; final state is deployment-only.
        summaries[name]=dict(status='COMPLETE',crossfit_before_transfer=score(candidates),crossfit_baseline=score(baselines),
            crossfit_after_transfer_SELECTION=score(selected),transfer_trial=trial,transfer_alpha=alpha,
            refit_alpha=refit.model.alpha,final_alpha=final.alpha,folds=fits,models=models,final_model=final_info,
            refit_work=fit_work,observed_work={k:work[k]-start_work[k] for k in work},elapsed_seconds=time.monotonic()-started)
        write(directory/'result.json',summaries[name]); state['phase']='arm_complete'; progress()
    state.update(phase='complete',arm=None,fit=None); progress()
    write(out/'result.json',dict(status='COMPLETE',common_fold_baseline=score(common),arms=summaries,
        actual_work=work,interpretation=card['interpretation'],H_access=False,
        result_note='Histories saved once per fit; final result contains scores, model receipts and work counts only'))
def supervise(args, card):
    if os.name != 'nt':
        raise RuntimeError('Frozen bounded supervisor requires Windows')
    if args.output.resolve() != (ROOT / card['output']).resolve():
        raise ValueError('Output must equal the prospectively fixed fresh path')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic(); peak = None; proc = None
    status = args.output / 'status.json'
    write(status, dict(status='STARTED', source_commit=args.source_commit))
    try:
        head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, timeout=card['limits']['wall_seconds']).strip()
        if head != args.source_commit:
            raise ValueError('Source commit must be the current frozen HEAD')
        for entry in card['source_pins'] + [card['driver']]:
            pinned(entry)
        # Freeze includes the driver and card; reject uncommitted scientific bytes.
        for path in [e['path'] for e in card['source_pins']] + [card['driver']['path'], str(args.card.resolve().relative_to(ROOT)).replace('\\', '/')]:
            blob = subprocess.check_output(['git', 'show', args.source_commit + ':' + path], cwd=ROOT, timeout=max(.001,card['limits']['wall_seconds']-(time.monotonic()-started)))
            if blob != (ROOT / path).read_bytes():
                raise ValueError('Working bytes differ from frozen commit: ' + path)
        if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Source verification exhausted wall cap')
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        api = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
        api.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]; api.restype = wintypes.BOOL
        with (args.output / 'stdout.txt').open('w', encoding='utf8') as stdout, (args.output / 'stderr.txt').open('w', encoding='utf8') as stderr:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--card', str(args.card.resolve()),
                '--output', str(args.output.resolve()), '--source-commit', args.source_commit, '--worker'],
                cwd=ROOT, stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            while proc.poll() is None:
                counters = Counters(); counters.cb = ctypes.sizeof(counters)
                if not api(wintypes.HANDLE(int(proc._handle)), ctypes.byref(counters), counters.cb):
                    if proc.poll() is not None: break
                    raise ctypes.WinError(ctypes.get_last_error())
                peak = max(peak or 0, counters.PeakWorkingSetSize)
                if peak > card['limits']['rss_bytes']: raise MemoryError('Frozen RSS cap reached')
                if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Frozen wall cap reached')
                time.sleep(.1)
            if proc.wait() != 0: raise RuntimeError('Worker failed; retained stderr/partial progress')
        if time.monotonic() - started > card['limits']['wall_seconds']: raise TimeoutError('Frozen wall cap reached')
        write(status, dict(status='COMPLETE', source_commit=args.source_commit, card_sha256=sha(args.card),
            elapsed_seconds=time.monotonic() - started, peak_worker_rss_bytes=peak, sample_seconds=.1,
            limits=card['limits'], H_access=False))
    except BaseException as error:
        # Persist failure before terminating an in-flight fit; previous fold states survive.
        write(status, dict(status='FAILED_PARTIAL', error_type=type(error).__name__, message=str(error),
            elapsed_seconds=time.monotonic() - started, peak_worker_rss_bytes=peak,
            source_commit=args.source_commit, partial_progress='progress.json', no_rescue=True))
        if proc is not None and proc.poll() is None:
            proc.kill(); proc.wait()
        raise



def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--card',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--source-commit',required=True)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args(); card=json.loads(args.card.read_text(encoding='utf8'))
    if args.worker:
        try: worker(args,card)
        except BaseException as error:
            import traceback
            write(args.output/'worker_failure.json',dict(status='FAILED_PARTIAL',type=type(error).__name__,message=str(error)))
            (args.output/'worker_error.txt').write_text(traceback.format_exc(),encoding='utf8')
            raise
    else: supervise(args,card)


if __name__=='__main__': main()
