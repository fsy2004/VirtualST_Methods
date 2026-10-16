"""Fixed pilot engine with separate constructed and verified actual entry points.

Actual execution requires a separately approved exact config SHA, complete pins,
an exclusive output lease and a consumed single invocation before any decoding.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from collections.abc import Mapping

import numpy as np
import psutil

from .contract import (ALL_CASE_IDS, FIT_CASE_IDS, EVAL_CASE_IDS, A_GENES, B_GENES,
    SIX_GENE_IDS, PilotImageCase, CountCoverage, SixGeneCounts, build_tile_queries,
    metadata_query_eligibility, evaluate_count_queries)
from .learning import (WeightedPCAProjection, ProgramMeanCheckpoint,
    fit_program_means, source_balanced_weights)
from .metrics import QueryPopulation, QueryValues, evaluate_five_arm_primary
from .barrier import PredictionBarrier, HeldTruthGate
from ..training import ArmijoOptions
from ..direct_query.ridge import QueryFeatureBatch, ResidualRidge, fit_residual_ridge


ARMS = ('mean_product','training_query_constant','calibration_ridge',
        'additive_image_ridge','directed_pair_outer_ridge')
RIDGE_ARMS = ARMS[2:]
REPOSITORY = Path(__file__).resolve().parents[4]
WORK_ROOT = REPOSITORY/'work/method_construction_20261016/query_pilot_v001'
FAILURE_RECORD_RESERVE = 256*1024


def _plain(value):
    if isinstance(value,Path):
        return str(value)
    if is_dataclass(value):
        return {f.name:_plain(getattr(value,f.name)) for f in fields(value)}
    if isinstance(value,Mapping):
        return {str(k):_plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [_plain(x) for x in value]
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    return value


def _write_json(path,value):
    Path(path).write_text(json.dumps(_plain(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')


def _array_hash(value):
    array=np.ascontiguousarray(value)
    header=json.dumps({'shape':array.shape,'dtype':array.dtype.str},sort_keys=True).encode()
    return sha256(header+array.tobytes()).hexdigest()


def _model_paths(stem):
    return (Path(str(stem)+'.json'),Path(str(stem)+'.npz'))


@dataclass(frozen=True)
class PilotNumericalOptions:
    execution_kind: str = 'constructed_fixture'
    feature_width: int = 768
    n_components: int = 8
    tile_width: int = 4
    tile_origin: tuple[int,int] = (0,0)
    seed: int = 20261017
    mean_l2_lambda: float = 1.
    ridge_lambda: float = 1.
    mean_max_steps: int = 100
    mean_max_halvings: int = 50
    mean_initial_step_size: float = 1.
    mean_armijo_c: float = 1e-4
    mean_gradient_tolerance: float = 1e-6
    mean_initialization_floor: float = 1e-6
    pca_rank_rtol: float = 1e-12
    ridge_rank_rtol: float = 1e-12
    max_abs_logit: float = 700.
    max_stage_seconds: float = 300.
    max_total_seconds: float = 1800.
    max_rss_bytes: int = 3*1024**3
    max_output_bytes: int = 256*1024**2
    primary_output_policy: str = 'nonnegative_projection'

    def __post_init__(self):
        for name in ('feature_width','n_components','tile_width','max_rss_bytes','max_output_bytes'):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or value<=0:
                raise ValueError(name+' must be an explicit positive integer')
        if self.tile_width!=4 or len(self.tile_origin)!=2 or any(isinstance(v,bool) or not isinstance(v,int) for v in self.tile_origin):
            raise ValueError('This DRAFT uses width4 and an explicit computational integer origin')
        if self.n_components>self.feature_width or self.primary_output_policy!='nonnegative_projection':
            raise ValueError('Invalid fixed projection/output policy')
        if self.max_output_bytes<=FAILURE_RECORD_RESERVE:
            raise ValueError('Output budget must reserve space for a failure record')
        for name in ('mean_l2_lambda','ridge_lambda','max_stage_seconds','max_total_seconds','max_abs_logit',
                     'mean_initial_step_size','mean_armijo_c','mean_gradient_tolerance','mean_initialization_floor'):
            if not np.isfinite(getattr(self,name)) or getattr(self,name)<=0:
                raise ValueError(name+' must be finite and positive')
        if self.max_abs_logit>700 or any(not np.isfinite(x) or not 0<x<1 for x in (self.pca_rank_rtol,self.ridge_rank_rtol)):
            raise ValueError('Invalid explicit numerical domain/rank tolerance')
        ArmijoOptions(max_accepted_steps=self.mean_max_steps,max_halvings=self.mean_max_halvings,
            initial_step_size=self.mean_initial_step_size,armijo_c=self.mean_armijo_c,
            relative_gradient_tolerance=self.mean_gradient_tolerance)


@dataclass(frozen=True)
class PilotDraftOptions(PilotNumericalOptions):
    def __post_init__(self):
        super().__post_init__()
        if self.execution_kind!='constructed_fixture':
            raise ValueError('DRAFT runner releases constructed fixtures only, not real scientific execution')


@dataclass(frozen=True)
class ActualPilotOptions(PilotNumericalOptions):
    execution_kind: str = 'actual_scientific'

    def __post_init__(self):
        super().__post_init__()
        if self.execution_kind!='actual_scientific':
            raise ValueError('Actual execution kind cannot be relabeled as a constructed fixture')


class PilotBudget:
    def __init__(self,options,output_dir,*,started=None,start_boundary='engine after exclusive output directory creation'):
        self.options,self.output_dir=options,Path(output_dir)
        now=perf_counter()
        self.started=now if started is None else started
        self.start_boundary=start_boundary;self.prebudget_seconds=now-self.started
        self.stages=[];self.fits=[];self.memory=[]

    def check(self,stage):
        info=psutil.Process().memory_info()
        snapshot={'stage':stage,'rss_bytes':int(info.rss),
                  'process_lifetime_peak_bytes':int(info.peak_wset) if hasattr(info,'peak_wset') else None}
        self.memory.append(snapshot)
        elapsed=perf_counter()-self.started
        size=sum(p.stat().st_size for p in self.output_dir.rglob('*') if p.is_file())
        if info.rss>self.options.max_rss_bytes or elapsed>self.options.max_total_seconds or size+FAILURE_RECORD_RESERVE>self.options.max_output_bytes:
            raise RuntimeError(self.options.execution_kind+' budget exceeded at '+stage)
        return elapsed,size

    def stage(self,name,call,*,on_complete=None):
        started=perf_counter();self.check(name+':before')
        try:
            result=call()
        except BaseException as error:
            self.stages.append({'stage':name,'seconds':perf_counter()-started,'status':'failed',
                'error_type':type(error).__name__,'partial_optimizer_updates':'unknown if no fitting object returned'})
            raise
        duration=perf_counter()-started
        self.stages.append({'stage':name,'seconds':duration,'status':'complete'})
        # The returned fitted object exists BEFORE the resource check. Preserve
        # its actual steps/cost even if a cap now aborts this stage.
        if on_complete is not None:
            on_complete(result,duration)
        self.check(name+':after')
        if duration>self.options.max_stage_seconds:
            raise RuntimeError('Stage time cap exceeded: '+name)
        return result

    def fit(self,name,seconds,*,components=1,updates=0,detail=None):
        self.fits.append({'fit_object':name,'objects':1,'learned_components':components,
            'seconds':float(seconds),'accepted_optimizer_updates':int(updates),'detail':_plain(detail or {})})

    def report(self,*,enforce=True):
        if enforce:
            elapsed,size=self.check('cost_report')
        else:
            elapsed=perf_counter()-self.started
            size=sum(p.stat().st_size for p in self.output_dir.rglob('*') if p.is_file())
        return {'total_wall_seconds':elapsed,'disk_bytes_at_snapshot':size,'stages':self.stages,
            'wall_start_boundary':self.start_boundary,'seconds_before_budget_initialization':self.prebudget_seconds,
            'fitting_objects':self.fits,'fit_object_count':len(self.fits),
            'learned_component_count':sum(x['learned_components'] for x in self.fits),
            'optimizer_updates':sum(x['accepted_optimizer_updates'] for x in self.fits),
            'rss_snapshots':self.memory,'sampled_max_rss_bytes':max((x['rss_bytes'] for x in self.memory),default=None),
            'memory_boundary':'RSS snapshots; process-lifetime peak includes imports/earlier work, not a measured per-stage peak',
            'time_boundary':'snapshot before final JSON commit; resource caps also checked after final write',
            'failure_record_reserve_bytes':FAILURE_RECORD_RESERVE,
            'scientific_fit_count':len(self.fits) if self.options.execution_kind=='actual_scientific' else 0,
            'scientific_optimizer_updates':sum(x['accepted_optimizer_updates'] for x in self.fits) if self.options.execution_kind=='actual_scientific' else 0,
            'scope':'actual scientific invocation' if self.options.execution_kind=='actual_scientific' else 'constructed numerical fitting only; not added to historical scientific28 objects'}


def _validate_inputs(images,coverage,options):
    if set(images)!=set(ALL_CASE_IDS) or set(coverage)!=set(ALL_CASE_IDS):
        raise ValueError('All eight fixed cases must remain in the coverage ledger')
    producers=set()
    for case_id in ALL_CASE_IDS:
        case,meta=images[case_id],coverage[case_id]
        if not isinstance(case,PilotImageCase) or not isinstance(meta,CountCoverage) or case.case_id!=case_id or meta.case_id!=case_id or case.source_group!=meta.source_group:
            raise ValueError('Exact image/coverage case/source identities required')
        if case.provenance.get('execution_kind')!=options.execution_kind or meta.provenance.get('execution_kind')!=options.execution_kind:
            raise ValueError('Real-coordinate/feature metadata requires its distinct verified execution kind')
        if case.embeddings.shape[1]!=options.feature_width:
            raise ValueError('H width differs from the declared DRAFT producer width')
        producers.add(case.image_producer_identity)
    if len(producers)!=1:
        raise ValueError('One fixed image feature producer is required')
    fitting_groups=[images[c].source_group for c in FIT_CASE_IDS]
    evaluation_groups=[images[c].source_group for c in EVAL_CASE_IDS]
    if len(set(fitting_groups))!=len(FIT_CASE_IDS) or len(set(evaluation_groups))!=len(EVAL_CASE_IDS) or set(fitting_groups)&set(evaluation_groups):
        raise ValueError('Known shared provided source keys cannot masquerade as disjoint fitting/evaluation sources')
    if set(SIX_GENE_IDS)-set(coverage['A1'].gene_ids)!={'CD3E'}:
        raise ValueError('A1 must remain the declared CD3E-unavailable coverage case')
    for case_id in FIT_CASE_IDS+EVAL_CASE_IDS:
        if set(coverage[case_id].gene_ids)!=set(SIX_GENE_IDS):
            raise ValueError('Do not substitute the fixed six-gene candidate or drop sources')
    return next(iter(producers))


def _validate_counts(case,meta,counts,execution_kind):
    if not isinstance(counts,SixGeneCounts) or counts.case_id!=case.case_id or counts.source_group!=case.source_group:
        raise ValueError('Count provider returned a mismatched case/source')
    if counts.provenance.get('execution_kind')!=execution_kind:
        raise ValueError('Scientific counts differ from the verified execution kind')
    if set(counts.gene_ids)!=set(meta.gene_ids) or (set(counts.support_ids)&set(case.support_ids))!=(set(meta.support_ids)&set(case.support_ids)):
        raise ValueError('Count coverage differs from the predeclared header/row ledger')


def _query_design(case,plan,projection,mu,mean_identity):
    if mu.shape!=(len(case.support_ids),2) or not np.isfinite(mu).all() or (mu<=0).any():
        raise ValueError('Actual common means must match the complete native support order')
    z=projection.transform(case.embeddings,feature_producer_identity=case.image_producer_identity)
    n,r=len(plan.queries),projection.n_components
    baseline=np.full(n,np.nan);left=np.full((n,r),np.nan);right=left.copy();outer=np.full((n,r,r),np.nan)
    available=np.zeros(n,bool)
    for index,query in enumerate(plan.queries):
        edges=query.directed_edges
        if not len(edges):
            continue
        a,b=edges[:,0],edges[:,1]
        with np.errstate(over='ignore',invalid='ignore'):
            baseline[index]=np.mean(mu[a,0]*mu[b,1])
            left[index]=np.mean(z[a],axis=0);right[index]=np.mean(z[b],axis=0)
            outer[index]=np.einsum('ei,ej->ij',z[a],z[b])/len(edges)
        available[index]=True
    batches={}
    for arm in RIDGE_ARMS:
        pieces=[np.ones((n,1)),baseline[:,None]];names=['intercept','Q_mu']
        if arm!='calibration_ridge':
            pieces += [left,right];names += [f'left_{i}' for i in range(r)]+[f'right_{i}' for i in range(r)]
        if arm=='directed_pair_outer_ridge':
            pieces += [outer.reshape(n,r*r)];names += [f'kernel_left_{i}_right_{j}' for i in range(r) for j in range(r)]
        batches[arm]=QueryFeatureBatch(np.column_stack(pieces),baseline,available,tuple(names),
            plan.query_ids,plan.query_fingerprints,tuple(case.input_identity for _ in range(n)),
            plan.query_contract_id,mean_identity,case.image_producer_identity)
    return baseline,available,batches


def _concat_batches(batches,selections):
    first=batches[0];selected=[np.flatnonzero(mask) for mask in selections]
    for batch,mask in zip(batches,selections):
        if any(getattr(batch,key)!=getattr(first,key) for key in
               ('feature_names','query_contract_id','mean_checkpoint_id','image_feature_id')):
            raise ValueError('Cannot combine fitting batches with different actual mean/feature/query contracts')
        if np.asarray(mask).dtype!=bool or np.asarray(mask).shape!=(len(batch.features),) or np.any(mask & ~batch.available):
            raise ValueError('Declared fitting query subset must be available geometry with exact boolean alignment')
    if any(not len(i) for i in selected):
        raise ValueError('Each fitting source needs its predeclared eligible query population')
    def identities(name):
        return tuple(getattr(batch,name)[i] for batch,indices in zip(batches,selected) for i in indices)
    return QueryFeatureBatch(np.vstack([b.features[i] for b,i in zip(batches,selected)]),
        np.concatenate([b.mean_product[i] for b,i in zip(batches,selected)]),
        np.ones(sum(map(len,selected)),bool),first.feature_names,
        identities('sample_ids'),identities('instance_query_fingerprints'),identities('input_ancestry'),
        first.query_contract_id,first.mean_checkpoint_id,first.image_feature_id)


def _save_field(stem,arrays,metadata):
    arrays_path,meta_path=Path(str(stem)+'.npz'),Path(str(stem)+'.json')
    if arrays_path.exists() or meta_path.exists():
        raise FileExistsError('Refusing to overwrite a persisted H-only field')
    np.savez(arrays_path,**arrays)
    record={**metadata,'array_hashes':{k:_array_hash(np.asarray(v)) for k,v in arrays.items()}}
    record['metadata_hash']=sha256(json.dumps(record,sort_keys=True,allow_nan=False).encode()).hexdigest()
    _write_json(meta_path,record)
    return (meta_path,arrays_path)


def _load_query_field(stem,plan):
    metadata=json.loads(Path(str(stem)+'.json').read_text(encoding='utf-8'))
    digest=metadata.pop('metadata_hash',None)
    if digest!=sha256(json.dumps(metadata,sort_keys=True,allow_nan=False).encode()).hexdigest():
        raise ValueError('Field metadata integrity failure')
    with np.load(Path(str(stem)+'.npz'),allow_pickle=False) as saved:
        data={k:saved[k] for k in saved.files}
    if set(data)!=set(metadata['array_hashes']) or any(_array_hash(v)!=metadata['array_hashes'][k] for k,v in data.items()):
        raise ValueError('Field array integrity failure')
    if tuple(data['query_ids'])!=plan.query_ids or tuple(data['query_fingerprints'])!=plan.query_fingerprints:
        raise ValueError('Persisted prediction changed fixed query order')
    return data


def _commit_result(output,result,budget):
    """Budget the final report itself, then atomically expose the result path."""
    final,pending=output/'result.json',output/'result.json.pending'
    if final.exists() or pending.exists():
        raise FileExistsError('Final result paths already exist')
    before=sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
    result['costs']['disk_bytes_before_final_result']=before
    result['costs']['final_result_bytes']=0
    result['costs']['final_total_output_bytes']=before
    result['costs']['final_write_budget_verification']='enforced before exposing committed result.json'
    for _ in range(12):
        payload=(json.dumps(_plain(result),indent=2,allow_nan=False)+'\n').encode('utf-8')
        length=len(payload)
        if result['costs']['final_result_bytes']==length:
            break
        result['costs']['final_result_bytes']=length
        result['costs']['final_total_output_bytes']=before+length
    else:
        raise RuntimeError('Final result byte accounting did not stabilize')
    budget.finalization={'proposed_result_bytes':len(payload),'proposed_total_bytes':before+len(payload),
                         'max_output_bytes':budget.options.max_output_bytes,'failure_reserve_bytes':FAILURE_RECORD_RESERVE}
    if before+len(payload)+FAILURE_RECORD_RESERVE>budget.options.max_output_bytes:
        raise RuntimeError('Final result would exceed the output budget')
    created_final=False;created_pending=False
    try:
        with pending.open('xb') as stream:
            created_pending=True
            stream.write(payload);stream.flush()
            import os
            os.fsync(stream.fileno())
        budget.check('final_result_pending_written')
        pending.replace(final);created_final=True
        budget.check('final_result_committed')
    except BaseException:
        # Only this freshly generated result is removed; models/fields and a
        # compact computed-evaluation failure record remain recoverable.
        if created_pending and pending.exists():
            pending.unlink()
        if created_final and final.exists():
            final.unlink()
        raise


def run_constructed_pilot(images,coverage,fit_count_provider,held_count_provider,output_dir,*,options=None):
    """One exclusive tiny-fixture invocation; no real-data run or retry entry point."""
    options=PilotDraftOptions() if options is None else options
    if not isinstance(options,PilotDraftOptions):
        raise TypeError('Typed prospective DRAFT options required')
    output=Path(output_dir).resolve();root=WORK_ROOT.resolve()
    if not output.is_relative_to(root) or output==root:
        raise ValueError('Constructed outputs must be a fresh child of the owned ignored work directory')
    output.mkdir(parents=True,exist_ok=False)
    return _run_pilot(images,coverage,fit_count_provider,held_count_provider,output,options=options)


def run_actual_pilot(release,*,invocation_started=None):
    """Consume one verified release. No arbitrary arrays or retry flag are accepted."""
    entered=perf_counter()
    if invocation_started is not None and (not isinstance(invocation_started,(int,float)) or
            isinstance(invocation_started,bool) or not np.isfinite(invocation_started) or invocation_started>entered):
        raise ValueError('Invocation start must be an already observed monotonic clock value')
    from .release import VerifiedActualRelease
    if not isinstance(release,VerifiedActualRelease):
        raise TypeError('An exact verified actual release is required')
    release.assert_claimed()
    release.begin_invocation()
    options=ActualPilotOptions(**dict(release.options))
    budget=PilotBudget(options,release.output_dir,started=entered if invocation_started is None else invocation_started,
        start_boundary='actual Python API entry; excludes prior verifier/claim/imports' if invocation_started is None else
        'CLI after argument parsing, before verifier import; includes verify/claim/numeric imports; excludes interpreter startup')
    try:
        import torch
        torch.set_num_threads(1)
        from .real_adapter import load_actual_inputs
        inputs=budget.stage('verified_actual_input_loading',lambda:load_actual_inputs(release))
    except Exception as error:
        _write_json(release.output_dir/'failure.json',{'status':'ACTUAL_FAILURE_NO_RETRY',
            'execution_kind':'actual_scientific','scientific_fit':False,'error_type':type(error).__name__,
            'message':str(error)[:4096],'costs':budget.report(enforce=False),'release_identity':release.identity})
        raise
    return _run_pilot(inputs.images,inputs.coverage,inputs.fit_count_provider,
        inputs.held_count_provider,release.output_dir,options=options,release=release,budget=budget)


def _run_pilot(images,coverage,fit_count_provider,held_count_provider,output,*,options,release=None,budget=None):
    output=Path(output)
    (output/'models').mkdir();(output/'fields').mkdir()
    budget=PilotBudget(options,output) if budget is None else budget
    events=[];gate=None
    try:
        producer=_validate_inputs(images,coverage,options)
        plans={c:build_tile_queries(images[c],tile_width=options.tile_width,tile_origin=options.tile_origin) for c in ALL_CASE_IDS}
        eligibility={c:metadata_query_eligibility(plans[c],coverage[c]) for c in ALL_CASE_IDS}
        mean_fit_rows={c:np.array([s in set(coverage[c].support_ids) for s in images[c].support_ids],bool)
                       for c in FIT_CASE_IDS}
        contract_ids={p.query_contract_id for p in plans.values()}
        if len(contract_ids)!=1:
            raise ValueError('All cases must share the exact fixed query rule')
        coverage_record={c:{'case_id':c,'source_group':images[c].source_group,
            'role':'unavailable_coverage' if c=='A1' else 'fitting' if c in FIT_CASE_IDS else 'adaptive_evaluation',
            'occupied_queries':len(plans[c].queries),'eligible_queries':int(eligibility[c].available.sum()),
            'query_ids':plans[c].query_ids,'query_fingerprints':plans[c].query_fingerprints,
            'eligible':eligibility[c].available,'reasons':eligibility[c].reasons,
            'mean_fit_native_rows':tuple(s for s,flag in zip(images[c].support_ids,mean_fit_rows[c]) if flag) if c in FIT_CASE_IDS else (),
            'plan_fingerprint':plans[c].fingerprint,'coverage_fingerprint':coverage[c].fingerprint} for c in ALL_CASE_IDS}
        if eligibility['A1'].available.any():
            raise ValueError('A1 cannot become an available six-gene query via weighting')
        _write_json(output/'DRAFT_options.json',asdict(options));_write_json(output/'coverage_before_counts.json',coverage_record)
        events.append('geometry_and_metadata_population_fixed_before_counts')
        fit_counts={}
        for c in FIT_CASE_IDS:
            fit_counts[c]=budget.stage('fitting_count_loading:'+c,lambda case_id=c:fit_count_provider(case_id))
            _validate_counts(images[c],coverage[c],fit_counts[c],options.execution_kind)
            events.append('fitting_counts_read:'+c)
            _,complete=fit_counts[c].program_totals(images[c].support_ids)
            if np.any(mean_fit_rows[c] & ~complete):
                raise ValueError('Unexpected missing predeclared mean-fitting native row; population cannot shrink')
        fit_h=np.vstack([images[c].embeddings for c in FIT_CASE_IDS])
        fit_cases=tuple(c for c in FIT_CASE_IDS for _ in images[c].support_ids)
        fit_ids=tuple(c+':'+s for c in FIT_CASE_IDS for s in images[c].support_ids)
        def account_projection(p,duration):
            for name in ('standardizer','pca'):
                budget.fit(name,p.fit_costs[name]['seconds'])
        projection=budget.stage('H_standardizer_and_PCA',lambda:WeightedPCAProjection.fit(fit_h,
            source_balanced_weights(fit_cases),fit_row_ids=fit_ids,fit_case_ids=fit_cases,
            feature_producer_identity=producer,fit_boundary='B1/C1/D1 H only; supplied native catalogue',
            ancestry={'H_inputs':','.join(images[c].input_identity for c in FIT_CASE_IDS),'scope':options.execution_kind},
            n_components=options.n_components,rank_rtol=options.pca_rank_rtol),on_complete=account_projection)
        mh,my,mi,mc=[],[],[],[]
        for c in FIT_CASE_IDS:
            totals,complete=fit_counts[c].program_totals(images[c].support_ids)
            selected_rows=mean_fit_rows[c]
            if not selected_rows.any():
                raise ValueError('Fitting source has no complete six-gene native rows')
            mh.append(images[c].embeddings[selected_rows]);my.append(totals[selected_rows])
            mi.extend(c+':'+images[c].support_ids[i] for i in np.flatnonzero(selected_rows));mc.extend(c for _ in np.flatnonzero(selected_rows))
        def account_head(h,duration):
            budget.fit('common_program_mean',h.fit_metadata['seconds'],updates=h.fit_metadata['accepted_steps'],
                detail={**_plain(h.fit_metadata),'projection_fit_costs_charged_here':False,'n_parameters':int(h.head.W.size)})
        head=budget.stage('common_full_feature_program_mean',lambda:fit_program_means(projection,np.vstack(mh),np.vstack(my),
            np.ones(len(mi),bool),source_balanced_weights(mc),fit_row_ids=mi,fit_case_ids=mc,
            feature_producer_identity=producer,program_definitions={'A2':A_GENES,'B4':B_GENES},
            training_ancestry={'counts':','.join(fit_counts[c].input_identity for c in FIT_CASE_IDS),'scope':options.execution_kind},
            fit_boundary='Complete B1/C1/D1 six-gene rows, unit exposure',
            options=ArmijoOptions(max_accepted_steps=options.mean_max_steps,max_halvings=options.mean_max_halvings,
                initial_step_size=options.mean_initial_step_size,armijo_c=options.mean_armijo_c,
                relative_gradient_tolerance=options.mean_gradient_tolerance),
            initialization_floor=options.mean_initialization_floor,
            max_abs_logit=options.max_abs_logit,l2_lambda=options.mean_l2_lambda),on_complete=account_head)
        if head.fit_metadata['status'] not in ('converged','max_steps'):
            raise RuntimeError('Common mean fitting terminal failure: '+head.fit_metadata['status'])
        projection.save(output/'models/projection');head.save(output/'models/common_mean')
        saved_projection=WeightedPCAProjection.load(output/'models/projection')
        saved_head=ProgramMeanCheckpoint.load(output/'models/common_mean')
        if saved_head.identity!=head.identity or saved_projection.identity!=projection.identity or saved_head.projection.identity!=projection.identity:
            raise ValueError('Reload changed actual common mean/projection state')
        designs={};means={}
        for c in ALL_CASE_IDS:
            means[c]=saved_head.predict_means(images[c].embeddings,feature_producer_identity=producer)
            if not np.array_equal(means[c],head.predict_means(images[c].embeddings,feature_producer_identity=producer)):
                raise ValueError('Actual common means differ after checkpoint reload')
            designs[c]=_query_design(images[c],plans[c],saved_projection,means[c],head.identity)
        fit_labels={c:evaluate_count_queries(plans[c],fit_counts[c],eligibility[c]) for c in FIT_CASE_IDS}
        if any(fit_labels[c].unexpected_unavailable_query_ids for c in FIT_CASE_IDS):
            raise ValueError('Unexpected missing fitting query; fixed population cannot be changed')
        selected=[eligibility[c].available for c in FIT_CASE_IDS]
        target=np.concatenate([fit_labels[c].values[eligibility[c].available] for c in FIT_CASE_IDS])
        qcases=tuple(c for c in FIT_CASE_IDS for _ in np.flatnonzero(eligibility[c].available))
        weights=source_balanced_weights(qcases)
        target_ancestry=tuple(fit_counts[c].input_identity for c in FIT_CASE_IDS for _ in np.flatnonzero(eligibility[c].available))
        started=perf_counter();constant=float((weights@target)/weights.sum())
        budget.fit('training_query_constant',perf_counter()-started)
        if not np.isfinite(constant) or constant<0:
            raise ValueError('Strict native nonnegative query constant must be finite/nonnegative')
        _write_json(output/'models/query_constant.json',{'value':constant,'query_contract_id':next(iter(contract_ids)),
            'training_cases':FIT_CASE_IDS,'training_target_ancestry':target_ancestry,'role':'fit-side constant, not target adaptation'})
        ridges={}
        for arm in RIDGE_ARMS:
            training=_concat_batches([designs[c][2][arm] for c in FIT_CASE_IDS],selected)
            def account_ridge(fitted,duration,arm_name=arm):
                budget.fit(arm_name,duration,components=2,detail={'feature_scaler_and_augmented_lstsq':'one combined timed fit',
                    'n_parameters':len(fitted.model.coefficients),'separate_scaler_seconds':None})
            fitted=budget.stage(arm,lambda:fit_residual_ridge(training,target,weights,
                ridge_lambda=options.ridge_lambda,rank_rtol=options.ridge_rank_rtol,
                fitting_boundary='B1/C1/D1 predeclared complete ROI queries',
                target_available=np.ones(len(target),bool),target_sample_ids=training.sample_ids,
                target_query_fingerprints=training.instance_query_fingerprints,
                target_query_contract_id=training.query_contract_id,target_input_ancestry=target_ancestry),on_complete=account_ridge)
            fitted.model.save(output/'models'/arm);ridges[arm]=ResidualRidge.load(output/'models'/arm)
        required_models=('projection','common_program_mean','training_query_constant')+RIDGE_ARMS
        required_fields=tuple('means:'+c for c in ALL_CASE_IDS)+tuple(arm+':'+c for arm in ARMS for c in ALL_CASE_IDS)
        barrier=PredictionBarrier(output,required_models,required_fields)
        barrier.register_model('projection',_model_paths(output/'models/projection'))
        barrier.register_model('common_program_mean',_model_paths(output/'models/common_mean'))
        barrier.register_model('training_query_constant',(output/'models/query_constant.json',))
        for arm in RIDGE_ARMS:
            barrier.register_model(arm,_model_paths(output/'models'/arm))
        for c in ALL_CASE_IDS:
            paths=_save_field(output/'fields'/('means_'+c),{'means':means[c],'support_ids':np.asarray(images[c].support_ids)},
                {'kind':'conditional_program_count_mean','case':c,'programs':{'A2':A_GENES,'B4':B_GENES},
                 'actual_common_checkpoint':head.identity,'H_input':images[c].input_identity})
            barrier.register_field('means:'+c,paths)
            qmu,geometry_available,batches=designs[c]
            for arm in ARMS:
                raw=qmu.copy() if arm=='mean_product' else np.where(geometry_available,constant,np.nan) if arm=='training_query_constant' else ridges[arm].predict(batches[arm]).values
                primary=np.where(geometry_available,np.maximum(raw,0.),np.nan)
                paths=_save_field(output/'fields'/(arm+'_'+c),{'raw_values':raw,'primary_values':primary,
                    'available':geometry_available,'query_ids':np.asarray(plans[c].query_ids),'query_fingerprints':np.asarray(plans[c].query_fingerprints)},
                    {'kind':'real_scalar_query_forecast','case':c,'arm':arm,'query_contract_id':plans[c].query_contract_id,
                     'actual_common_checkpoint':head.identity,'actual_program_mean_array_hash':_array_hash(means[c]),
                     'H_input':images[c].input_identity,'primary_policy':'max(0,forecast), fixed before outcomes','raw_preserved':True})
                barrier.register_field(arm+':'+c,paths)
        budget.check('all_models_and_fields_persisted')
        barrier_receipt=barrier.seal();events.append('prediction_barrier_sealed')
        if release is not None:
            held_count_provider.bind_barrier(barrier)
        gate=HeldTruthGate(barrier,held_count_provider)
        truth={}
        for c in EVAL_CASE_IDS:
            counts=budget.stage('held_count_loading:'+c,lambda case_id=c:gate.read(case_id))
            _validate_counts(images[c],coverage[c],counts,options.execution_kind)
            truth[c]=evaluate_count_queries(plans[c],counts,eligibility[c]);events.append('evaluation_counts_read:'+c)
        barrier.verify()  # Guard consumption, including mutation by the last provider.
        population=QueryPopulation(tuple(q for c in EVAL_CASE_IDS for q in plans[c].query_ids),
            tuple(q for c in EVAL_CASE_IDS for q in plans[c].query_fingerprints),
            tuple(c for c in EVAL_CASE_IDS for _ in plans[c].queries),
            np.concatenate([eligibility[c].available for c in EVAL_CASE_IDS]),
            tuple(reason or 'metadata_complete' for c in EVAL_CASE_IDS for reason in eligibility[c].reasons),next(iter(contract_ids)))
        target_values=QueryValues(np.concatenate([truth[c].values for c in EVAL_CASE_IDS]),
            np.concatenate([truth[c].available for c in EVAL_CASE_IDS]),population.sample_ids,population.instance_query_fingerprints,population.query_contract_id)
        raw_predictions={};primary_predictions={}
        for arm in ARMS:
            persisted=[_load_query_field(output/'fields'/(arm+'_'+c),plans[c]) for c in EVAL_CASE_IDS]
            mask=np.concatenate([f['available'] for f in persisted])
            def values(key):
                return QueryValues(np.concatenate([f[key] for f in persisted]),mask,
                    population.sample_ids,population.instance_query_fingerprints,population.query_contract_id)
            raw_predictions[arm]=values('raw_values');primary_predictions[arm]=values('primary_values')
        primary=evaluate_five_arm_primary(population,target_values,primary_predictions,arm_ids=ARMS,prediction_policy='nonnegative_projection')
        raw=evaluate_five_arm_primary(population,target_values,raw_predictions,arm_ids=ARMS,prediction_policy='raw_unclipped')
        barrier.verify()
        if release is not None:
            release.assert_claimed()
        prefix='ACTUAL' if options.execution_kind=='actual_scientific' else 'CONSTRUCTED'
        result={'status':prefix+('_COMPLETE' if primary.available else '_INCOMPLETE_FIXED_POPULATION'),
            'execution_kind':options.execution_kind,'scientific_fit':options.execution_kind=='actual_scientific',
            'release_identity':release.identity if release is not None else None,
            'input_material_kind':('invented_disk_fixture' if release.is_fixture else 'declared_actual_data') if release is not None else 'constructed_arrays',
            'scientific_evidence':release is not None and not release.is_fixture,
            'primary':primary,'raw_diagnostics':raw,'coverage':coverage_record,
            'events':events,'barrier':_plain(barrier_receipt),'barrier_audit':barrier.audit_snapshot(),
            'held_provider_read_cases':gate.provider_read_case_ids,'costs':budget.report(),
            'common_mean_identity':head.identity,'projection_identity':projection.identity,
            'primary_contrast':'directed_pair_outer_ridge versus calibration_ridge; no winner selection/search',
            'eight_case_complete':False,'A1':'query unavailable CD3E; retained, not fitted/scored',
            'provided_catalogue':'geometry-only conditional on provided native catalogue; exact QC ancestry unresolved'}
        _commit_result(output,result,budget)
        return result
    except Exception as error:
        failed_evaluation={k:{'available':result[k].available,'reasons':result[k].reasons,
            'arms':result[k].arms,'source_counts':result[k].source_counts} for k in ('primary','raw_diagnostics')} if 'result' in locals() else None
        prefix='ACTUAL' if options.execution_kind=='actual_scientific' else 'CONSTRUCTED'
        _write_json(output/'failure.json',{'status':prefix+'_FAILURE_NO_RETRY','error_type':type(error).__name__,
            'message':str(error)[:4096],'events':events,'held_provider_reads':list(getattr(gate,'provider_read_case_ids',())) if gate else [],
            'costs':budget.report(enforce=False),
            'finalization':getattr(budget,'finalization',None),'computed_evaluation_before_failure':failed_evaluation,
            'execution_kind':options.execution_kind,'scientific_fit':options.execution_kind=='actual_scientific'})
        raise
