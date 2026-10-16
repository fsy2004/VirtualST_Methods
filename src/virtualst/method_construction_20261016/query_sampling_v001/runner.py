"""One finite packet/padded-design comparison with H-seal and sparse inference.

Actual execution is a NEW prospective release. No old invocation is resumed.
Retrospective simulators decode held six-gene fields after the H/model seal;
only typed S rows reach inference, and full truth reaches evaluation afterward.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from ..query_pilot_v001.contract import (ALL_CASE_IDS,FIT_CASE_IDS,EVAL_CASE_IDS,SIX_GENE_IDS,
    build_tile_queries,metadata_query_eligibility)
from ..query_pilot_v001.barrier import PredictionBarrier
from ..query_pilot_v001.runner import (PilotBudget,_write_json,_plain,_commit_result,
    _validate_inputs,_validate_counts)
from .geometry import compile_geometry
from .packet import compile_packet_design,compile_padded_srs_design
from .inference import (EndpointCounts,freeze_helper,prepare_acquisition,acquire_endpoints,
    estimate_query,estimate_direct_conditional)
from .features import (compile_h_context,edge_features,EdgeFeatureRecord,fit_edge_scaler,
    load_edge_scaler,direct_features,DirectConditionalAdapter)
from .learning import (InputAncestry,TrainingROI,fit_supervised_helper,load_helper,
    DirectTrainingROI,fit_direct_conditional_ridge,load_direct_conditional_ridge)
from .real_adapter import INTEGRITY_POLICY

WORK_ROOT=Path(__file__).resolve().parents[4]/'work/method_construction_20261016/query_sampling_v001'
MODEL_IDS=('projection','edge_scaler','padded_rb_helper','padded_ordinary_helper','packet_helper','direct_query')
FIELD_IDS=tuple('case_plan:'+c for c in ALL_CASE_IDS)
ARMS=('packet_molecular_rb','padded_molecular_rb','padded_molecular_ordinary','packet_assisted_rb',
    'packet_ordinary_same_helper','padded_assisted_rb','padded_ordinary_same_rb_helper',
    'padded_ordinary_own_helper','packet_direct_conditional')


@dataclass(frozen=True)
class SamplingOptions:
    execution_kind:str='constructed_fixture'
    feature_width:int=768
    n_components:int=8
    edge_feature_width:int=52
    direct_feature_width:int=362
    tile_width:int=4
    tile_origin:tuple=(0,0)
    m:int=2
    endpoint_budget:int=4
    helper_lambda:float=1.
    direct_lambda:float=1.
    solve_relative_tolerance:float=1e-8
    seed:int=20261017
    max_stage_seconds:float=300.
    max_total_seconds:float=1800.
    max_rss_bytes:int=3*1024**3
    max_output_bytes:int=256*1024**2
    cpu_threads:int=1
    primary_output_policy:str='raw_unclipped'

    def __post_init__(self):
        if self.execution_kind not in ('constructed_fixture','actual_scientific'):
            raise ValueError('Distinct constructed or actual execution kind required')
        for key,value in dict(feature_width=768,n_components=8,edge_feature_width=52,direct_feature_width=362,
                tile_width=4,m=2,endpoint_budget=4,seed=20261017,cpu_threads=1).items():
            if type(getattr(self,key)) is not int or getattr(self,key)!=value:
                raise ValueError('Fixed sampling option changed: '+key)
        if tuple(self.tile_origin)!=(0,0) or self.helper_lambda!=1. or self.direct_lambda!=1. or self.solve_relative_tolerance!=1e-8 or self.primary_output_policy!='raw_unclipped':
            raise ValueError('Fixed origin, penalties and UNCLIPPED estimator required')
        for key in ('max_stage_seconds','max_total_seconds','max_rss_bytes','max_output_bytes'):
            value=getattr(self,key)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value) or value<=0:
                raise ValueError('Positive finite resource cap required')


def _paths(directory):
    return tuple(sorted(p for p in Path(directory).rglob('*') if p.is_file()))


def _fitting_truth(base,counts):
    totals,complete=counts.program_totals(base.support_ids)
    active={int(i) for edge in base.edges for i in edge}
    if any(not complete[i] for i in active):
        raise ValueError('Unexpected missing active fitting endpoint; fixed ROI population cannot shrink')
    return np.asarray([(totals[i,0]*totals[j,1]+totals[j,0]*totals[i,1])/2 for i,j in base.edges])


def _fitting_observation(request,counts):
    selected=counts.aligned(request.endpoint_ids)
    return EndpointCounts(request.fingerprint,request.query_id,request.source_group,request.endpoint_ids,
        SIX_GENE_IDS,selected.values,selected.observed,counts.input_identity)


def _fit_account(budget,name,model,seconds):
    cost=model.cost
    components=getattr(cost,'fitting_components',1)
    budget.fit(name,seconds,components=components,detail=_plain(asdict(cost)))


def run_sampling_pilot(release,*,invocation_started=None):
    entered=perf_counter()
    from .release import VerifiedSamplingRelease
    if not isinstance(release,VerifiedSamplingRelease):
        raise TypeError('A NEW exact verified sampling release is required')
    if invocation_started is not None and (not isinstance(invocation_started,(int,float)) or
            isinstance(invocation_started,bool) or not np.isfinite(invocation_started) or invocation_started>entered):
        raise ValueError('Already observed monotonic invocation start required')
    release.assert_claimed();release.begin_invocation()
    options=SamplingOptions(**dict(release.options))
    budget=PilotBudget(options,release.output_dir,started=entered if invocation_started is None else invocation_started,
        start_boundary='sampling API entry; excludes caller verifier/claim/imports' if invocation_started is None else
        'CLI after argument parsing; includes verifier/claim/numeric imports; excludes interpreter startup')
    try:
        import torch
        torch.set_num_threads(1)
        from .real_adapter import load_sampling_inputs
        inputs=budget.stage('H_and_frozen_projection_loading',lambda:load_sampling_inputs(release))
    except Exception as error:
        _write_json(release.output_dir/'failure.json',{'status':'SAMPLING_ACTUAL_FAILURE_NO_RETRY',
            'message':str(error),'error_type':type(error).__name__,'costs':budget.report(enforce=False)})
        raise
    return _run(inputs,release.output_dir,options,budget,release=release)


def run_constructed_sampling(inputs,output_dir,*,options=None):
    options=SamplingOptions() if options is None else options
    if not isinstance(options,SamplingOptions) or options.execution_kind!='constructed_fixture':
        raise ValueError('Constructed entry cannot relabel actual inputs')
    output=Path(output_dir).resolve()
    if not output.is_relative_to(WORK_ROOT.resolve()) or output==WORK_ROOT.resolve():
        raise ValueError('Constructed outputs must be a fresh child of owned ignored work')
    output.mkdir(parents=True,exist_ok=False)
    return _run(inputs,output,options,PilotBudget(options,output))


def _run(inputs,output,options,budget,*,release=None):
    output=Path(output);events=[];entries={};opened=[]
    for directory in ('models','plans','fields','designs','predictions'):
        (output/directory).mkdir()
    try:
        images,coverage,projection=inputs.images,inputs.coverage,inputs.projection
        _validate_inputs(images,coverage,options)
        fit_sources=tuple(images[c].source_group for c in FIT_CASE_IDS)
        held_sources=tuple(images[c].source_group for c in EVAL_CASE_IDS)
        evidence='scientific' if options.execution_kind=='actual_scientific' else 'constructed'
        projection.save(output/'models/projection')
        coverage_record={};edge_records=[]
        def compile_bank():
            for case_id in ALL_CASE_IDS:
                image=images[case_id]
                plan=build_tile_queries(image,tile_width=4,tile_origin=(0,0))
                eligibility=metadata_query_eligibility(plan,coverage[case_id])
                coverage_record[case_id]={'case_id':case_id,'source_group':image.source_group,
                    'query_ids':plan.query_ids,'eligible':eligibility.available,'reasons':eligibility.reasons,
                    'n_occupied':len(plan.queries),'n_eligible':int(eligibility.available.sum())}
                entries[case_id]=[]
                for index,unit in enumerate(plan.queries):
                    if not eligibility.available[index]:
                        continue
                    rows=list(unit.native_indices)
                    base=compile_geometry(tuple(image.support_ids[i] for i in rows),image.native_grid_xy[rows],
                        query_id=unit.query_id,source_group=image.source_group,geometry_input_id=image.input_identity)
                    designs={'packet':compile_packet_design(base),'padded':compile_padded_srs_design(base)}
                    contexts={name:compile_h_context(d,image,projection,expected_projection_identity=projection.identity)
                              for name,d in designs.items()}
                    raw,names,feature_id=edge_features(designs['packet'],contexts['packet'])
                    entry={'index':index,'base':base,'designs':designs,'contexts':contexts,
                        'raw_X':raw,'feature_names':names,'raw_feature_id':feature_id,'helpers':{}}
                    entries[case_id].append(entry)
                    if case_id in FIT_CASE_IDS:
                        edge_records.append(EdgeFeatureRecord(source_group=image.source_group,roi_id=base.query_id,
                            design=base,X=raw,feature_names=names,feature_identity=feature_id,
                            input_ancestry=(InputAncestry(image.input_identity,image.source_group,modality='h_only'),)))
            if entries['A1'] or any(not entries[c] for c in FIT_CASE_IDS+EVAL_CASE_IDS):
                raise ValueError('A1 stays unavailable and every declared fit/eval source needs eligible fixed ROIs')
        budget.stage('geometry_designs_H_features_before_counts',compile_bank)
        _write_json(output/'coverage_before_counts.json',coverage_record)
        _write_json(output/'options.json',asdict(options))
        events.append('fixed_geometry_eligibility_H_before_counts')
        scaler=budget.stage('common_edge_H_scaler',lambda:fit_edge_scaler(edge_records,
            allowed_fit_sources=fit_sources,held_sources=held_sources,evidence_kind=evidence),
            on_complete=lambda model,seconds:_fit_account(budget,'edge_scaler',model,seconds))
        scaler.save(output/'models/edge_scaler');scaler=load_edge_scaler(output/'models/edge_scaler')
        fitting_counts={}
        for case_id in FIT_CASE_IDS:
            counts=budget.stage('fitting_count_loading:'+case_id,lambda c=case_id:inputs.load_fitting_counts(c))
            _validate_counts(images[case_id],coverage[case_id],counts,options.execution_kind)
            fitting_counts[case_id]=counts;events.append('fit_counts:'+case_id)
        training={'padded_rb_helper':[],'padded_ordinary_helper':[],'packet_helper':[]}
        for case_id in ALL_CASE_IDS:
            for entry in entries[case_id]:
                entry['X']=scaler.transform(entry['raw_X'],feature_names=entry['feature_names'],feature_identity=entry['raw_feature_id'])
                if case_id not in FIT_CASE_IDS:
                    continue
                counts=fitting_counts[case_id];image=images[case_id]
                entry['full_t']=_fitting_truth(entry['base'],counts)
                ancestry=(InputAncestry(image.input_identity,image.source_group,modality='h_only'),
                    InputAncestry(counts.input_identity,image.source_group,modality='training_truth'))
                entry['training_ancestry']=ancestry
                for name,law in (('padded_rb_helper','padded'),('padded_ordinary_helper','padded'),('packet_helper','packet')):
                    training[name].append(TrainingROI(source_group=image.source_group,roi_id=entry['base'].query_id,
                        design=entry['designs'][law],X=entry['X'],full_t=entry['full_t'],
                        feature_names=entry['feature_names'],feature_identity=scaler.output_feature_identity,input_ancestry=ancestry))
        models={}
        for name in training:
            mode='ordinary' if name=='padded_ordinary_helper' else 'rb'
            model=budget.stage('fit:'+name,lambda name=name,mode=mode:fit_supervised_helper(training[name],
                allowed_fit_sources=fit_sources,held_sources=held_sources,mode=mode,evidence_kind=evidence),
                on_complete=lambda model,seconds,name=name:_fit_account(budget,name,model,seconds))
            model.save(output/'models'/name);models[name]=load_helper(output/'models'/name)
        for case_id in ALL_CASE_IDS:
            for entry in entries[case_id]:
                for name,law in (('packet_helper','packet'),('padded_rb_helper','padded'),('padded_ordinary_helper','padded')):
                    model=models[name]
                    values=model.predict(entry['X'],feature_names=entry['feature_names'],feature_identity=scaler.output_feature_identity)
                    entry['helpers'][name]=freeze_helper(entry['designs'][law],values,
                        feature_identity=scaler.output_feature_identity,model_identity=model.identity,training_design=model.training_design)
        direct_training=[]
        def build_direct_training():
            for case_id in FIT_CASE_IDS:
                for entry in entries[case_id]:
                    design=entry['designs']['packet'];context=entry['contexts']['packet'];helper=entry['helpers']['packet_helper']
                    rows=[]
                    for i in range(design.n_designs):
                        request=prepare_acquisition(design,[helper],draw_index=i,image_context=context)
                        obs=_fitting_observation(request,fitting_counts[case_id])
                        z,names,feature_id=direct_features(design,request,obs,context,helper=helper)
                        rows.append(z)
                    direct_training.append(DirectTrainingROI(source_group=design.source_group,roi_id=design.query_id,
                        design=design,Z=np.asarray(rows),target_T=float(entry['full_t'].mean()),
                        state_probabilities=design.probabilities,feature_names=names,feature_identity=feature_id,
                        input_ancestry=entry['training_ancestry']))
        budget.stage('direct_training_mask_feature_compilation',build_direct_training)
        direct=budget.stage('fit:direct_query',lambda:fit_direct_conditional_ridge(direct_training,
            allowed_fit_sources=fit_sources,held_sources=held_sources,evidence_kind=evidence),
            on_complete=lambda model,seconds:_fit_account(budget,'direct_query',model,seconds))
        direct.save(output/'models/direct_query');direct=load_direct_conditional_ridge(output/'models/direct_query')
        barrier=PredictionBarrier(output,MODEL_IDS,FIELD_IDS)
        barrier.register_model('projection',(output/'models/projection.json',output/'models/projection.npz'))
        for name in MODEL_IDS[1:]:
            barrier.register_model(name,_paths(output/'models'/name))
        allowed={}
        def persist_preassay():
            for case_id in ALL_CASE_IDS:
                case_dir=output/'fields'/case_id;case_dir.mkdir()
                allowed[case_id]={};saved=[];records=[]
                for entry in entries[case_id]:
                    directory=case_dir/str(entry['index']);directory.mkdir()
                    item={'index':entry['index'],'query_id':entry['base'].query_id,'designs':{},'helpers':{},'contexts':{}}
                    for law,design in entry['designs'].items():
                        saved.extend(design.save(directory/law));allowed[case_id][design.fingerprint]=design
                        item['designs'][law]=design.fingerprint
                        context=entry['contexts'][law]
                        path=directory/(law+'_H.npz')
                        with path.open('xb') as stream:
                            np.savez(stream,H=context.features,support_ids=np.asarray(context.support_ids))
                        saved.append(path);item['contexts'][law]=context.identity
                    for name,helper in entry['helpers'].items():
                        saved.extend(helper.save(directory/name));item['helpers'][name]=helper.identity
                    records.append(item)
                path=output/'plans'/(case_id+'_case_plan.json')
                _write_json(path,{'case_id':case_id,'source_group':images[case_id].source_group,
                    'coverage':coverage_record[case_id],'allowed_design_fingerprints':sorted(allowed[case_id]),
                    'records':records,'direct_model_identity':direct.identity,
                    'input_contract':'H plus retained catalogue; sparse six-gene endpoint assistance follows this seal'})
                barrier.register_field('case_plan:'+case_id,(path,*saved))
        budget.stage('persist_all_H_helpers_and_acquisition_designs',persist_preassay)
        budget.stage('H_model_design_barrier',barrier.seal);events.append('H_MODEL_DESIGN_SEALED_BEFORE_HELD_DECODE')
        case_results={};roi_results=[]
        for case_id in EVAL_CASE_IDS:
            bank=budget.stage('held_simulator_decode_once:'+case_id,
                lambda c=case_id:inputs.open_held_case(c,barrier,allowed[c]))
            opened.append(case_id);events.append('isolated_held_simulator:'+case_id)
            barrier.verify()
            if release is not None:
                release.assert_claimed()
            predictions={};manifest=[]
            def predict_case():
                for entry in entries[case_id]:
                    by_law={}
                    for law,design in entry['designs'].items():
                        context=entry['contexts'][law]
                        names=('packet_helper',) if law=='packet' else ('padded_rb_helper','padded_ordinary_helper')
                        helpers=[entry['helpers'][name] for name in names]
                        if law=='packet':
                            arms=('packet_molecular_rb','packet_assisted_rb','packet_ordinary_same_helper','packet_direct_conditional')
                            bound_direct=DirectConditionalAdapter(direct).for_design(design,helpers[0])
                        else:
                            arms=('padded_molecular_rb','padded_molecular_ordinary','padded_assisted_rb',
                                'padded_ordinary_same_rb_helper','padded_ordinary_own_helper')
                        values={arm:np.empty(design.n_designs) for arm in arms}
                        for i in range(design.n_designs):
                            request=prepare_acquisition(design,helpers,draw_index=i,image_context=context,
                                direct_model_identities=(direct.identity,) if law=='packet' else ())
                            obs=acquire_endpoints(design,request,bank.observe)
                            if len(request.endpoint_ids)!=min(4,len({x for edge in design.edge_ids for x in edge})):
                                raise ValueError('Each hypothetical acquisition must pay the same active-endpoint budget')
                            if law=='packet':
                                values[arms[0]][i]=estimate_query(design,request,obs).value
                                values[arms[1]][i]=estimate_query(design,request,obs,helper=helpers[0]).value
                                values[arms[2]][i]=estimate_query(design,request,obs,mode='ordinary',helper=helpers[0]).value
                                values[arms[3]][i]=estimate_direct_conditional(design,request,obs,context,bound_direct).value
                            else:
                                values[arms[0]][i]=estimate_query(design,request,obs).value
                                values[arms[1]][i]=estimate_query(design,request,obs,mode='ordinary').value
                                values[arms[2]][i]=estimate_query(design,request,obs,helper=helpers[0]).value
                                values[arms[3]][i]=estimate_query(design,request,obs,mode='ordinary',helper=helpers[0]).value
                                values[arms[4]][i]=estimate_query(design,request,obs,mode='ordinary',helper=helpers[1]).value
                        for arm,array in values.items():
                            predictions[f'ROI{entry["index"]}_{arm}']=array
                        by_law[law]=values
                    manifest.append((entry,by_law))
            budget.stage('sparse_hypothetical_predictions:'+case_id,predict_case)
            path=output/'predictions'/(case_id+'.npz')
            with path.open('xb') as stream:
                np.savez(stream,**predictions)
            digest=sha256(path.read_bytes()).hexdigest();barrier.verify()
            prediction_receipt=output/'predictions'/(case_id+'_predictions.json')
            _write_json(prediction_receipt,{'case_id':case_id,'source_group':images[case_id].source_group,
                'allowed_design_fingerprints':sorted(allowed[case_id]),
                'predictions':{'sha256':digest,'bytes':path.stat().st_size,'path':path.relative_to(output).as_posix()},'arrays':sorted(predictions),
                'status':'ALL_SPARSE_PREDICTIONS_PERSISTED_BEFORE_FULL_TRUTH_EVALUATION'})
            receipt_digest=sha256(prediction_receipt.read_bytes()).hexdigest()
            risks={arm:[] for arm in ARMS}
            def score_case():
                for entry,by_law in manifest:
                    design=entry['designs']['packet']
                    t=bank.truth_for_evaluation(design,predictions_path=prediction_receipt,expected_sha256=receipt_digest)
                    target=float(np.asarray(t).mean());row={'case_id':case_id,'query_id':design.query_id,
                        'n_edges':design.n_edges,'unique_endpoint_budget':int(design.support_costs[0]),
                        'target':target,'arms':{}}
                    for law,values in by_law.items():
                        d=entry['designs'][law]
                        for arm,array in values.items():
                            mean=float(d.probabilities@array)
                            mse=float(d.probabilities@((array-target)**2))
                            variance=float(d.probabilities@((array-mean)**2))
                            if not np.isfinite([mean,mse,variance]).all():
                                raise FloatingPointError('Design risk exceeds finite domain')
                            if arm!='packet_direct_conditional' and abs(mean-target)>1e-9*(1+abs(target)):
                                raise ArithmeticError('Raw design-unbiased estimator violated its exact population identity')
                            row['arms'][arm]={'design_expected_mse':mse,'design_bias':mean-target,'design_variance':variance}
                            risks[arm].append(mse)
                    for ordinary,rb in (('packet_ordinary_same_helper','packet_assisted_rb'),
                            ('padded_ordinary_same_rb_helper','padded_assisted_rb'),('padded_molecular_ordinary','padded_molecular_rb')):
                        if row['arms'][rb]['design_expected_mse']>row['arms'][ordinary]['design_expected_mse']+1e-8*(1+row['arms'][ordinary]['design_expected_mse']):
                            raise ArithmeticError('Same-b same-S Rao-Blackwell risk contraction failed')
                    roi_results.append(row)
            budget.stage('separate_full_truth_scoring:'+case_id,score_case)
            case_results[case_id]={arm:float(np.mean(values)) for arm,values in risks.items()}
            barrier.verify()
            if release is not None:
                release.assert_claimed()
            budget.check('case_scored:'+case_id)
        barrier.verify()
        if release is not None:
            release.assert_claimed()
        costs=budget.report();costs['scope']='query_sampling new fits only; inherited PCA preparation disclosed separately'
        costs['closed_solves']=sum(f['detail'].get('closed_solves',0) for f in budget.fits)
        costs['inherited_projection_fitting_objects']=2;costs['inherited_projection_costs']=_plain(projection.fit_costs)
        result={'status':'SAMPLING_ACTUAL_COMPLETE' if options.execution_kind=='actual_scientific' else 'SAMPLING_CONSTRUCTED_COMPLETE',
            'execution_kind':options.execution_kind,'scientific_evidence':release is not None and not release.is_fixture,
            'input_material_kind':('invented_disk_fixture' if release.is_fixture else 'declared_actual_data') if release is not None else 'constructed_arrays',
            'release_identity':release.identity if release is not None else None,
            'primary_source_equal_design_MSE':{arm:float(np.mean([case_results[c][arm] for c in EVAL_CASE_IDS])) for arm in ARMS},
            'source_risks':case_results,'ROI_diagnostics':roi_results,'coverage':coverage_record,
            'events':events,'held_simulator_decoded_once_cases':opened,'costs':costs,
            'preassay_barrier_audit':barrier.audit_snapshot(),'raw_unclipped':True,
            'integrity_policy':INTEGRITY_POLICY,
            'census_policy':'All whole-design active-population census arms return observedT; direct current-S census exact; fitting census loss0 with original weights, scaler all training rows',
            'information_contract':'sparse RNA-assisted retrospective query reconstruction; not H-only prediction',
            'budget_contract':'B unique active endpoints and 6B gene entries PER hypothetical acquisition; full enumeration is not B cumulative molecular measurements',
            'limits':'all cases adaptive; unknown QC/aliases/pretraining; no physical cost or universal packet risk-order claim'}
        _commit_result(output,result,budget)
        return result
    except Exception as error:
        _write_json(output/'failure.json',{'status':'SAMPLING_FAILURE_NO_RETRY','error_type':type(error).__name__,
            'message':str(error)[:4096],'events':events,'held_simulator_open_cases':opened,'costs':budget.report(enforce=False),
            'computed_primary_before_failure':result.get('primary_source_equal_design_MSE') if 'result' in locals() else None})
        raise
