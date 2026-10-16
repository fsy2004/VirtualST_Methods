"""One finite NEW joint-experiment development invocation; never resume old runs."""
from __future__ import annotations
from dataclasses import dataclass,asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import numpy as np

from ..query_pilot_v001.contract import ALL_CASE_IDS,FIT_CASE_IDS,EVAL_CASE_IDS,build_tile_queries,metadata_query_eligibility
from ..query_pilot_v001.barrier import PredictionBarrier
from ..query_pilot_v001.runner import PilotBudget,_write_json,_commit_result,_plain,_validate_inputs,_validate_counts
from ..query_sampling_v001.geometry import compile_geometry
from ..query_sampling_v001.packet import compile_packet_design,compile_padded_srs_design
from ..query_sampling_v001.features import compile_h_context,edge_features,EdgeFeatureRecord,fit_edge_scaler,load_edge_scaler
from ..query_sampling_v001.learning import InputAncestry,TrainingROI,fit_supervised_helper,load_helper
from ..query_sampling_v001.inference import freeze_helper,prepare_acquisition,acquire_endpoints,estimate_query
from ..query_sampling_v001.runner import _fitting_truth,_fitting_observation,_fit_account
from .population import compile_joint_population
from .optimizer import optimize_joint_design,JointOptions,save_joint_solution,load_joint_solution
from .moments import MomentImageROI,MomentTrainingROI,MomentState,MomentFitOptions,fit_moment_shapes,predict_moment_shapes,load_moment_state
from .inference import prepare_joint_law,prepare_joint_request,acquire_joint_endpoints,estimate_joint_query,direct_features
from .direct import JointDirectROI,fit_joint_direct_ridge,load_joint_direct_model,estimate_direct_joint_query
from .real_adapter import MODEL_IDS,PREDICTION_STATUS,INTEGRITY_POLICY
from .release import ARMS,FIXED_OPTIONS,WORK_ROOT


@dataclass(frozen=True)
class JointRunOptions:
    execution_kind:str='constructed_fixture'
    feature_width:int=768
    n_components:int=8
    edge_feature_width:int=52
    direct_feature_width:int=363
    tile_width:int=4
    tile_origin:tuple=(0,0)
    m:int=2
    endpoint_budget:int=4
    helper_lambda:float=1.
    direct_lambda:float=1.
    solve_relative_tolerance:float=1e-8
    moment_lambda:float=1.
    eta:float=.05
    delta:float=.01
    kappa:float=2.
    tau:float=1e-5
    moment_max_steps:int=2000
    moment_max_seconds:float=60.
    moment_gap_relative_tolerance:float=1e-6
    design_max_steps:int=2000
    design_max_seconds:float=2.
    design_gap_absolute_tolerance:float=1e-3
    seed:int=20261017
    max_stage_seconds:float=300.
    max_total_seconds:float=3000.
    max_rss_bytes:int=3*1024**3
    max_output_bytes:int=256*1024**2
    cpu_threads:int=1
    primary_output_policy:str='raw_unclipped'

    def __post_init__(self):
        if self.execution_kind not in ('actual_scientific','constructed_fixture'):raise ValueError('Distinct actual/constructed execution kind required')
        caps={'max_stage_seconds','max_total_seconds','max_rss_bytes','max_output_bytes'}
        for key,wanted in FIXED_OPTIONS.items():
            value=getattr(self,key)
            if key=='execution_kind':continue
            if key in caps:
                if isinstance(value,bool) or not np.isfinite(value) or not 0<value<=wanted:raise ValueError('Finite resource cap may only be shortened')
            elif _plain(value)!=_plain(wanted):raise ValueError('Fixed newjoint option changed: '+key)


def _files(path):return tuple(sorted(p for p in Path(path).rglob('*') if p.is_file()))


def run_joint_development(release,*,invocation_started=None):
    entered=perf_counter()
    from .release import VerifiedJointRelease
    if not isinstance(release,VerifiedJointRelease):raise TypeError('NEW exact verified joint release required')
    if invocation_started is not None and (not isinstance(invocation_started,(int,float)) or isinstance(invocation_started,bool) or not np.isfinite(invocation_started) or invocation_started>entered):raise ValueError('Observed monotonic invocation start required')
    release.assert_claimed();release.begin_invocation()
    options=JointRunOptions(**dict(release.options))
    budget=PilotBudget(options,release.output_dir,started=entered if invocation_started is None else invocation_started,
        start_boundary='joint API entry excludes caller preflight/imports' if invocation_started is None else 'CLI after argument parsing includes verifier/lease/numeric imports; interpreter startup excluded')
    try:
        import torch
        torch.set_num_threads(1)
        from .real_adapter import load_joint_inputs
        inputs=budget.stage('H_and_frozen_projection_loading',lambda:load_joint_inputs(release))
    except Exception as error:
        _write_json(release.output_dir/'failure.json',{'status':'JOINT_FAILURE_NO_RETRY','error_type':type(error).__name__,'message':str(error),'costs':budget.report(enforce=False)})
        raise
    return _run(inputs,release.output_dir,options,budget,release)


def _run(inputs,output,options,budget,release):
    output=Path(output);entries={};coverage_record={};events=[];opened=[];law_summaries=[]
    genuine=not release.is_fixture;evidence='scientific' if genuine else 'constructed'
    for name in ('models','fields','plans','predictions'):(output/name).mkdir()
    try:
        images,coverage,projection=inputs.images,inputs.coverage,inputs.projection
        _validate_inputs(images,coverage,options)
        fit_sources=tuple(images[c].source_group for c in FIT_CASE_IDS);held_sources=tuple(images[c].source_group for c in EVAL_CASE_IDS)
        projection.save(output/'models/projection')
        H_records=[]
        def compile_H():
            for case in ALL_CASE_IDS:
                image=images[case];plan=build_tile_queries(image,tile_width=4,tile_origin=(0,0));eligible=metadata_query_eligibility(plan,coverage[case])
                coverage_record[case]={'case_id':case,'source_group':image.source_group,'query_ids':plan.query_ids,'eligible':eligible.available,
                    'reasons':eligible.reasons,'n_occupied':len(plan.queries),'n_eligible':int(eligible.available.sum())}
                entries[case]=[]
                for index,unit in enumerate(plan.queries):
                    if not eligible.available[index]:continue
                    take=list(unit.native_indices)
                    base=compile_geometry(tuple(image.support_ids[i] for i in take),image.native_grid_xy[take],query_id=unit.query_id,
                        source_group=image.source_group,geometry_input_id=image.input_identity)
                    pop=compile_joint_population(base);context=compile_h_context(base,image,projection,expected_projection_identity=projection.identity)
                    controls={'packet':compile_packet_design(base),'padded':compile_padded_srs_design(base)}
                    control_H={k:compile_h_context(d,image,projection,expected_projection_identity=projection.identity) for k,d in controls.items()}
                    X,names,identity=edge_features(base,context)
                    entry={'index':index,'base':base,'pop':pop,'context':context,'controls':controls,'control_H':control_H,
                        'raw_X':X,'feature_names':names,'raw_feature_id':identity,'helpers':{}}
                    entries[case].append(entry)
                    if case in FIT_CASE_IDS:H_records.append(EdgeFeatureRecord(source_group=image.source_group,roi_id=base.query_id,
                        design=base,X=X,feature_names=names,feature_identity=identity,input_ancestry=(InputAncestry(image.input_identity,image.source_group),)))
            if entries['A1'] or any(not entries[c] for c in FIT_CASE_IDS+EVAL_CASE_IDS):raise ValueError('Fixed available-source population cannot shrink; A1 remains unavailable')
        budget.stage('all_original_H_geometry_before_RNA',compile_H)
        if genuine and (sum(r['n_occupied'] for r in coverage_record.values()),sum(coverage_record[c]['n_eligible'] for c in FIT_CASE_IDS),sum(coverage_record[c]['n_eligible'] for c in EVAL_CASE_IDS))!=(304,67,189):
            raise ValueError('The frozen original304/67/189ROI bank changed; no exclusions or population rescue')
        _write_json(output/'coverage_before_counts.json',coverage_record);_write_json(output/'options.json',asdict(options))
        events.append('fixed_H_geometry_eligibility_before_counts')
        scaler=budget.stage('fit_shared52_H_scaler',lambda:fit_edge_scaler(H_records,allowed_fit_sources=fit_sources,held_sources=held_sources,evidence_kind=evidence),
            on_complete=lambda model,seconds:_fit_account(budget,'edge_scaler',model,seconds))
        scaler.save(output/'models/edge_scaler');scaler=load_edge_scaler(output/'models/edge_scaler')
        counts={}
        for case in FIT_CASE_IDS:
            counts[case]=budget.stage('fitting_count_loading:'+case,lambda c=case:inputs.load_fitting_counts(c))
            _validate_counts(images[case],coverage[case],counts[case],options.execution_kind);events.append('fit_counts:'+case)
        old_training={'packet_helper':[],'padded_rb_helper':[]};moment_training={c:[] for c in FIT_CASE_IDS}
        for case in ALL_CASE_IDS:
            for e in entries[case]:
                image=images[case];e['X']=scaler.transform(e['raw_X'],feature_names=e['feature_names'],feature_identity=e['raw_feature_id'])
                e['moment_H']=MomentImageROI(geometry=e['base'],X=e['X'],feature_names=e['feature_names'],
                    feature_identity=scaler.output_feature_identity,h_input_identity=image.input_identity)
                if case not in FIT_CASE_IDS:continue
                t=_fitting_truth(e['base'],counts[case]);e['fitting_t']=t
                ancestry=(InputAncestry(image.input_identity,image.source_group),InputAncestry(counts[case].input_identity,image.source_group,modality='training_truth'))
                e['training_ancestry']=ancestry
                moment_training[case].append(MomentTrainingROI(image=e['moment_H'],full_t=t,observed_edges=np.ones(len(t),bool),input_ancestry=ancestry))
                for model,law in [('packet_helper','packet'),('padded_rb_helper','padded')]:
                    old_training[model].append(TrainingROI(source_group=image.source_group,roi_id=e['base'].query_id,design=e['controls'][law],X=e['X'],
                        full_t=t,feature_names=e['feature_names'],feature_identity=scaler.output_feature_identity,input_ancestry=ancestry))
        helpers={}
        for name,rows in old_training.items():
            model=budget.stage('fit:'+name,lambda rows=rows:fit_supervised_helper(rows,allowed_fit_sources=fit_sources,held_sources=held_sources,mode='rb',evidence_kind=evidence),
                on_complete=lambda model,seconds,name=name:_fit_account(budget,name,model,seconds))
            model.save(output/'models'/name);helpers[name]=load_helper(output/'models'/name)
        model_states={};moment_seconds=0.
        moment_options=MomentFitOptions(max_steps=options.moment_max_steps,max_seconds=options.moment_max_seconds)
        for case in FIT_CASE_IDS:
            source=images[case].source_group
            def account(state,seconds,case=case,source=source):
                info=_plain(state.models[source].fit_info)
                budget.fit('moment_'+case,seconds,components=2,updates=info['accepted_steps'],
                    detail={'optimizer':'projected_gradient_majorization','accepted_projected_steps':info['accepted_steps'],'closed_solves':0,'fit_info':info})
            state=budget.stage('fit:moment_'+case,lambda case=case,source=source:fit_moment_shapes(moment_training[case],
                allowed_fit_sources=(source,),held_sources=held_sources,evidence_kind=evidence,options=moment_options),on_complete=account)
            model_states.update(state.models);moment_seconds+=state.total_seconds
        moments=MomentState(models=model_states,allowed_fit_sources=fit_sources,held_sources=held_sources,evidence_kind=evidence,options=moment_options,total_seconds=moment_seconds)
        moments.save(output/'models/moments');moments=load_moment_state(output/'models/moments')
        moment_ids={s:m.identity for s,m in moments.models.items()}
        for case in FIT_CASE_IDS:
            source=images[case].source_group
            _write_json(output/'models'/('moment_'+case+'.json'),{'source_group':source,'identity':moments.models[source].identity,
                'bundle_identity':moments.identity,'bundle_path':'models/moments','source_metadata':moments.models[source].metadata()})
        def design_case(case):
            for e in entries[case]:
                design_options=JointOptions(max_iterations=options.design_max_steps,max_seconds=options.design_max_seconds)
                pop=e['pop'];e['laws']={'reference':optimize_joint_design(pop,{},options=design_options)}
                for name,diagonal in [('diagonal',True),('full',False)]:
                    matrices=predict_moment_shapes(moments,e['moment_H'],diagonal_control=diagonal)
                    e['laws'][name]=optimize_joint_design(pop,matrices,moment_identities={s:identity+(':diagonal' if diagonal else ':full') for s,identity in moment_ids.items()},options=design_options)
                e['prepared']={k:prepare_joint_law(pop,v) for k,v in e['laws'].items()}
                for name,law in [('packet_helper','packet'),('padded_rb_helper','padded')]:
                    model=helpers[name];values=model.predict(e['X'],feature_names=e['feature_names'],feature_identity=scaler.output_feature_identity)
                    e['helpers'][law]=freeze_helper(e['controls'][law],values,feature_identity=scaler.output_feature_identity,model_identity=model.identity,training_design=model.training_design)
                for name,law in e['laws'].items():
                    law_summaries.append({'case_id':case,'query_id':pop.query_id,'law':name,'solution_fingerprint':law.fingerprint,'certificate':law.certificate})
        for case in ALL_CASE_IDS:budget.stage('H_only_joint_designs:'+case,lambda c=case:design_case(c))
        direct_training=[]
        def direct_rows():
            for case in FIT_CASE_IDS:
                for e in entries[case]:
                    pop=e['pop'];law=e['prepared']['full'];Z=[]
                    for index in range(pop.n_states):
                        request=prepare_joint_request(pop,law,state_index=index,image_context=e['context'])
                        obs=_fitting_observation(request,counts[case]);z,names,identity=direct_features(pop,law,request,obs,e['context']);Z.append(z)
                    direct_training.append(JointDirectROI(pop,e['laws']['full'],np.asarray(Z),float(e['fitting_t'].mean()),names,identity,e['training_ancestry']))
        budget.stage('direct_training_exact_candidate_law_features',direct_rows)
        direct=budget.stage('fit:joint_direct',lambda:fit_joint_direct_ridge(direct_training,allowed_fit_sources=fit_sources,held_sources=held_sources,evidence_kind=evidence),
            on_complete=lambda model,seconds:budget.fit('joint_direct',seconds,components=2,detail=_plain(model.metadata['cost'])))
        direct.save(output/'models/joint_direct');direct=load_joint_direct_model(output/'models/joint_direct')
        barrier=PredictionBarrier(output,MODEL_IDS,tuple('case_plan:'+c for c in ALL_CASE_IDS))
        barrier.register_model('projection',(output/'models/projection.json',output/'models/projection.npz'))
        for name in ('edge_scaler','packet_helper','padded_rb_helper','joint_direct'):barrier.register_model(name,_files(output/'models'/name))
        for i,case in enumerate(FIT_CASE_IDS):
            paths=[output/'models'/('moment_'+case+'.json')]
            if i==0:paths.extend(_files(output/'models/moments'))
            barrier.register_model('moment_'+case,paths)
        allowed_joint={};allowed_control={}
        def persist_H():
            for case in ALL_CASE_IDS:
                allowed_joint[case]={};allowed_control[case]={};saved=[];records=[]
                folder=output/'fields'/case;folder.mkdir()
                for e in entries[case]:
                    directory=folder/str(e['index']);directory.mkdir();pop=e['pop']
                    record={'index':e['index'],'query_id':pop.query_id,'population_fingerprint':pop.fingerprint,'laws':{},'controls':{}}
                    p=directory/'population.json';_write_json(p,{'support_ids':pop.support_ids,'native_grid_xy':pop.native_grid_xy,'edge_ids':pop.edge_ids,
                        'geometry_input_id':pop.base_geometry.geometry_input_id,'base_fingerprint':pop.base_fingerprint,'population_fingerprint':pop.fingerprint,
                        'n_states':pop.n_states,'n_variables':pop.n_variables,'endpoint_budget':pop.endpoint_budget});saved.append(p)
                    for name,law in e['laws'].items():
                        saved.extend(save_joint_solution(pop,law,directory/name));loaded=load_joint_solution(pop,directory/name)
                        if loaded.fingerprint!=law.fingerprint:raise ArithmeticError('Persisted joint law differs')
                        allowed_joint[case][law.fingerprint]=(pop,law);record['laws'][name]=law.fingerprint
                    for name,design in e['controls'].items():
                        saved.extend(design.save(directory/name));saved.extend(e['helpers'][name].save(directory/(name+'_helper')))
                        allowed_control[case][design.fingerprint]=design;record['controls'][name]=design.fingerprint
                    p=directory/'H.npz'
                    with p.open('xb') as f:np.savez(f,H=e['context'].features,X52=e['X'],support_ids=np.asarray(pop.support_ids))
                    saved.append(p);record['H_context_identity']=e['context'].identity;records.append(record)
                path=output/'plans'/(case+'_case_plan.json');_write_json(path,{'case_id':case,'source_group':images[case].source_group,'coverage':coverage_record[case],
                    'allowed_joint_solution_fingerprints':sorted(allowed_joint[case]),'allowed_control_design_fingerprints':sorted(allowed_control[case]),
                    'records':records,'direct_model_identity':direct.identity,'moment_state_identity':moments.identity})
                barrier.register_field('case_plan:'+case,(path,*saved))
        budget.stage('persist_all_H_models_and_endpoint_laws',persist_H)
        budget.stage('all_H_model_design_barrier',barrier.seal);events.append('ALL_H_MODEL_DESIGNS_SEALED_BEFORE_HELD_DECODE')
        source_risks={};diagnostics=[]
        for case in EVAL_CASE_IDS:
            bank=budget.stage('held_simulator_decode_once:'+case,lambda c=case:inputs.open_held_case(c,barrier,allowed_joint[c],allowed_control[c]))
            opened.append(case);events.append('isolated_held_simulator:'+case)
            source_risks[case],rows=_case_predictions_and_score(case,entries[case],bank,direct,barrier,budget,release,
                output,allowed_joint[case],allowed_control[case],images[case].source_group)
            diagnostics.extend(rows)
        costs=budget.report();costs['closed_solves']=sum(x['detail'].get('closed_solves',0) for x in budget.fits)
        costs['genuine_scientific_fitting_objects']=costs['fit_object_count'] if genuine else 0
        costs['projected_gradient_accepted_steps']=sum(x['detail'].get('accepted_projected_steps',0) for x in budget.fits)
        costs['new_AdamW_updates']=0;costs['new_mean_Armijo_steps']=0
        costs['optimizer_update_kind']='source_moment_projected_gradient; no AdamW/meanArmijo'
        costs['H_only_design_FW_accepted_iterations']=sum(x['certificate']['accepted_iterations'] or 0 for x in law_summaries)
        costs['inherited_projection_fitting_objects']=2;costs['inherited_projection_costs']=_plain(projection.fit_costs)
        result={'status':'JOINT_ACTUAL_COMPLETE','scientific_evidence':genuine,'input_material_kind':'declared_actual_data' if genuine else 'invented_disk_fixture',
            'execution_kind':options.execution_kind,'release_identity':release.identity,'primary_source_equal_design_MSE':{a:float(np.mean([source_risks[c][a] for c in EVAL_CASE_IDS])) for a in ARMS},
            'source_risks':source_risks,'ROI_diagnostics':diagnostics,'coverage':coverage_record,'law_optimization':law_summaries,
            'events':events,'held_simulator_decoded_once_cases':opened,'costs':costs,'preassay_barrier_audit':barrier.audit_snapshot(),
            'raw_unclipped':True,'information_contract':'H plus six genes at Bmin4 active endpoints; realized finite captured-count query reconstruction',
            'budget_contract':'6B entries PER hypothetical acquisition; enumeration is not B cumulative molecular assays',
            'integrity_policy':INTEGRITY_POLICY,'limits':'all8cases adaptive; unknown patient/QC/encoder aliases; no physicalassay cost or universal realrisk comparison'}
        _commit_result(output,result,budget);return result
    except Exception as error:
        _write_json(output/'failure.json',{'status':'JOINT_FAILURE_NO_RETRY','error_type':type(error).__name__,'message':str(error)[:4096],
            'events':events,'held_simulator_open_cases':opened,'costs':budget.report(enforce=False),
            'complete_primary_saved':(output/'result.json').is_file(),
            'computed_primary_before_failure':result.get('primary_source_equal_design_MSE') if 'result' in locals() else None})
        raise


def _case_predictions_and_score(case,entries,bank,direct,barrier,budget,release,output,joint_bank,control_bank,source_group):
    barrier.verify();release.assert_claimed();predictions={};manifest=[]
    buffers={e['index']:{'values':{},'probabilities':{}} for e in entries}
    def predict_joint(law_name,arm):
        for e in entries:
            pop=e['pop'];law=e['prepared'][law_name];array=np.empty(pop.n_states)
            direct_array=np.empty(pop.n_states) if law_name=='full' else None
            for index in range(pop.n_states):
                request=prepare_joint_request(pop,law,state_index=index,image_context=e['context'],direct_model_identity=direct.identity if law_name=='full' else None)
                obs=acquire_joint_endpoints(pop,law,request,bank.observe_joint)
                array[index]=estimate_joint_query(pop,law,request,obs).value
                if direct_array is not None:direct_array[index]=estimate_direct_joint_query(pop,law,request,obs,e['context'],direct).value
            buf=buffers[e['index']];buf['values'][arm]=array;buf['probabilities'][arm]=law.p
            if direct_array is not None:
                buf['values']['full_joint_direct']=direct_array;buf['probabilities']['full_joint_direct']=law.p
    def predict_control(name):
        for e in entries:
            design=e['controls'][name];helper=e['helpers'][name];molecular=np.empty(design.n_designs);assisted=np.empty(design.n_designs)
            for index in range(design.n_designs):
                request=prepare_acquisition(design,[helper],draw_index=index,image_context=e['control_H'][name])
                obs=acquire_endpoints(design,request,bank.observe_control)
                molecular[index]=estimate_query(design,request,obs).value;assisted[index]=estimate_query(design,request,obs,helper=helper).value
            buf=buffers[e['index']];buf['values'][name+'_molecular']=molecular;buf['values'][name+'_assisted_own']=assisted
            buf['probabilities'][name+'_molecular']=buf['probabilities'][name+'_assisted_own']=design.probabilities
    for name,arm in [('reference','reference_molecular'),('diagonal','diagonal_joint_molecular'),('full','full_joint_molecular')]:
        budget.stage('sparse_joint_'+name+'_predictions:'+case,lambda name=name,arm=arm:predict_joint(name,arm))
    for name in ('packet','padded'):
        budget.stage('sparse_control_'+name+'_predictions:'+case,lambda name=name:predict_control(name))
    for e in entries:
        values=buffers[e['index']]['values'];probabilities=buffers[e['index']]['probabilities']
        for name,array in values.items():predictions[f'ROI{e["index"]}_{name}']=array
        manifest.append((e,values,probabilities))
    path=output/'predictions'/(case+'.npz')
    with path.open('xb') as f:np.savez(f,**predictions)
    barrier.verify();release.assert_claimed()
    receipt=output/'predictions'/(case+'_predictions.json')
    _write_json(receipt,{'case_id':case,'source_group':source_group,'status':PREDICTION_STATUS,
        'allowed_joint_solution_fingerprints':sorted(joint_bank),'allowed_control_design_fingerprints':sorted(control_bank),
        'predictions':{'path':path.relative_to(output).as_posix(),'bytes':path.stat().st_size,'sha256':sha256(path.read_bytes()).hexdigest()},'arrays':sorted(predictions)})
    receipt_sha=sha256(receipt.read_bytes()).hexdigest();risks={a:[] for a in ARMS};rows=[]
    def score():
        for e,values,probabilities in manifest:
            t=bank.truth_for_evaluation(e['pop'],predictions_path=receipt,expected_sha256=receipt_sha);target=float(t.mean())
            row={'case_id':case,'query_id':e['pop'].query_id,'n_edges':len(t),'endpoint_budget':e['pop'].endpoint_budget,'target':target,'arms':{}}
            for arm,array in values.items():
                p=probabilities[arm];mean=float(p@array);mse=float(p@((array-target)**2));variance=float(p@((array-mean)**2))
                if not np.isfinite([mean,mse,variance]).all():raise FloatingPointError('Nonfinite exactdesign risk')
                if arm!='full_joint_direct' and abs(mean-target)>1e-9*(1+abs(target)):raise ArithmeticError('Frozen raw law lost finite design unbiasedness')
                row['arms'][arm]={'design_expected_mse':mse,'design_bias':mean-target,'design_variance':variance};risks[arm].append(mse)
            rows.append(row)
    budget.stage('separate_full_truth_scoring:'+case,score)
    barrier.verify();release.assert_claimed();budget.check('case_scored:'+case)
    return {arm:float(np.mean(values)) for arm,values in risks.items()},rows
