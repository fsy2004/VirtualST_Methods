"""Invented saved-only contract checks. Zero models, fitting, or original inputs."""
from pathlib import Path
from hashlib import sha256
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
SPEC=importlib.util.spec_from_file_location('native_psd_saved_checker',ROOT/'tools/research_hub_20261016/verify_native_psd_v001.py')
V=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(V)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,allow_nan=False),encoding='utf-8')


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def identity(obj,field='identity'):
    obj[field]=V.digest({k:v for k,v in obj.items() if k!=field});return obj


def historical(path):return dict(path=path,bytes=99,sha256=sha256(path.encode()).hexdigest())


def panel(train,genes,patients):
    return identity(dict(schema='virtualst.fusion.fit_panel.v001',training_case_ids=list(train),
                         patient_ids=[patients[c] for c in train],gene_ids=genes,size=len(genes),rule='invented_fit_only'))


def source_names(arm):
    if arm=='softplus_direct':return ['src/virtualst/fused_native_v001/'+n for n in
                                    ('__init__.py','contracts.py','joint.py','model.py','persistence.py','reference.py','training.py')]
    return ['src/virtualst/__init__.py']+['src/virtualst/fused_native_v001/'+n for n in
            ('__init__.py','contracts.py','reference.py','model.py','persistence.py')]+[
            'src/virtualst/native_psd_v001/'+n for n in
            ('__init__.py','psd_solver.py','reference.py','model.py','moments.py','training.py','persistence.py')]


def make_model(root,arm,card,p,plans,patients):
    directory=root/'models'/arm;directory.mkdir(parents=True)
    g=len(p['gene_ids']);n=64;ref=arm not in ('softplus_direct','psd_direct_profile')
    bank_arrays={'base_keys':np.ones((n,6)),'values':np.zeros((n,g)),
                 'value_mask':np.ones((n,g),dtype=bool),'gene_scale':np.ones(g)}
    for i in range(4):
        bank_arrays[f'excluded_{i:04d}_values']=np.zeros((48,g))
        bank_arrays[f'excluded_{i:04d}_gene_scale']=np.ones(g)
    tensors={k:dict(shape=list(a.shape),dtype=str(a.dtype),sha256=sha256(a.tobytes()).hexdigest()) for k,a in bank_arrays.items()}
    bank=identity(dict(schema='virtualst.fused_native_reference_bank.v001',epsilon=1e-6,gene_ids=p['gene_ids'],
            fitted_case_ids=list(V.FIT),fitted_patient_ids=[patients[c] for c in V.FIT],
            feature_identities=[card['feature_basis_identity']],
            case_ids=[c for c in V.FIT for _ in plans[c]['support_ids']],
            patient_ids=[patients[c] for c in V.FIT for _ in plans[c]['support_ids']],
            support_ids=[s for c in V.FIT for s in plans[c]['support_ids']],
            normalization='patient_equal_observed_mean_native_count_per_support_mass_then_ratio_minus_one',
            patient_exclusion='refit_scale_and_values_using_only_other_patient_groups',
            support_convention='fixed_nonnegative_COO_W_row_mass_positive',
            storage_limits=dict(max_patients=64,max_excluded_elements=20000000),tensors=tensors))
    config=dict(gene_ids=p['gene_ids'],input_dim=6,seed=20261017,dtype='float64',hidden=2)
    if arm=='softplus_direct':
        config.update(shared_rank=1,latent_dim=1,loading_cap=1.,loading_init=0.,reference_cap=2.,
                      reference_quality_features=['max_cosine','normalized_entropy'])
        shapes={'shared_mean_factor':(1,g),'mean_bias':(g,),'residual_logit':(g,),
            'reference_mean_weight':(g,),'reference_mean_bias':(g,),
            'reference_loading_weight':(g,1),'reference_loading_bias':(g,1),
            'image_adapter.weight':(2,6),'image_adapter.bias':(2,),
            'shared_programs.weight':(1,2),'shared_programs.bias':(1,),
            'gene_residual.weight':(g,2),'gene_residual.bias':(g,),
            'key_projection.weight':(2,6),'reference_gate.weight':(1,4),
            'reference_gate.bias':(1,),'loading_head.weight':(g,2),'loading_head.bias':(g,)}
        model_arrays={n:np.zeros(shape) for n,shape in shapes.items()}
    else:
        config.update(reference_enabled=ref,epsilon_m=1e-8)
        k=3+int(ref);model_arrays={'Q':np.tile(np.eye(k),(g,1,1)),
                                  'adapter.weight':np.zeros((2,6)),'adapter.bias':np.zeros(2)}
    arrays={'bank.'+k:a for k,a in bank_arrays.items()};arrays.update({'model.'+k:a for k,a in model_arrays.items()})
    np.savez(directory/'state.npz',**dict(sorted(arrays.items())))
    records={}
    with zipfile.ZipFile(directory/'state.npz') as archive:
        for name in archive.namelist():
            a=arrays[name[:-4]];raw=archive.read(name)
            records[name]=dict(shape=list(a.shape),dtype=str(a.dtype),bytes=len(raw),
                               sha256=sha256(raw).hexdigest(),data_sha256=sha256(a.tobytes()).hexdigest())
    pins={p['path']:p for p in card['source_pins']}
    source=[pins[n] for n in sorted(source_names(arm))]
    if arm=='softplus_direct':source={p['path'].rsplit('/',1)[1]:{k:v for k,v in p.items() if k!='path'} for p in source}
    flags=dict(reference_enabled=ref)
    if arm=='softplus_direct':flags['joint_training_enabled']=False
    ap=V.file_pin(directory/'state.npz',root)
    meta=dict(schema='virtualst.fused_native_h_only.v001' if arm=='softplus_direct' else 'virtualst.native_psd.h_only.v001',
              config=config,config_sha256=V.digest(config),bank=bank,flags=flags,
              expected_feature_identity=card['feature_basis_identity'],source_pins=source,
              ancestry=dict(card_id=card['card_id'],arm_id=arm,panel_identity=p['identity'],
                            source_digest=card['source_digest'],backbone_adapted=False),
              arrays=records,archive=dict(name='state.npz',bytes=ap['bytes'],sha256=ap['sha256']),fit_metadata={})
    if arm=='softplus_direct':
        meta.pop('fit_metadata')
        meta['conventions']=dict(features='declared_shared_H_basis_recipe_no_query_RNA',
            support='fixed_nonnegative_COO_W_row_mass_positive',output='native_observed_gene_expression_mean_W_times_atomic_m',
            preprocessing='caller_supplies_declared_H_basis_or_reconstructs_lawful_transform_separately')
    else:
        meta['conventions']=dict(features='declared_shared_frozen_H_basis_recipe',
            support='fixed_nonnegative_COO_W_row_mass_positive',mean='epsilon_m_times_row_mass_plus_native_positive_quadratic_moments',
            reference='fixed_raw_H_cosine_patient_excluded_density_sqrt_ratio_map',
            phi='one_plus_tanh_affine_divided_by_sqrt_hidden',preprocessing='caller_supplies_declared_lawful_H_basis_no_callbacks')
    write(directory/'metadata.json',meta)
    files=sorted([V.file_pin(x,root) for x in directory.iterdir()],key=lambda x:x['path'])
    return dict(directory=directory.relative_to(root).as_posix(),files=files,identity=V.digest(files))


def make_saved(root,mode='constructed',absolute_seal=False):
    """Invent every artifact directly; this is deliberately not a runner test."""
    root.mkdir(parents=True)
    genes=['G0','G1','G2'];patients={c:'invented_patient_'+c for c in V.FIT+V.HELD}
    plans={};cases=[];basis='b'*64
    for c in V.FIT+V.HELD:
        n=16 if c in V.FIT else 32
        cp=dict(case_id=c,patient_id=patients[c],source_key='invented_source_'+c,
                role='fit' if c in V.FIT else 'held',width=100,height=100,
                image=historical('NEVER_OPEN/image/'+c),counts=historical('NEVER_OPEN/counts/'+c),
                selection=historical('NEVER_OPEN/selection/'+c))
        plans[c]=dict(case_id=c,support_ids=['s'+str(i) for i in range(n)],indices=list(range(n)),
                      original_rows=100,centers_xy=[[i,i] for i in range(n)],selection_pin=cp['selection'])
        path=root/'features'/(c+'.npz');path.parent.mkdir(exist_ok=True)
        fm=dict(case_id=c,patient_id=patients[c],contract='invented_features_no_actual_backbone',
                image_pin=cp['image'],selection_pin=cp['selection'],feature_basis_identity=basis)
        np.savez(path,h=np.ones((n,6)),row=np.arange(n,dtype=np.int64),col=np.arange(n,dtype=np.int64),
                 weight=np.ones(n),n_supports=np.asarray(n),support_ids=np.asarray(plans[c]['support_ids']),
                 metadata_json=np.asarray(V.canonical(fm).decode()))
        cp['features']=dict(V.file_pin(path,root),path='NEVER_OPEN/parent_H/'+c+'.npz');cases.append(cp)
    sources=[historical(n) for n in sorted(set(source_names('softplus_direct')+source_names('psd_reference_profile')))]
    controls={a:[dict(rho=.01,reference_on_weight=.8),dict(rho=.02,reference_on_weight=.8)] for a in V.ARMS}
    controls['softplus_direct']=[dict(gamma=0,rho=.01),dict(gamma=0,rho=.02)]
    scope=dict(cohort='HER2ST_one_repeatedly_adaptive_cohort',fit_cases=list(V.FIT),held_cases=list(V.HELD),
               fit_supports=16,score_supports=32,genes=3,independent_confirmation=False,full_pixel_adaptation=False,
               fine_resolution_truth=False,data_efficiency_curve=False,joint_auxiliary_fitted=False)
    card=identity(dict(schema='virtualst.native_psd.card.v001',arm_ids=list(V.ARMS),fit_case_ids=list(V.FIT),held_case_ids=list(V.HELD),
            support_policy=dict(fit=16,held=32),support_plans=plans,seed=20261017,source_pins=sources,source_digest=V.digest(sources),cases=cases,
            feature_basis_identity=basis,feature_width=6,feature_contract='invented_features_no_actual_backbone',
            panel=dict(size=3,rule='invented_fit_only'),controls=controls,scientific_scope=scope,
            cache_parent=dict(provenance='invented only',base_model_constructions=0,elapsed_seconds=0),
            limits=dict(max_feature_file_bytes=1024**2,max_feature_expanded_bytes=1024**2,wall_seconds=100,RSS_bytes=1024**3,GPU_bytes=1024**3)),
            'card_id')
    cid=card['card_id'];write(root/'card.json',card)
    write(root/'owner_release.json',dict(schema='virtualst.native_psd.owner_release.v001',card_id=cid,source_digest=card['source_digest'],authority='D234',allowed_stage='one_finite_actual_micro',invocations=1))
    write(root/'lease.json',dict(card_id=cid,pid=99,started_utc='invented',reservation='EXCLUSIVE_ONE_INVOCATION'))
    write(root/'support_plan.json',dict(cases=list(plans.values())))
    final_panel=panel(V.FIT,genes,patients);write(root/'panel.json',final_panel)
    models={a:make_model(root,a,card,final_panel,plans,patients) for a in V.ARMS}
    features={c:dict(pin=V.file_pin(root/'features'/(c+'.npz'),root),feature_identity=V.file_pin(root/'features'/(c+'.npz'),root)['sha256']) for c in V.FIT+V.HELD}
    events=[]
    def event(name,**kw):events.append(dict(seq=len(events),elapsed_s=len(events)/100,event=name,**kw))
    for c in V.FIT+V.HELD:
        pin=next(x for x in cases if x['case_id']==c)['features']
        event('PINNED_INPUT_READ',kind='features',case_id=c,bytes=pin['bytes'],sha256=pin['sha256'])
        event('CACHED_H_FEATURE_READY',case_id=c,pin=features[c]['pin'])
    def count_events(c):
        pin=next(x for x in cases if x['case_id']==c)['counts']
        event('PINNED_INPUT_READ',kind='counts',case_id=c,bytes=pin['bytes'],sha256=pin['sha256'])
        event('COUNT_GZIP_TRAVERSAL',case_id=c,role='fit' if c in V.FIT else 'held')
    for c in V.FIT:count_events(c)
    selection={};cores={a:[] for a in V.ARMS}
    def fit(arm,index,held,train,p):
        fid=arm+'__c'+str(index)+'__'+(held or 'final');engine=V.ENGINES[arm]
        core=dict(control=controls[arm][index],case_ids=list(train),patient_ids=[patients[c] for c in train],gene_ids=genes,
                  expected_feature_identity=basis,model_constructions=1,bank_constructions=1,posterior_count=0,
                  optimizer_attempts=1,optimizer_executed=1,optimizer_committed=1,latest_finite_state=True,status='max_steps')
        if arm!='softplus_direct':
            core.update({k:0 for k in V.COUNTERS[6:]})
            solver='factor_bp' if arm.endswith('_bp') else 'profile';ref=arm!='psd_direct_profile'
            state=dict(state_id=0,kind='invented_saved_initial',step=0,solver=solver)
            gap=.01 if engine=='psd_profile' else None
            diag=dict(objective=1.,on_native_raw_mse=2. if ref else None,off_native_raw_mse=1.,
                mixture_native_raw_mse=1.8 if ref else 1.,mean_head_gap=gap,head_gap=gap,min_eigenvalue=1.,
                state_provenance=state,raw_mse_denominator='original patient observed entries before mode duplication',
                reference_on_weight=.8 if ref else 0.,head_status='max_steps' if gap is not None else None,
                head_certificate='invented conditional certificate' if gap is not None else None,
                head_gap_status='saved_finite_conditional_bound' if gap is not None else 'unknown')
            core.pop('expected_feature_identity')
            core.update(schema='virtualst.native_psd.fit.v001',feature_identity=basis,elapsed_seconds=.01,
                seconds_limit=1.,failure=None,solver=solver,reference_enabled=ref,
                latest_complete_state=True,last_diagnostics=diag,latest_state=state,diagnostic_status='saved_before_deadline',
                unknown_diagnostics=[] if gap is not None else ['mean_head_gap: no factorized BP certificate'],
                optimizer_constructions=1 if solver=='factor_bp' else 0,head_spectral_setup_calls=0,
                head_reports=[],outer_history=[],adam_history=[dict(step=0,committed=True)] if solver=='factor_bp' else [],
                original_observed_per_patient={patients[c]:48 for c in train},original_observed_entries=len(train)*48,
                count_units=dict(adapter_forwards='one AtomicCase encode call',
                                 moment_compilations='one case/mode compile_moments call',
                                 reference_cache_builds='one case reference_values call'),
                reference_cache_builds=len(train) if ref else 0,outer_or_scientific_optimum_claim=False)
            dim=4 if ref else 3
            core['initialization']=dict(theta0_sha256='a'*64,Q_initial_sha256=('b' if ref else 'c')*64,
                                        full_rank=True,dimension=dim,factor_shape=[3,dim,dim],seed=20261017)
            if engine=='psd_profile':
                hr=dict(status='max_steps',attempted_iterations=1,executed_spectral_proposals=1,committed_iterations=1,
                    restarts=0,objective_normalizer=3,initial_objective=1.,objective=1.,elapsed_seconds=.01,seconds_limit=1.,
                    normalized_head_gap_upper=.01,certificate='invented conditional certificate',outer_or_scientific_optimum_claim=False)
                core.update(optimizer_attempts=0,optimizer_executed=0,optimizer_committed=0,head_solve_calls=1,
                    head_attempted_iterations=1,head_spectral_proposals=1,head_committed_iterations=1,
                    head_spectral_setup_calls=4,head_reports=[dict(reason='invented',status='returned',report=hr)])
        wrapper=dict(fit_id=fid,card_id=cid,arm_id=arm,engine=engine,control_index=index,held_case_id=held,
                     train_case_ids=list(train),panel_identity=p['identity'],report=core)
        path='fit_runs/'+fid+'.json';write(root/path,wrapper);cores[arm].append(core)
        event('FIT_STARTED',**{k:v for k,v in wrapper.items() if k not in ('card_id','report')})
        event('FIT_RETURNED',fit_id=fid,arm_id=arm,engine=engine,report_path=path,status=core['status'])
        return path
    for arm in V.ARMS:
        folds=[]
        for k in range(2):
            for held in V.FIT:
                train=[c for c in V.FIT if c!=held];p=panel(train,genes,patients)
                folds.append(dict(control_index=k,held_case_id=held,train_case_ids=train,panel=p,raw_mse=1.+k,
                                  fit_report_path=fit(arm,k,held,train,p)))
        selection[arm]=dict(folds=folds,candidate_risks=[1.,2.],selected_index=0,selected_control=controls[arm][0])
    for arm in V.ARMS:selection[arm]['final_fit_report']=fit(arm,0,None,list(V.FIT),final_panel)
    for arm in V.ARMS[1:]:
        mp=root/'models'/arm/'metadata.json';meta=load(mp);core=cores[arm][-1]
        meta['fit_metadata']={k:core[k] for k in ('status','failure','control','solver','latest_finite_state',
                                               'last_diagnostics','elapsed_seconds','seconds_limit')};write(mp,meta)
        files=sorted([V.file_pin(x,root) for x in mp.parent.iterdir()],key=lambda x:x['path'])
        models[arm].update(files=files,identity=V.digest(files))
    write(root/'selection.json',selection)
    summary=dict(fit_started=36,fit_returned=36,selected_states=4,deployment_model_reloads=4,panel_constructions=5,
                 fitting_original_count_reads=4,held_original_count_reads=4,scientific_fit_calls=36 if mode=='actual' else 0,
                 by_arm={a:{k:sum(r[k] for r in rr) if all(k in r for r in rr) else None for k in V.COUNTERS} for a,rr in cores.items()},
                 missing_counters='null means unavailable, never inferred as zero')
    write(root/'fitting_summary.json',summary)
    predictions={};means={};pred_dir=root/'predictions';pred_dir.mkdir()
    for j,arm in enumerate(V.ARMS):
        event('DEPLOYMENT_MODEL_RELOADED',arm_id=arm,model_identity=models[arm]['identity'])
        for c in V.HELD:
            mean=np.full((32,3),2.-j*.2);means[arm+'/'+c]=mean
            meta=dict(schema='virtualst.native_psd.prediction.v001',card_id=cid,arm_id=arm,case_id=c,
                      model_identity=models[arm]['identity'],panel_identity=final_panel['identity'],feature_identity=features[c]['feature_identity'],
                      units='expected_observed_native_count',backbone_adapted=False)
            path=pred_dir/(arm+'__'+c+'.npz')
            np.savez(path,mean=mean,support_ids=np.asarray(plans[c]['support_ids']),gene_ids=np.asarray(genes),metadata_json=np.asarray(V.canonical(meta).decode()))
            pin=V.file_pin(path,root)
            if absolute_seal:pin['path']=str(path)
            predictions[arm+'/'+c]=pin;event('PREDICTION_SAVED',arm_id=arm,case_id=c,pin=pin)
    seal=identity(dict(schema='virtualst.fusion.prediction_seal.v001',card_id=cid,predictions=predictions))
    write(root/'prediction_seal.json',seal);event('PREDICTION_SEALED',seal_identity=seal['identity'])
    per_case=[]
    for c in V.HELD:
        write(root/('held_read_'+c+'.json'),dict(card_id=cid,case_id=c,seal_identity=seal['identity'],state='RESERVED_ONCE_BEFORE_ORIGINAL_READ'))
        count_events(c);y=np.ones((32,3));observed=np.ones((32,3),dtype=bool);observed[0,0]=False;y[0,0]=np.nan
        tm=dict(schema='virtualst.native_psd.truth.v001',card_id=cid,case_id=c,source_key='invented_source_'+c,
                input_counts_sha256=next(x for x in cases if x['case_id']==c)['counts']['sha256'],seal_identity=seal['identity'])
        path=root/'truth'/(c+'.npz');path.parent.mkdir(exist_ok=True)
        np.savez(path,counts=y,observed=observed,support_ids=np.asarray(plans[c]['support_ids']),gene_ids=np.asarray(genes),metadata_json=np.asarray(V.canonical(tm).decode()))
        event('HELD_TRUTH_SAVED',case_id=c,pin=V.file_pin(path,root));mses={}
        for arm in V.ARMS:
            error=means[arm+'/'+c][observed]-y[observed];sse=float(error@error);mse=sse/int(observed.sum());mses[arm]=mse
            write(root/'scores'/(arm+'__'+c+'.json'),dict(card_id=cid,arm_id=arm,case_id=c,n_observed=int(observed.sum()),sse=sse,mse=mse))
        per_case.append(dict(case_id=c,mse=mses))
    aggregate=dict(card_id=cid,per_case=per_case,primary=V.contrast(per_case,'psd_reference_profile','softplus_direct',primary=True),
            comparisons={k:V.contrast(per_case,a,b) for k,a,b in (
                ('psd_direct_vs_softplus','psd_direct_profile','softplus_direct'),('reference_vs_psd_direct','psd_reference_profile','psd_direct_profile'),
                ('profile_vs_factor_bp','psd_reference_profile','psd_reference_bp'))},scope=scope)
    runtime=dict(card_id=cid,elapsed_seconds=1.,own_RSS_peak_bytes=100,cuda_peak_allocated_bytes=0,
                 new_base_model_constructions=0,new_image_decodes=0,pure_H_cache_parent=card['cache_parent'])
    write(root/'aggregate.json',aggregate);write(root/'runtime.json',runtime)
    write(root/'finalresult.json',dict(schema='virtualst.native_psd.result.v001',status='COMPLETE',mode=mode,card_id=cid,
            source_digest=card['source_digest'],panel_identity=final_panel['identity'],models=models,features=features,
            aggregate=aggregate,fitting_summary=summary,runtime=runtime))
    write(root/'supervisor_result.json',dict(schema='virtualst.native_psd.supervisor.v001',card_id=cid,status='PASS',exit_code=0,
            wall_cap_exceeded=False,RSS_cap_exceeded=False,GPU_cap_exceeded=False,elapsed_seconds=1.,process_tree_RSS_peak_bytes=100))
    event('RESULT_SAVED',status='COMPLETE')
    (root/'events.jsonl').write_text(''.join(json.dumps(e,sort_keys=True)+'\n' for e in events),encoding='utf-8')
    return card


class SavedCheckerTests(unittest.TestCase):
    def setUp(self):
        scratch=ROOT/'work/research_hub_20261016/native_psd_checker_v001/test_scratch'
        scratch.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=scratch);self.root=Path(self.temp.name)/'invented';make_saved(self.root)
    def tearDown(self):self.temp.cleanup()
    def check(self):return V.verify(self.root,mode='constructed')
    def test_full_invented_saved_contract(self):
        result=self.check();self.assertEqual(result['status'],'PASS');self.assertEqual(result['saved_fit_reports_verified'],36)
        self.assertEqual((result['models_constructed'],result['fits'],result['original_inputs_opened']),(0,0,0))
        self.assertIn('invented',result['limitation'])
        self.assertNotIn('torch',sys.modules)
    def test_actual_is_not_constructed(self):
        with self.assertRaises(ValueError):V.verify(self.root)
    def test_actual_supervisor_requires_terminal_pass_and_all_caps(self):
        s=load(self.root/'supervisor_result.json');c=load(self.root/'card.json')
        V._supervisor(s,c['card_id'],c['limits'])
        for key in ('wall_cap_exceeded','RSS_cap_exceeded','GPU_cap_exceeded'):
            bad=dict(s);bad.pop(key)
            with self.assertRaisesRegex(ValueError,'caps'):V._supervisor(bad,c['card_id'],c['limits'])
        s['status']='RUNNING'
        with self.assertRaisesRegex(ValueError,'terminal PASS'):V._supervisor(s,c['card_id'],c['limits'])
    def test_missing_fit(self):
        next((self.root/'fit_runs').glob('*.json')).unlink()
        with self.assertRaises(ValueError):self.check()
    def test_wrong_typed_engine(self):
        p=next((self.root/'fit_runs').glob('psd_direct*.json'));o=load(p);o['engine']='softplus_adam';write(p,o)
        with self.assertRaisesRegex(ValueError,'engine'):self.check()
    def test_minimum_risk_selection(self):
        p=self.root/'selection.json';o=load(p);o['softplus_direct']['selected_index']=1;write(p,o)
        with self.assertRaisesRegex(ValueError,'minimum-risk'):self.check()
    def test_source_count_unknown_is_not_zero(self):
        p=self.root/'fitting_summary.json';o=load(p);o['by_arm']['softplus_direct']['head_solve_calls']=0;write(p,o)
        f=self.root/'finalresult.json';result=load(f);result['fitting_summary']=o;write(f,result)
        with self.assertRaisesRegex(ValueError,'counter'):self.check()
    def test_feature_byte_pin(self):
        p=self.root/'features'/'A1.npz';p.write_bytes(p.read_bytes()+b'x')
        with self.assertRaises(ValueError):self.check()
    def test_score_recomputed_on_observed_entries(self):
        p=self.root/'scores'/'psd_reference_profile__E1.json';o=load(p);o['mse']+=.1;write(p,o)
        with self.assertRaisesRegex(ValueError,'MSE'):self.check()
    def test_event_barrier(self):
        p=self.root/'events.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()]
        seal=next(x for x in rows if x['event']=='PREDICTION_SEALED');rows.remove(seal);rows.insert(0,seal)
        for i,e in enumerate(rows):e.update(seq=i,elapsed_s=i/100)
        p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        with self.assertRaisesRegex(ValueError,'before seal'):self.check()
    def test_duplicate_json_key(self):
        p=self.root/'lease.json';p.write_text('{"pid":1,"pid":2}')
        with self.assertRaisesRegex(ValueError,'Duplicate JSON'):self.check()
    def test_npz_object_rejected_without_pickle(self):
        p=self.root/'bad.npz';np.savez(p,x=np.asarray([object()],dtype=object))
        with self.assertRaisesRegex(ValueError,'Unsafe NPY'):V._archive(p)
    def test_npz_shape_bomb_rejected_before_allocation(self):
        import io
        p=self.root/'bomb.npz';b=io.BytesIO();np.lib.format.write_array_header_1_0(b,dict(shape=(2**40,),fortran_order=False,descr='<f8'))
        with zipfile.ZipFile(p,'w') as z:z.writestr('x.npy',b.getvalue())
        with self.assertRaisesRegex(ValueError,'payload/header'):V._archive(p)
    def test_relocated_absolute_seal_only_reads_mirror(self):
        other=Path(self.temp.name)/'original';make_saved(other,absolute_seal=True)
        mirror=Path(self.temp.name)/'mirror';shutil.copytree(other,mirror);shutil.rmtree(other)
        self.assertEqual(V.verify(mirror,mode='constructed',original_output_root=other)['status'],'PASS')
        with self.assertRaises(ValueError):V.verify(mirror,mode='constructed')
    def test_path_escape_and_zero_reference(self):
        with self.assertRaises(ValueError):V._path(self.root,'../external')
        rows=[dict(case_id=c,mse=dict(a=0.,b=0.)) for c in V.HELD]
        self.assertEqual(V.contrast(rows,'a','b',primary=True)['status'],'UNKNOWN')
    def test_primary_strict_minimum_and_target(self):
        for mse,status in ((80.,'BELOW_MINIMUM'),(79.,'ABOVE_MINIMUM'),(70.,'TARGET_MET')):
            rows=[dict(case_id=c,mse=dict(a=mse,b=100.)) for c in V.HELD]
            self.assertEqual(V.contrast(rows,'a','b',primary=True)['status'],status)
    def test_rehashed_model_array_manifest_is_checked(self):
        p=self.root/'models'/'psd_reference_profile'/'metadata.json';meta=load(p)
        meta['arrays']['model.Q.npy']['data_sha256']='0'*64;write(p,meta)
        final=self.root/'finalresult.json';obj=load(final);files=obj['models']['psd_reference_profile']['files']
        files[:]=[V.file_pin(self.root/f['path'],self.root) for f in files]
        obj['models']['psd_reference_profile']['identity']=V.digest(files);write(final,obj)
        with self.assertRaisesRegex(ValueError,'array manifest'):self.check()
    def test_psd_profile_adam_work_rejected(self):
        p=next((self.root/'fit_runs').glob('psd_direct*.json'));obj=load(p)
        obj['report'].update(optimizer_attempts=1,optimizer_executed=1,optimizer_committed=1,
                             adam_history=[dict(step=0,committed=True)]);write(p,obj)
        with self.assertRaisesRegex(ValueError,'zero Adam'):self.check()
    def test_risk_diagnostic_mixture_rejected(self):
        p=next((self.root/'fit_runs').glob('psd_reference_profile*.json'));obj=load(p)
        obj['report']['last_diagnostics']['mixture_native_raw_mse']=999.;write(p,obj)
        with self.assertRaisesRegex(ValueError,'raw-risk mixture'):self.check()
    def test_held_read_before_seal_rejected(self):
        p=self.root/'events.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()]
        row=next(x for x in rows if x['event']=='PINNED_INPUT_READ' and x.get('kind')=='counts' and x['case_id']=='E1')
        rows.remove(row);rows.insert(0,row)
        for i,e in enumerate(rows):e.update(seq=i,elapsed_s=i/100)
        p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
        with self.assertRaisesRegex(ValueError,'Held RNA before'):self.check()


class ScopeModeTests(unittest.TestCase):
    def scope(self,cohort):
        return dict(cohort=cohort,fit_cases=list(V.FIT),held_cases=list(V.HELD),fit_supports=16,
            score_supports=32,genes=3,independent_confirmation=False,full_pixel_adaptation=False,
            fine_resolution_truth=False,data_efficiency_curve=False,joint_auxiliary_fitted=False)
    def test_explicit_invented_scope_allowed_constructed(self):
        s=self.scope('invented_computational_fixture')
        V._check_scope(s,dict(scientific_scope=s),['a','b','c'],'constructed')
    def test_actual_scope_stays_strict(self):
        s=self.scope('invented_computational_fixture')
        with self.assertRaisesRegex(ValueError,'scope differs'):
            V._check_scope(s,dict(scientific_scope=s),['a','b','c'],'actual')
        s=self.scope('HER2ST_one_repeatedly_adaptive_cohort')
        V._check_scope(s,dict(scientific_scope=s),['a','b','c'],'actual')
    def test_scope_claims_and_counts_not_relaxed(self):
        s=self.scope('invented_computational_fixture');s['independent_confirmation']=True
        with self.assertRaisesRegex(ValueError,'Unsupported'):
            V._check_scope(s,dict(scientific_scope=s),['a','b','c'],'constructed')


if __name__=='__main__':unittest.main()
