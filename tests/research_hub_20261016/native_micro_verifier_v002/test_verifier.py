"""Literal saved-file micro fixtures; no production runner or learning calls."""
import copy
import importlib.util
import json
import io
import zipfile
from pathlib import Path
import sys
import unittest
import uuid

import numpy as np

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('saved_micro_verifier',
    REPO / 'tools/research_hub_20261016/verify_native_micro_v002.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
sys.path.insert(0, str(REPO / 'src'))
from virtualst import he_st_native_scoring_v001 as scoring


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(v.canonical(value))


class Fixture:
    def __init__(self):
        self.root = v.FIXTURE_ROOT / 'primitive_fixtures' / ('run_' + uuid.uuid4().hex)
        self.out = self.root / 'saved'
        self.out.mkdir(parents=True)
        literal = self.root / 'literal_source.py'
        literal.write_text('# handwritten\n')
        panel = dict(gene_ids=['literal-gene-a', 'literal-gene-b'], metadata_pin={
            'path': 'unavailable/panel.json', 'bytes': 1, 'sha256': 'a' * 64})
        panel['identity'] = v.digest(panel)
        limits = dict(v.safe.DEFAULT_LIMITS, max_supports=2048, first_cuda_seconds=180,
            CUDA_peak_allocated_bytes=1024**3, fit_wall_seconds_per_arm=300, total_wall_seconds=2400)
        proposal = dict(arms=[dict(id=arm, arm='profile' if 'profile' in arm else 'mil',
            adapt_late=arm.startswith('adapted'), token_retention='patch') for arm in v.safe.ARM_IDS],
            model_proposal=dict(seed=20261017, K=8, hidden=64), bp_proposal={'max_updates':64},
            observed_proposal={'max_outer':12}, primary=dict(target_percent=30,
                minimum_useful_percent_strictly_greater_than=20, hard_case_win_requirement=None,
                strongest_internal_primary_veto=False))
        cases = []
        for case in v.CASES:
            count = 20 if case in v.FIT_CASES else 40
            cases.append(dict(case_id=case, role='fit' if case in v.FIT_CASES else 'score',
                source_key='literal-source-' + case, width=10000, height=10000, window_side=2,
                expected_support_count=count, selection_rows=count, orientation=1,
                **{kind: dict(path='unavailable/' + case + '/' + kind, bytes=1, sha256='b' * 64)
                   for kind in ('image', 'selection', 'counts')}))
        self.base = dict(schema='virtualst.native_execution_card.v001', mode='fixture', cases=cases,
            panel=panel, limits=limits, proposal=proposal, needs=[], host={'literal':'host'},
            resource_refs=[], runtime_expected={'literal':'runtime'}, assay='literal', support='native',
            source_pins=[self.external_pin(literal)], output_relative='unavailable/stage0/output',
            fixture_root=self.root.relative_to(REPO).as_posix())
        config_path = self.root / 'micro_config_v002.json'
        write(config_path, dict(schema='virtualst.native_micro_configuration.v002',
            validation_policy_id=v.POLICY_ID, training_method_id=v.METHOD_ID, audit_reserve_seconds=10,
            image_metric={'fusion':.001, 'late':.00001}))
        policy_path = self.root / 'REPAIR_POLICY_v002.md'
        policy_path.write_text('# Invented NEW verifier fixture policy\n', encoding='utf-8')
        self.base['source_pins'].extend([self.external_pin(policy_path), self.external_pin(config_path)])
        self.base['policy_pin'], self.base['config_pin'] = self.external_pin(policy_path), self.external_pin(config_path)
        source_paths = set(v.FROZEN_TRAINING)
        source_paths.update('src/' + module.replace('.', '/') + '.py' for module in v.SELECTED_SOURCE_MODULES)
        source_paths.update(p.relative_to(REPO).as_posix() for prefix in
            ('src/virtualst/he_st_native_micro_v002', 'src/virtualst/he_st_native_solver_v001')
            for p in (REPO / prefix).glob('*.py'))
        for ref in sorted(source_paths):
            target=self.root/ref;target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes((REPO/ref).read_bytes())
            self.base['source_pins'].append(self.external_pin(target))
        self.base['source_digest'] = v.digest(self.base['source_pins'])
        self.base['card_id'] = v.digest(self.base)
        base_path = self.root / 'base_card.json'
        write(base_path, self.base)
        stage0_dir = self.root / 'historical_stage0'
        saved_card_path = stage0_dir / 'card.json'
        write(saved_card_path, self.base)
        receipt = dict(schema='virtualst.native_execution_CUDA_interface.v001', status='PASS',
            calls=dict(base_loads=2, prefix_pairs=2, late_pairs=2, backward_calls=1,
                       optimizer_updates=0, biological_RNA_reads=0), token_shape=[2,197,768],
            CPU64_head=True, frozen_prefix_gradient_tensors=0, old_probe_invoked=False,
            actual_fit_mean_initialization_used=False, complete_forward_features_calls=0,
            full_backbone_equivalent_window_pairs=2, elapsed_seconds=1., CUDA_peak_allocated_bytes=1024,
            reload_max_absolute_error=0., gradient_l1={name:1. for name in
                ('local_tokens','mapped_context_tokens','late_attention','late_mlp','final_norm')})
        receipt_path = stage0_dir / 'cuda_interface/result.json'
        write(receipt_path, receipt)
        terminal = dict(schema='virtualst.native_execution_result.v001', status='PASS_STAGE', mode='fixture',
            card_id=self.base['card_id'], source_digest=self.base['source_digest'], panel_identity=panel['identity'],
            card=dict(self.external_pin(saved_card_path), path='card.json', kind='card', card_id=self.base['card_id']),
            cuda=receipt)
        terminal_path = stage0_dir / 'finalresult.json'
        write(terminal_path, terminal)
        supervisor = dict(schema='virtualst.native_execution_supervisor.v001', status='PASS', mode='fixture',
                          card_id=self.base['card_id'], child_launches=1, exit_code=0, kill_reason=None)
        supervisor_path = stage0_dir / 'supervisor_result.json'
        write(supervisor_path, supervisor)
        stage0 = dict(status='PASS_STAGE', evidence_kind='REUSED_PASSED_STAGE0',
            result_pin=self.external_pin(terminal_path), card_pin=self.external_pin(saved_card_path),
            base_card_pin=self.external_pin(base_path), receipt_pin=self.external_pin(receipt_path),
            supervisor_pin=self.external_pin(supervisor_path), base_card_id=self.base['card_id'],
            cuda=receipt, host=self.base['host'], runtime_expected=self.base['runtime_expected'], resource_refs=[],
            core_source_digest=self.base['source_digest'], core_source_pins=self.base['source_pins'],
            **{'raw_' + name + '_json': path.read_text() for name, path in
                [('card',saved_card_path),('result',terminal_path),('receipt',receipt_path),('supervisor',supervisor_path)]})
        plan = dict(schema='virtualst.native_micro_support_plan.v001', seed=20261017,
                    base_card_id=self.base['card_id'], fit_supports=16, score_supports=32, cases=[])
        for case in cases:
            cid, count = case['case_id'], case['selection_rows']
            ids = [cid + '-literal-' + str(i) for i in range(count)]
            centers = [[float(i * 10 + 1), 1.] for i in range(count)]
            size = 16 if cid in v.FIT_CASES else 32
            ranked = sorted(range(count), key=lambda i: v.digest([20261017,cid,i,ids[i]]))[:size]
            selected = sorted(ranked)
            plan['cases'].append(dict(case_id=cid, selection=case['selection'], full_support_ids=ids,
                full_centers_xy=centers, ranked_indices=ranked, selected_indices=selected,
                support_ids=[ids[i] for i in selected], centers_xy=[centers[i] for i in selected],
                original_selection_rows=count))
        plan_path = self.root / 'original_support_plan.json'
        write(plan_path, plan)
        embedded = dict(plan, identity=v.digest(plan), metadata_pin=self.external_pin(plan_path))
        micro_cases = []
        for case, row in zip(cases, plan['cases']):
            micro_cases.append(dict(case, original_selection_rows=row['original_selection_rows'],
                                   expected_support_count=len(row['support_ids']), selection_rows=len(row['support_ids'])))
        micro_proposal = copy.deepcopy(proposal)
        micro_proposal['arms'] = [a for a in micro_proposal['arms'] if a['id'] in v.ARM_IDS]
        micro_proposal.update(schema='virtualst.native_micro_proposal.v002',method_id=v.METHOD_ID,
            training_method_id=v.METHOD_ID,audit_reserve_seconds=10,validation_policy_id=v.POLICY_ID,
            image_metric={'fusion':.001,'late':.00001})
        self.card = dict(self.base, schema='virtualst.native_micro_card.v002', experiment_kind=v.EXPERIMENT_KIND,
            cases=micro_cases, proposal=micro_proposal, stage0=stage0, support_plan=embedded,
            source_pins=self.base['source_pins'] + [self.external_pin(base_path), self.external_pin(plan_path)],
            output_relative=self.out.relative_to(REPO).as_posix())
        self.card.update(method_id=v.METHOD_ID,training_method_id=v.METHOD_ID,policy_id=v.POLICY_ID)
        self.card.pop('card_id')
        self.card['source_digest'] = v.digest(self.card['source_pins'])
        self.card['card_id'] = v.digest(self.card)
        self.expected = self.root / 'expected_card.json'
        write(self.expected, self.card)
        self.models, self.predictions, self.truths, self.scores, self.events = {}, {}, {}, {}, []
        card_ref = self.json('card.json', self.card, 'card')
        plan_ref = self.json('support_plan.json', embedded, 'support_plan')
        self.event('STARTED',card_id=self.card['card_id'],mode='fixture',experiment_kind='native_micro_v002')
        self.event('ALL_SUPPORT_PLANS_SEALED',support_plan_sha256=plan_ref['sha256'])
        self.cuda = dict(status='PASS',evidence_kind='CONSTRUCTED_REUSED_STAGE0',stage0=stage0,new_stage0_model_calls=0)
        self.event('CUDA_PASSED',details=self.cuda)
        for arm in v.ARM_IDS:
            files, details = self.selected_files(arm)
            model = dict(self.ancestry('model',arm=arm),fitting_case_ids=list(v.FIT_CASES),status='MAX_STEPS',
                         state_valid=True,optimization_limited=True,artifact_files=files,details=details)
            self.models[arm] = self.json('models/'+arm+'/manifest.json',model,'model',arm_id=arm)
            self.event('MODEL_SEALED',arm_id=arm,status='MAX_STEPS')
        means = {case:{} for case in v.SCORE_CASES}
        for ai,arm in enumerate(v.ARM_IDS):
            for case in v.SCORE_CASES:
                means[case][arm] = np.full((32,2),.25*(ai+1),dtype=np.float64)
                data = self.arrays('predictions/'+case+'/'+arm+'.npz',{'mean':means[case][arm]})
                data.update(shape=[32,2],dtype='float64')
                value = dict(self.ancestry('prediction',case,arm),**self.metadata(case),data=data)
                self.predictions.setdefault(case,{})[arm] = self.json('predictions/'+case+'/'+arm+'.json',value,
                    'prediction',case_id=case,arm_id=arm)
                self.event('PREDICTION_SEALED',case_id=case,arm_id=arm)
        refs = [self.models[arm] for arm in v.ARM_IDS] + [self.predictions[case][arm]
                for case in v.SCORE_CASES for arm in v.ARM_IDS]
        self.seal = dict(schema='virtualst.native_micro_seal.v002',card_id=self.card['card_id'],
            source_digest=self.card['source_digest'],panel_identity=panel['identity'],card=card_ref,support_plan=plan_ref,
            models=self.models,predictions=self.predictions,gate_identity=v.digest({'references':refs,'support_plan':embedded}),
            held_counts_opened=False,expected_arms=list(v.ARM_IDS),expected_prediction_count=12)
        seal_ref = self.json('seal.json',self.seal,'seal')
        self.event('ALL_PREDICTIONS_SEALED',seal_sha256=seal_ref['sha256'])
        score_rows = []
        for case in v.SCORE_CASES:
            self.event('HELD_COUNTS_OPENED',case_id=case)
            Y,M = np.ones((32,2),dtype=np.float64),np.ones((32,2),dtype=np.bool_)
            Y[0,0]=0.;Y[-1,-1]=np.nan;M[-1,-1]=False
            data = self.arrays('truth/'+case+'.npz',{'Y':Y,'M':M})
            data.update(shape=[32,2],dtypes={'Y':'float64','M':'bool'})
            value = dict(self.ancestry('truth',case),**self.metadata(case),data=data,
                source_count_ref=next(c['counts'] for c in self.card['cases'] if c['case_id']==case))
            self.truths[case]=self.json('truth/'+case+'.json',value,'truth',case_id=case)
            self.event('TRUTH_SEALED',case_id=case)
            row=self.metadata(case)
            score=scoring.score_case(case,Y,M,means[case],support_ids=row['support_ids'],gene_ids=row['gene_ids'],
                source_key=row['source_key'],expected_arms=v.ARM_IDS,neighbor_pairs=row['neighbor_pairs'])
            self.scores[case]=self.json('scores/'+case+'.json',score,'score',case_id=case)
            score_rows.append(score);self.event('SCORED',case_id=case)
        aggregate=scoring.aggregate_scores(score_rows,candidate_arm=v.CANDIDATE_ARM,primary_arm=v.PRIMARY_ARM,
            expected_case_ids=v.SCORE_CASES,expected_arms=v.ARM_IDS)
        aggregate_ref=self.json('aggregate.json',aggregate,'aggregate')
        self.event('COMPLETE',status='PASS')
        self.result=dict(schema='virtualst.native_micro_result.v002',status='PASS',card_id=self.card['card_id'],
            source_digest=self.card['source_digest'],panel_identity=panel['identity'],mode='fixture',card=card_ref,
            support_plan=plan_ref,cuda=self.cuda,seal=seal_ref,models=self.models,predictions=self.predictions,
            truths=self.truths,case_scores=self.scores,aggregate=aggregate_ref,expected_arms=list(v.ARM_IDS),
            scientific_scope='Adaptive sampled-support micro only')
        self.save_events()

    def selected_files(self, arm):
        directory = 'deployment/' + arm + '/'
        profile = 'profile' in arm
        names = ({'head.alpha':np.ones(65,dtype=np.float64),
                  'head.W':np.ones((65,8),dtype=np.float64),
                  'head.eta':np.ones((8,2),dtype=np.float64)} if profile else
                 {'head.D':np.ones((65,2),dtype=np.float64)})
        names.update({'encoder.backbone.blocks.11.literal':np.ones(1,dtype=np.float32),
                      'encoder.backbone.norm.literal':np.ones(1,dtype=np.float32),
                      'encoder.fusion.literal':np.ones(1,dtype=np.float32)})
        entries = []
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_STORED) as archive:
            for index, (name, array) in enumerate(names.items()):
                stream = io.BytesIO(); np.save(stream,array,allow_pickle=False); raw=stream.getvalue()
                member=f'tensor_{index:03d}.npy'; archive.writestr(member,raw)
                entries.append(dict(name=name,member=member,shape=list(array.shape),dtype=array.dtype.name,
                    npy_bytes=len(raw),sha256=v.hashlib.sha256(raw).hexdigest()))
        archive_path=self.out/(directory+'state.npz');archive_path.parent.mkdir(parents=True,exist_ok=True)
        archive_path.write_bytes(buffer.getvalue())
        archive_ref=self.external_pin(archive_path);archive_ref['path']=directory+'state.npz'
        base,transform={'kind':'constructed_no_base_load'},{'kind':'invented_transform'}
        arm_config=next(a for a in self.card['proposal']['arms'] if a['id']==arm)
        source={module:next(p['sha256'] for p in self.card['source_pins']
            if p['path']==self.card['fixture_root']+'/src/'+module.replace('.','/')+'.py') for module in v.SELECTED_SOURCE_MODULES}
        effective=v._effective_sources(self.card,'constructed_fixture')
        policy,config=v._policy_config_pins(self.card,'constructed_fixture')
        metadata=dict(schema='virtualst.native_learner.h_only.v001',architecture=dict(
            schema='virtualst.native_learner.model.v001',arm=arm_config['arm'],gene_ids=self.card['panel']['gene_ids'],
            K=8,seed=20261017,feature_width=65,head_dtype='float64',head_device='cpu',
            encoder=dict(base_reference=base,transform=transform,adapt_late=arm_config['adapt_late'],
                token_retention='patch',execution_kind='constructed_cpu',image_device='cpu',hidden=64,seed=20261017)),
            base_reference=base,transform=transform,source_identity=dict(
                protocol='global_native_selected_image_cpu64_head_v001',sha256_by_module=source),
            frozen_base_sha256=v.digest('invented-prefix'),backbone_identity={'constructed_fake':True},
            gene_panel_sha256=v.digest(self.card['panel']['gene_ids']),fit_ancestry=dict(
                config_sha256=self.card['card_id'],fit_id=arm,run_id=self.card['card_id'],
                method_id=v.METHOD_ID,evidence_kind='adaptive_engineering_verified_commit',seed=20261017,
                source_ids=[c['source_key'] for c in self.card['cases'] if c['case_id'] in v.FIT_CASES],
                source_pins=effective,config_refs=[policy,config]),
            deployment_inputs=['RGB_uint8','NEW_ImageBagGeometry'],
            archive=dict(file='state.npz',bytes=archive_ref['bytes'],sha256=archive_ref['sha256'],tensors=entries))
        metadata_ref=self.json(directory+'metadata.json',metadata)
        fence=dict(schema='virtualst.native_micro_fence.v002',kind='INITIAL_VERIFIED',epoch=1,verified=True,
            frozen_prefix_sha256=v.digest('invented-prefix'),source_identity_sha256=v.digest('invented-source'),
            input_identity_sha256=v.digest('invented-input'),cache_identity_sha256=v.digest('invented-cache'))
        fence['fence_id']=v.digest(fence)
        state=v.hashlib.sha256(b'virtualst.native_micro_selected_state.v002')
        for name,array in sorted(names.items()):
            state.update(v.canonical([name,array.dtype.name,list(array.shape)]));state.update(array.tobytes())
        commit=dict(schema='virtualst.native_micro_verified_commit.v002',kind='INITIAL_VERIFIED',step=0,
            verified=True,selected_state_sha256=state.hexdigest(),fence=fence,card_id=self.card['card_id'],
            arm_id=arm,source_digest=self.card['source_digest'],status='VERIFIED')
        commit['commit_id']=v.digest(commit)
        execution=dict(final_status='MAX_STEPS',candidate_status='VERIFIED',retained_verified_step=0,
            audit_reserve_seconds=10,executed_bp_updates=0,committed_bp_updates=0,
            committed_head_updates=0,committed_image_updates=0)
        provenance=dict(schema='virtualst.native_micro_training_provenance.v002',training_method_id=v.METHOD_ID,
            card_id=self.card['card_id'],arm_id=arm,source_digest=self.card['source_digest'],policy_id=v.POLICY_ID,
            policy_pin=policy,config_pin=config,effective_source_pins=effective,effective_source_digest=v.digest(effective),
            last_verified=commit,execution=execution,deployment_engine='virtualst.he_st_native_learner_v001',
            files={name:dict(path=leaf,bytes=ref['bytes'],sha256=ref['sha256']) for name,leaf,ref in
                [('metadata','metadata.json',metadata_ref),('state','state.npz',archive_ref)]})
        provenance_ref=self.json(directory+'training_provenance.json',provenance)
        details=dict(training_method_id=v.METHOD_ID,last_verified_commit_id=commit['commit_id'],last_verified_step=0,
            candidate_status='VERIFIED',audit_reserve_seconds=10,execution_counts=execution,
            last_verified_commit=commit,cap_explanation='Constructed initial VERIFIED checkpoint; no optimizer calls.')
        return [metadata_ref,archive_ref,provenance_ref],details

    def external_pin(self,path):
        blob=path.read_bytes()
        return dict(path=path.relative_to(REPO).as_posix(),bytes=len(blob),sha256=v.hashlib.sha256(blob).hexdigest())
    def json(self,relative,value,kind=None,**identity):
        path=self.out/relative;write(path,value);ref=self.external_pin(path);ref['path']=relative
        if kind is not None:ref.update(kind=kind,card_id=self.card['card_id'],**identity)
        return ref
    def arrays(self,relative,arrays):
        path=self.out/relative;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as stream:np.savez(stream,**arrays)
        ref=self.external_pin(path);ref['path']=relative;return ref
    def ancestry(self,kind,case=None,arm=None):
        row=dict(schema='virtualst.native_'+kind+'_artifact.v001',card_id=self.card['card_id'],
            source_digest=self.card['source_digest'],panel_identity=self.card['panel']['identity'])
        if case is not None:row['case_id']=case
        if arm is not None:row['arm_id']=arm
        return row
    def metadata(self,case):
        row=next(c for c in self.card['cases'] if c['case_id']==case)
        plan=next(p for p in self.card['support_plan']['cases'] if p['case_id']==case)
        ids,genes=plan['support_ids'],self.card['panel']['gene_ids']
        return dict(source_key=row['source_key'],support_ids=ids,gene_ids=genes,
            input_identity=v.digest(dict(card_id=self.card['card_id'],case=row,panel_identity=self.card['panel']['identity'],gene_ids=genes)),
            image_identity=v.digest(['literal image',case]),geometry_identity=v.digest(['literal geometry',case]),
            order_identity=v.digest([case,row['source_key'],ids,genes]),neighbor_pairs=[] if case=='E1' else [[0,1]])
    def event(self,stage,**fields):self.events.append(dict(stage=stage,elapsed_seconds=len(self.events)/100.,**fields))
    def save_events(self):
        path=self.out/'events.jsonl';path.write_bytes(b''.join(v.canonical(dict(index=i,**row))+b'\n' for i,row in enumerate(self.events)))
        ref=self.external_pin(path);ref.update(path='events.jsonl',kind='events',card_id=self.card['card_id'])
        self.result['events']=ref;self.result['costs']=dict(counts={'literal':1,'duration_seconds':.1},events=self.events,elapsed_seconds=1.)
        write(self.out/'finalresult.json',self.result)
    def verify(self):return v.verify_run(self.out,expected_card=self.expected,mode='constructed_fixture')

    def rewrite_model(self, arm, metadata_change=None, provenance_change=None, manifest_change=None):
        manifest=v.safe.read_json(self.out/self.models[arm]['path'])
        refs={Path(p['path']).name:p for p in manifest['artifact_files']}
        metadata=v.safe.read_json(self.out/refs['metadata.json']['path'])
        provenance=v.safe.read_json(self.out/refs['training_provenance.json']['path'])
        if metadata_change:metadata_change(metadata)
        metadata_ref=self.json(refs['metadata.json']['path'],metadata)
        provenance['files']['metadata']={k:metadata_ref[k] for k in ('bytes','sha256')}
        provenance['files']['metadata']['path']='metadata.json'
        if provenance_change:provenance_change(provenance)
        provenance_ref=self.json(refs['training_provenance.json']['path'],provenance)
        manifest['artifact_files']=[metadata_ref,refs['state.npz'],provenance_ref]
        if manifest_change:manifest_change(manifest,provenance)
        self.models[arm]=self.json('models/'+arm+'/manifest.json',manifest,'model',arm_id=arm)
        for row in self.events:
            if row['stage']=='MODEL_SEALED' and row['arm_id']==arm:row['status']=manifest['status']
        ordered=[self.models[a] for a in v.ARM_IDS]+[self.predictions[c][a] for c in v.SCORE_CASES for a in v.ARM_IDS]
        self.seal['gate_identity']=v.digest({'references':ordered,'support_plan':self.card['support_plan']})
        self.result['seal']=self.json('seal.json',self.seal,'seal')
        for row in self.events:
            if row['stage']=='ALL_PREDICTIONS_SEALED':row['seal_sha256']=self.result['seal']['sha256']
        self.save_events()


def mirror_provenance(manifest, provenance):
    commit,execution=provenance['last_verified'],provenance['execution']
    manifest['status']=execution['final_status']
    manifest['optimization_limited']=manifest['status'] not in ('PASS','CONVERGED')
    manifest['details'].update(last_verified_commit_id=commit['commit_id'],last_verified_step=commit['step'],
        last_verified_commit=copy.deepcopy(commit),candidate_status=execution['candidate_status'],
        audit_reserve_seconds=execution['audit_reserve_seconds'],execution_counts=copy.deepcopy(execution))


class V002ProvenanceTests(unittest.TestCase):
    def test_provenance_semantic_tamper_after_all_outer_pins_resealed(self):
        for key,value in (('training_method_id','native_execution_v001'),('card_id','a'*64),
            ('source_digest','b'*64),('policy_id','changed'),('effective_source_digest','c'*64)):
            fixture=Fixture()
            with self.subTest(key=key):
                fixture.rewrite_model(v.ARM_IDS[0],provenance_change=lambda p,k=key,x=value:p.__setitem__(k,x))
                with self.assertRaises(ValueError):fixture.verify()

    def test_new_metadata_method_source_and_h_only_namespace_are_checked(self):
        changes=[lambda m:m['fit_ancestry'].__setitem__('method_id','native_execution_v001'),
            lambda m:m['source_identity']['sha256_by_module'].__setitem__(next(iter(v.SELECTED_SOURCE_MODULES)),'c'*64),
            lambda m:m['deployment_inputs'].append('RNA'),
            lambda m:m['archive']['tensors'][-1].__setitem__('name','encoder.backbone.blocks.0.unselected')]
        for index,change in enumerate(changes):
            fixture=Fixture();fixture.rewrite_model(v.ARM_IDS[0],metadata_change=change)
            with self.subTest(index=index),self.assertRaises(ValueError):fixture.verify()

    def test_commit_and_fence_tamper_rejected_after_manifest_reseal(self):
        for kind in ('commit_id','fence_id','fence_verified','fence_kind','selected','prefix'):
            fixture=Fixture()
            def change(p):
                c=p['last_verified'];f=c['fence']
                if kind=='commit_id':c['commit_id']='a'*64
                elif kind=='fence_id':f['fence_id']='a'*64
                elif kind=='fence_verified':f['verified']=False
                elif kind=='fence_kind':f['kind']='BP_VERIFIED'
                elif kind=='selected':c['selected_state_sha256']='b'*64
                else:f['frozen_prefix_sha256']='b'*64
                if kind in ('fence_verified','fence_kind','prefix'):
                    f['fence_id']=v.digest({k:x for k,x in f.items() if k!='fence_id'})
                if kind!='commit_id':c['commit_id']=v.digest({k:x for k,x in c.items() if k!='commit_id'})
            fixture.rewrite_model(v.ARM_IDS[0],provenance_change=change,manifest_change=mirror_provenance)
            with self.subTest(kind=kind),self.assertRaises(ValueError):fixture.verify()

    def test_source_config_pin_and_exact_three_files_are_checked(self):
        for kind in ('source','config','drop','extra'):
            fixture=Fixture()
            if kind=='extra':
                (fixture.out/'deployment'/v.ARM_IDS[0]/'optimizer.json').write_text('{}')
            elif kind=='drop':
                fixture.rewrite_model(v.ARM_IDS[0],manifest_change=lambda m,p:m['artifact_files'].pop())
            else:
                def change(p):
                    if kind=='source':p['effective_source_pins']=p['effective_source_pins'][:-1];p['effective_source_digest']=v.digest(p['effective_source_pins'])
                    else:p['config_pin']=dict(p['config_pin'],sha256='b'*64)
                fixture.rewrite_model(v.ARM_IDS[0],provenance_change=change)
            with self.subTest(kind=kind),self.assertRaises(ValueError):fixture.verify()

    def test_unverified_cap_retains_initial_verified_archive_and_truthful_execution(self):
        fixture=Fixture()
        def cap(p):p['execution'].update(final_status='TIME_LIMIT',candidate_status='UNVERIFIED_CAP',executed_bp_updates=1)
        fixture.rewrite_model(v.ARM_IDS[0],provenance_change=cap,manifest_change=mirror_provenance)
        self.assertEqual(fixture.verify()['status'],'PASS')
        def false_commit(p):p['execution']['committed_bp_updates']=1
        fixture.rewrite_model(v.ARM_IDS[0],provenance_change=false_commit,manifest_change=mirror_provenance)
        with self.assertRaisesRegex(ValueError,'initial VERIFIED'):fixture.verify()

    def test_details_cannot_publish_a_provisional_commit_or_false_fence(self):
        for key,value in (('last_verified_step',1),('last_verified_commit_id','c'*64),('candidate_status','VERIFIED')):
            fixture=Fixture()
            def cap(p):p['execution'].update(final_status='TIME_LIMIT',candidate_status='UNVERIFIED_CAP',executed_bp_updates=1)
            def wrong(m,p):mirror_provenance(m,p);m['details'][key]=value
            fixture.rewrite_model(v.ARM_IDS[0],provenance_change=cap,manifest_change=wrong)
            with self.subTest(key=key),self.assertRaises(ValueError):fixture.verify()

    def test_positive_fixed_metric_and_ten_second_audit_reserve(self):
        for change in ({'image_metric':{'fusion':0.,'late':.00001}},
                       {'image_metric':{'fusion':.001,'late':.001}}, {'audit_reserve_seconds':11}):
            fixture=Fixture();card=copy.deepcopy(fixture.card)
            pin=card['config_pin'];path=REPO/pin['path'];config=v.safe.read_json(path);config.update(change);write(path,config)
            replacement=fixture.external_pin(path)
            card['source_pins']=[replacement if p['path']==pin['path'] else p for p in card['source_pins']]
            card['config_pin']=replacement
            with self.subTest(change=change),self.assertRaises(ValueError):v._configuration(card,'constructed_fixture')

    def test_saved_array_archive_content_digest_is_independent_of_zip_order(self):
        fixture=Fixture();arm=v.ARM_IDS[0]
        manifest=v.safe.read_json(fixture.out/fixture.models[arm]['path'])
        refs={Path(p['path']).name:p for p in manifest['artifact_files']}
        metadata=v.safe.read_json(fixture.out/refs['metadata.json']['path'])
        actual=v._selected_state_digest(store_path=refs['state.npz']['path'],metadata=metadata,output_root=fixture.out)
        provenance=v.safe.read_json(fixture.out/refs['training_provenance.json']['path'])
        self.assertEqual(actual,provenance['last_verified']['selected_state_sha256'])
        metadata['archive']['tensors'].reverse()
        self.assertEqual(actual,v._selected_state_digest(store_path=refs['state.npz']['path'],metadata=metadata,output_root=fixture.out))

    def test_old_loader_deployment_views_match_original_two_file_pins(self):
        fixture=Fixture()
        for arm in v.ARM_IDS:
            manifest=v.safe.read_json(fixture.out/fixture.models[arm]['path'])
            for ref in manifest['artifact_files']:
                leaf=Path(ref['path']).name
                if leaf=='training_provenance.json':continue
                target=fixture.out/'deployment_v001_views'/arm/leaf
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((fixture.out/ref['path']).read_bytes())
        # This bounded helper's actual branch requires all views; no actual-card gate is bypassed.
        store=v.safe.SavedStore(fixture.out,v.safe.DEFAULT_LIMITS)
        v._deployment_views(store,fixture.models,fixture.card,'actual')
        target=fixture.out/'deployment_v001_views'/v.ARM_IDS[0]/'metadata.json'
        target.write_bytes(target.read_bytes()+b' ')
        store=v.safe.SavedStore(fixture.out,v.safe.DEFAULT_LIMITS)
        with self.assertRaisesRegex(ValueError,'size/cap|tampering'):
            v._deployment_views(store,fixture.models,fixture.card,'actual')

    def test_precision_limited_is_explicit_v002_limited_status(self):
        fixture=Fixture();arm=v.ARM_IDS[-1]
        def change(p):p['execution'].update(final_status='PRECISION_LIMITED',candidate_status='REJECTED')
        fixture.rewrite_model(arm,provenance_change=change,manifest_change=mirror_provenance)
        self.assertEqual(fixture.verify()['status'],'PASS')


class MicroSavedVerifierTests(unittest.TestCase):
    def test_complete_three_arm_saved_micro_and_no_external_stage0_reopen(self):
        fixture=Fixture()
        for path in (fixture.root/'historical_stage0').rglob('*.json'):path.rename(path.with_suffix('.unavailable'))
        (fixture.root/'base_card.json').rename(fixture.root/'base_card.unavailable')
        report=fixture.verify()
        self.assertEqual((report['model_count'],report['prediction_count'],report['truth_count']),(3,12,4))
        self.assertEqual(report['original_inputs_opened'],0)
        self.assertEqual(report['scientific_scope'],'Adaptive sampled-support micro only')

    def test_default_actual_and_fixture_scope_are_strict(self):
        fixture=Fixture()
        with self.assertRaisesRegex(ValueError,'schema/mode'):v.verify_run(fixture.out,expected_card=fixture.expected)
        with self.assertRaisesRegex(ValueError,'owned work scope'):
            v.verify_run(REPO,expected_card=fixture.expected,mode='constructed_fixture')
        oversized=dict(fixture.card,padding='x'*(8*1024**2))
        with self.assertRaisesRegex(ValueError,'card JSON byte cap'):v._expected_card(oversized,'constructed_fixture')

    def test_large_embedded_stage0_event_line_remains_finitely_bounded(self):
        fixture=Fixture()
        fixture.cuda['bounded_detail']='x'*70000
        fixture.save_events()
        self.assertGreater(max(map(len,(fixture.out/'events.jsonl').read_bytes().splitlines())),65536)
        self.assertEqual(fixture.verify()['status'],'PASS')

    def test_support_hash_rank_order_and_integer_indices(self):
        fixture=Fixture()
        for label in ('rank','float','support','source'):
            card=copy.deepcopy(fixture.card);row=card['support_plan']['cases'][0]
            if label=='rank':row['ranked_indices'].reverse()
            elif label=='float':row['selected_indices'][0]=float(row['selected_indices'][0])
            elif label=='support':row['support_ids'].reverse()
            else:row['selection']=dict(row['selection'],sha256='d'*64)
            card['support_plan']['identity']=v.digest({k:x for k,x in card['support_plan'].items() if k not in ('identity','metadata_pin')})
            with self.subTest(label=label),self.assertRaises(ValueError):v.validate_support_plan(card)

    def test_raw_stage0_tamper_and_self_reported_pass_rejected(self):
        fixture=Fixture()
        for label in ('raw','gradient','supervisor','core','host'):
            card=copy.deepcopy(fixture.card);stage=card['stage0'];result=copy.deepcopy(fixture.result)
            if label=='raw':stage['raw_result_json']+=' '
            elif label in ('gradient','supervisor'):
                name='receipt' if label=='gradient' else 'supervisor';row=json.loads(stage['raw_'+name+'_json'])
                if label=='gradient':row['gradient_l1']['local_tokens']=0.
                else:row['child_launches']=2
                raw=v.canonical(row);stage['raw_'+name+'_json']=raw.decode();stage[name+'_pin'].update(bytes=len(raw),sha256=v.hashlib.sha256(raw).hexdigest())
            elif label=='core':stage['core_source_digest']='d'*64
            else:stage['host']={'different':'host'}
            with self.subTest(label=label),self.assertRaises(ValueError):v._stage0(card,result,'constructed_fixture')

    def test_barrier_duplicate_held_and_missing_arm_rejected(self):
        for label in ('early','duplicate','missing'):
            fixture=Fixture()
            if label=='missing':del fixture.result['models'][v.ARM_IDS[-1]]
            else:
                row=dict(stage='HELD_COUNTS_OPENED',case_id='E1',elapsed_seconds=0.)
                if label=='duplicate':fixture.events.insert(-1,row)
                else:
                    index=next(i for i,r in enumerate(fixture.events) if r['stage']=='HELD_COUNTS_OPENED')
                    fixture.events.insert(3,fixture.events.pop(index))
                for i,row in enumerate(fixture.events):row['elapsed_seconds']=i/100.
            fixture.save_events()
            with self.subTest(label=label),self.assertRaises(ValueError):fixture.verify()

    def test_outer_pass_cannot_hide_failed_raw_cuda_receipt(self):
        fixture=Fixture();card=copy.deepcopy(fixture.card);stage=card['stage0']
        receipt=json.loads(stage['raw_receipt_json']);receipt['status']='FAIL'
        raw=v.canonical(receipt);stage['raw_receipt_json']=raw.decode()
        stage['receipt_pin'].update(bytes=len(raw),sha256=v.hashlib.sha256(raw).hexdigest());stage['cuda']=receipt
        terminal=json.loads(stage['raw_result_json']);terminal['cuda']=receipt;raw=v.canonical(terminal)
        stage['raw_result_json']=raw.decode();stage['result_pin'].update(bytes=len(raw),sha256=v.hashlib.sha256(raw).hexdigest())
        result=copy.deepcopy(fixture.result);result['cuda']['stage0']=stage
        with self.assertRaisesRegex(ValueError,'receipt must itself PASS'):v._stage0(card,result,'constructed_fixture')

    def test_semantically_equal_stage0_card_copies_can_have_distinct_byte_pins(self):
        fixture=Fixture();card=copy.deepcopy(fixture.card);stage=card['stage0']
        raw=json.dumps(json.loads(stage['raw_card_json']),indent=2).encode()
        stage['raw_base_card_json']=raw.decode();stage['base_card_pin'].update(bytes=len(raw),sha256=v.hashlib.sha256(raw).hexdigest())
        for index,pin in enumerate(card['source_pins']):
            if pin['path']==stage['base_card_pin']['path']:card['source_pins'][index]=dict(stage['base_card_pin'])
        result=copy.deepcopy(fixture.result);result['cuda']['stage0']=stage
        self.assertEqual(v._stage0(card,result,'constructed_fixture'),fixture.base['card_id'])
        del stage['raw_base_card_json']
        with self.assertRaisesRegex(ValueError,'raw bytes/hash'):v._stage0(card,result,'constructed_fixture')

    def test_saved_score_tamper_and_path_escape_rejected(self):
        fixture=Fixture();ref=fixture.result['aggregate'];path=fixture.out/ref['path'];row=v.safe.read_json(path)
        row['primary']['status']='invented';write(path,row);new=fixture.external_pin(path);new['path']=ref['path'];ref.update(new)
        write(fixture.out/'finalresult.json',fixture.result)
        with self.assertRaisesRegex(ValueError,'recomputation'):fixture.verify()
        store=v.safe.SavedStore(fixture.out,v.safe.DEFAULT_LIMITS)
        with self.assertRaisesRegex(ValueError,'unsafe relative'):store.path('../outside')


if __name__=='__main__':unittest.main()
