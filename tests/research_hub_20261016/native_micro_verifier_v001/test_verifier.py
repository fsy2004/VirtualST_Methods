"""Literal saved-file micro fixtures; no production runner or learning calls."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest
import uuid

import numpy as np

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('saved_micro_verifier',
    REPO / 'tools/research_hub_20261016/verify_native_micro_v001.py')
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
        self.card = dict(self.base, schema='virtualst.native_micro_card.v001', experiment_kind=v.EXPERIMENT_KIND,
            cases=micro_cases, proposal=micro_proposal, stage0=stage0, support_plan=embedded,
            source_pins=self.base['source_pins'] + [self.external_pin(base_path), self.external_pin(plan_path)],
            output_relative=self.out.relative_to(REPO).as_posix())
        self.card.pop('card_id')
        self.card['source_digest'] = v.digest(self.card['source_pins'])
        self.card['card_id'] = v.digest(self.card)
        self.expected = self.root / 'expected_card.json'
        write(self.expected, self.card)
        self.models, self.predictions, self.truths, self.scores, self.events = {}, {}, {}, {}, []
        card_ref = self.json('card.json', self.card, 'card')
        plan_ref = self.json('support_plan.json', embedded, 'support_plan')
        self.event('STARTED',card_id=self.card['card_id'],mode='fixture',experiment_kind='native_micro_v001')
        self.event('ALL_SUPPORT_PLANS_SEALED',support_plan_sha256=plan_ref['sha256'])
        self.cuda = dict(status='PASS',evidence_kind='CONSTRUCTED_REUSED_STAGE0',stage0=stage0,new_stage0_model_calls=0)
        self.event('CUDA_PASSED',details=self.cuda)
        for arm in v.ARM_IDS:
            state = self.json('deployment/'+arm+'/literal_state.json', dict(
                schema='virtualst.native_execution_stub_model.v001',kind='handwritten_constructed_state',
                card_id=self.card['card_id'],arm_id=arm,values=[.25,.5,1.],optimizer_updates=0))
            model = dict(self.ancestry('model',arm=arm),fitting_case_ids=list(v.FIT_CASES),status='MAX_STEPS',
                         state_valid=True,optimization_limited=True,artifact_files=[state],details={'constructed':True})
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
        self.seal = dict(schema='virtualst.native_micro_seal.v001',card_id=self.card['card_id'],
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
        self.result=dict(schema='virtualst.native_micro_result.v001',status='PASS',card_id=self.card['card_id'],
            source_digest=self.card['source_digest'],panel_identity=panel['identity'],mode='fixture',card=card_ref,
            support_plan=plan_ref,cuda=self.cuda,seal=seal_ref,models=self.models,predictions=self.predictions,
            truths=self.truths,case_scores=self.scores,aggregate=aggregate_ref,expected_arms=list(v.ARM_IDS),
            scientific_scope='Adaptive sampled-support micro only')
        self.save_events()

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
