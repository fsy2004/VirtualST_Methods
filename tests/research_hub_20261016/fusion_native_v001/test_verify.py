"""One complete invented output and adversarial saved-artifact checks."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('fusion_saved_verifier', ROOT/'tools/research_hub_20261016/verify_fusion_native_v001.py')
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def write(root, name, obj):
    path = root/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False), encoding='utf-8')
    return path


def sealed(obj):
    return dict(obj, identity=v.digest(obj))


def fixture(root):
    arms, fit, held = v.ARMS, v.FIT, v.HELD
    genes = ['a', 'b', 'c']
    fakepin = dict(path='historical/not-opened', bytes=3, sha256='a'*64)
    cases = [dict(case_id=c, patient_id=c, source_key='source_'+c, role='fit' if c in fit else 'held',
                  image=fakepin, counts=fakepin, selection=fakepin, width=100, height=100, window_side=20)
             for c in fit+held]
    source = [dict(path='source/unavailable.py', bytes=1, sha256='b'*64)]
    card = dict(schema='virtualst.fusion.native_card.v001', seed=20261017, cases=cases,
                arm_ids=list(arms), fit_case_ids=list(fit), held_case_ids=list(held),
                support_policy=dict(fit=16, held=32), panel=dict(size=3, rule='case_equal_observed_native_mean_descending_lexical_ties'),
                source_pins=source, source_digest=v.digest(source), feature_basis_identity='invented_shared_feature_recipe',
                controls={a:[dict(gamma=(.01 if a=='fused_joint' else 0.),residual=.001,reference=.001,adapter=.001,loadings=.001,
                                 reference_enabled=a!='direct_mean',reference_dropout=.2),
                             dict(gamma=(.1 if a=='fused_joint' else 0.),residual=.01,reference=.01,adapter=.01,loadings=.01,
                                  reference_enabled=a!='direct_mean',reference_dropout=.2)] for a in arms},
                fit=dict(max_steps=128, seconds=45, lr=.003), limits=dict(wall_seconds=2400,RSS_bytes=2**33,GPU_bytes=2**32), output_relative='invented')
    card['card_id'] = v.digest(card)
    cid = card['card_id']
    write(root,'card.json',card)
    write(root,'owner_release.json',dict(schema='virtualst.fusion.owner_release.v001',card_id=cid,
        source_digest=card['source_digest'],authority='D234',invocations=1,allowed_stage='one_finite_actual_micro'))
    write(root,'lease.json',dict(card_id=cid,pid=1,started_utc='2026-10-17T00:00:00Z',reservation='exclusive'))
    plans = []
    events = []
    def event(name, **values):
        events.append(dict(event=name,seq=len(events),elapsed_s=float(len(events)),**values))
    features = {}
    for c in fit+held:
        n = 16 if c in fit else 32
        supports = [str(i)+'x0' for i in range(n)]
        plans.append(dict(case_id=c, original_rows=n, indices=list(range(n)), support_ids=supports,
                          centers_xy=[[i,0] for i in range(n)],selection_pin=fakepin))
        p = root/'features'/f'{c}.npz';p.parent.mkdir(exist_ok=True)
        np.savez(p,h=np.zeros((n,2)),row=np.arange(n),col=np.arange(n),weight=np.ones(n),n_supports=n,
                 support_ids=np.asarray(supports),metadata_json=np.asarray('{}'))
        pin=v.file_pin(p,root)
        features[c] = dict(pin=pin,feature_identity=pin['sha256'])
        event('PINNED_INPUT_READ',case_id=c,kind='selection',bytes=3,sha256='a'*64)
        event('IMAGE_DECODE',case_id=c)
        if c in fit:
            event('PINNED_INPUT_READ',case_id=c,kind='counts',bytes=3,sha256='a'*64)
            event('COUNT_GZIP_TRAVERSAL',case_id=c,role='fit')
    write(root,'support_plan.json',dict(cases=plans))
    def panel(ids):
        return sealed(dict(schema='virtualst.fusion.fit_panel.v001',training_case_ids=list(ids),patient_ids=list(ids),
                           gene_ids=genes,rule=card['panel']['rule'],size=3))
    finalpanel=panel(fit);write(root,'panel.json',finalpanel)
    def core_report(arm,control,train):
        return dict(status='max_steps',latest_finite_state=True,optimizer_attempts=1,optimizer_executed=1,optimizer_committed=1,
                    model_constructions=1,bank_constructions=1,reference_bank_constructions=1,
                    posterior_count=len(train) if arm=='fused_joint' else 0,
                    control=card['controls'][arm][control],case_ids=list(train),patient_ids=list(train),gene_ids=genes,
                    expected_feature_identity=card['feature_basis_identity'])
    models, selections = {}, {}
    for arm in arms:
        folds=[]
        for control in range(2):
            for c in fit:
                train=[x for x in fit if x!=c];fp=panel(train)
                fid=f'{arm}_{control}_{c}';rel=f'fit_runs/{fid}.json'
                report=dict(fit_id=fid,card_id=cid,arm_id=arm,control_index=control,held_case_id=c,
                            train_case_ids=train,panel_identity=fp['identity'],report=core_report(arm,control,train))
                write(root,rel,report);event('FIT_STARTED',fit_id=fid);event('FIT_RETURNED',fit_id=fid)
                folds.append(dict(control_index=control,held_case_id=c,train_case_ids=train,panel=fp,
                                  raw_mse=1.,fit_report_path=rel))
        fid=arm+'_final';rel=f'fit_runs/{fid}.json'
        write(root,rel,dict(fit_id=fid,card_id=cid,arm_id=arm,control_index=0,held_case_id=None,
                            train_case_ids=list(fit),panel_identity=finalpanel['identity'],report=core_report(arm,0,fit)))
        event('FIT_STARTED',fit_id=fid);event('FIT_RETURNED',fit_id=fid)
        selections[arm]=dict(selected_index=0,candidate_risks=[1.,1.],folds=folds,final_fit_report=rel)
        path=root/'models'/arm/'state.bin';path.parent.mkdir(parents=True);path.write_bytes(b'invented no model')
        files=[v.file_pin(path,root)];models[arm]=dict(files=files,identity=v.digest(files),directory=f'models/{arm}')
    write(root,'selection.json',selections)
    predictions={}
    for c in held:
        supports=[str(i)+'x0' for i in range(32)]
        for ai,arm in enumerate(arms):
            meta=dict(schema='virtualst.fusion.prediction.v001',card_id=cid,arm_id=arm,case_id=c,
                      model_identity=models[arm]['identity'],panel_identity=finalpanel['identity'],feature_identity=features[c]['feature_identity'],
                      units='expected_observed_native_count',backbone_adapted=False)
            p=root/'predictions'/f'{arm}__{c}.npz';p.parent.mkdir(exist_ok=True)
            np.savez(p,mean=np.full((32,3),2.-ai*.25,dtype=np.float64),support_ids=np.asarray(supports),gene_ids=np.asarray(genes),metadata_json=np.asarray(json.dumps(meta)))
            pin=v.file_pin(p,root);predictions[arm+'/'+c]=pin
            event('PREDICTION_SAVED',arm_id=arm,case_id=c,pin=pin)
    seal=sealed(dict(schema='virtualst.fusion.prediction_seal.v001',card_id=cid,predictions=predictions))
    write(root,'prediction_seal.json',seal);event('PREDICTION_SEALED',seal_identity=seal['identity'])
    percase=[]
    for c in held:
        write(root,f'held_read_{c}.json',dict(card_id=cid,case_id=c,seal_identity=seal['identity'],state='RESERVED_ONCE_BEFORE_ORIGINAL_READ'))
        event('PINNED_INPUT_READ',case_id=c,kind='counts',bytes=3,sha256='a'*64)
        event('COUNT_GZIP_TRAVERSAL',case_id=c,role='held')
        meta=dict(schema='virtualst.fusion.truth.v001',card_id=cid,case_id=c,source_key='source_'+c,input_counts_sha256='a'*64,seal_identity=seal['identity'])
        p=root/'truth'/f'{c}.npz';p.parent.mkdir(exist_ok=True)
        np.savez(p,counts=np.ones((32,3),dtype=np.float64),observed=np.ones((32,3),dtype=bool),support_ids=np.asarray([str(i)+'x0' for i in range(32)]),gene_ids=np.asarray(genes),metadata_json=np.asarray(json.dumps(meta)))
        event('HELD_TRUTH_SAVED',case_id=c,pin=v.file_pin(p,root))
        mses={a:(1.-i*.25)**2 for i,a in enumerate(arms)}
        percase.append(dict(case_id=c,mse=mses))
        for arm in arms:
            write(root,f'scores/{arm}__{c}.json',dict(card_id=cid,case_id=c,arm_id=arm,mse=mses[arm],sse=96*mses[arm],n_observed=96))
    primary=v.contrast(percase,'fused_joint','direct_mean',primary=True)
    scope=dict(cohort='HER2ST_one_repeatedly_adaptive_cohort',fit_cases=list(fit),held_cases=list(held),fit_supports=16,
               score_supports=32,genes=3,independent_confirmation=False,full_pixel_adaptation=False,
               fine_resolution_truth=False,data_efficiency_curve=False)
    aggregate=dict(card_id=cid,per_case=percase,primary=primary,comparisons=dict(reference_vs_direct=v.contrast(percase,'reference_mean','direct_mean'),fused_vs_reference=v.contrast(percase,'fused_joint','reference_mean')),scope=scope)
    summary=dict(neural_fit_started=27,neural_fit_returned=27,selected_states=3,model_constructions=27,bank_constructions=27,
                 reference_bank_constructions=27,posterior_objects=28,optimizer_attempts=27,optimizer_executed=27,optimizer_committed=27,scientific_fit_calls=0)
    write(root,'aggregate.json',aggregate);write(root,'fitting_summary.json',summary)
    write(root,'supervisor_result.json',dict(card_id=cid,status='PASS',exit_code=0,wall_cap_exceeded=False,RSS_cap_exceeded=False,GPU_cap_exceeded=False))
    final=dict(schema='virtualst.fusion.native_result.v001',status='COMPLETE',card_id=cid,source_digest=card['source_digest'],mode='constructed',panel_identity=finalpanel['identity'],models=models,features=features,aggregate=aggregate,fitting_summary=summary,scope=aggregate['scope'])
    write(root,'finalresult.json',final);event('RESULT_SAVED')
    (root/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events),encoding='utf-8')
    return final


class SavedVerifierTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);fixture(self.root)
    def tearDown(self):self.tmp.cleanup()
    def test_complete_invented_pipeline_has_zero_scientific_access(self):
        result=v.verify(self.root,mode='constructed')
        self.assertEqual(result['status'],'PASS');self.assertEqual(result['fits'],0)
        self.assertEqual(result['original_inputs_opened'],0);self.assertFalse(result['scientific_confirmation'])
    def test_native_score_corruption_is_rejected(self):
        p=self.root/'scores/direct_mean__E1.json';obj=json.loads(p.read_text());obj['mse']=.9;write(self.root,str(p.relative_to(self.root)),obj)
        with self.assertRaises(ValueError):v.verify(self.root,mode='constructed')
    def test_held_read_before_final_prediction_is_rejected(self):
        p=self.root/'events.jsonl';events=[json.loads(l) for l in p.read_text().splitlines()]
        first=next(i for i,e in enumerate(events) if e['event']=='PINNED_INPUT_READ' and e.get('case_id')=='E1' and e.get('kind')=='counts')
        event=events.pop(first);events.insert(0,event)
        for i,e in enumerate(events):e['seq']=i;e['elapsed_s']=i
        p.write_text(''.join(json.dumps(e)+'\n' for e in events))
        with self.assertRaises(ValueError):v.verify(self.root,mode='constructed')
    def test_model_outer_pin_corruption_is_rejected(self):
        (self.root/'models/direct_mean/state.bin').write_bytes(b'mutated')
        with self.assertRaises(ValueError):v.verify(self.root,mode='constructed')
    def test_gene_order_even_after_repinned_seal_is_rejected(self):
        p=self.root/'predictions/direct_mean__E1.npz'
        with np.load(p,allow_pickle=False) as z:values={k:z[k] for k in z.files}
        values['gene_ids']=values['gene_ids'][::-1];np.savez(p,**values)
        seal=json.loads((self.root/'prediction_seal.json').read_text());seal['predictions']['direct_mean/E1']=v.file_pin(p,self.root)
        seal.pop('identity');write(self.root,'prediction_seal.json',sealed(seal))
        with self.assertRaises(ValueError):v.verify(self.root,mode='constructed')
    def test_later_index_on_exact_risk_tie_is_rejected(self):
        path=self.root/'selection.json';obj=json.loads(path.read_text());obj['direct_mean']['selected_index']=1;write(self.root,'selection.json',obj)
        with self.assertRaises(ValueError):v.verify(self.root,mode='constructed')
    def test_constructed_output_cannot_be_claimed_actual(self):
        with self.assertRaises(ValueError):v.verify(self.root,mode='actual')
    def test_output_path_escape_is_rejected(self):
        path=self.root/'finalresult.json';obj=json.loads(path.read_text());obj['models']['direct_mean']['files'][0]['path']='../outside';write(self.root,'finalresult.json',obj)
        with self.assertRaises(ValueError):v.verify(self.root,mode='constructed')
    def test_structured_scope_cannot_claim_independent_confirmation(self):
        final=json.loads((self.root/'finalresult.json').read_text());final['scope']['independent_confirmation']=True
        final['aggregate']['scope']=final['scope'];write(self.root,'finalresult.json',final);write(self.root,'aggregate.json',final['aggregate'])
        with self.assertRaisesRegex(ValueError,'scope claim'):v.verify(self.root,mode='constructed')
    def test_core_control_and_training_boundary_are_verified(self):
        path='fit_runs/direct_mean_0_A1.json';saved=json.loads((self.root/path).read_text())
        for field,value in [('control',dict(saved['report']['control'],gamma=.3)),('case_ids',['A1','B1','C1']),('patient_ids',['A1','B1','C1'])]:
            with self.subTest(field=field):
                changed=json.loads(json.dumps(saved));changed['report'][field]=value;write(self.root,path,changed)
                with self.assertRaises(ValueError):v.verify(self.root,mode='constructed')
        write(self.root,path,saved)
    def test_summary_counter_cannot_disagree_with_full_core_reports(self):
        summary=json.loads((self.root/'fitting_summary.json').read_text());summary['posterior_objects']+=1
        final=json.loads((self.root/'finalresult.json').read_text());final['fitting_summary']=summary
        write(self.root,'fitting_summary.json',summary);write(self.root,'finalresult.json',final)
        with self.assertRaisesRegex(ValueError,'counter total'):v.verify(self.root,mode='constructed')


if __name__=='__main__':unittest.main()
