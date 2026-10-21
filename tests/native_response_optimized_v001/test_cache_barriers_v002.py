"""D293 real-path cache barriers on invented inputs; ROOT runs after ALLSTOP."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest import mock

import numpy as np
import torch

from _fixtures import BASE,ROOT,factory,make_session
from virtualst.native_response_optimized_v001 import learning,study
from virtualst.native_response_optimized_v001.assay_cache import PanelCache
from virtualst.native_response_optimized_v001.contracts import ARMS,Ledger,file_record,stable_id
from virtualst.native_response_optimized_v001.imaging import ImageEngine
from virtualst.native_response_optimized_v001.persistence import load_h_only,preflight_h_only
from virtualst.native_response_optimized_v001.source import DirectoryAssay,SourceSession


class CacheBarrierContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_public_four_arm_cache_reuse_requires_each_own_complete_C_seal_and_all_held_seals(self):
        directory,fixture_session,stores,config,limits,ledger=make_session('cache_barriers_four_arm_v002')
        B=('b0','b1','b2');C=('c0','h1');held=('h0',)
        # Promote the second unused held fixture to C: two distinct C patients
        # make an incomplete first-case seal observably insufficient.
        session=SourceSession(dict(fixture_session.cases),{cid:stores[cid] for cid in B+C},limits=limits,ledger=ledger)
        output=directory/'study';active=[None];arms=[];truth_calls=[];held_seal=[None];held_access=[]
        reader_cases={id(reader):cid for cid,reader in stores.items()}
        real_fit=study.fit_native;real_prepare=learning.prepare_native
        real_install=session.install_panel_cache;real_block=session.assay_block;real_event=ledger.event
        real_original_read=DirectoryAssay.read;real_panel_read=PanelCache.read;real_scan=PanelCache._scan_valid_values

        def verify_C_files(current):
            root=current['directory']/'C_seals'
            seal=json.loads((root/'predictions_sealed.json').read_text(encoding='utf-8'))
            self.assertTrue(seal['complete']);self.assertEqual(set(seal['case_ids']),set(current['C']))
            self.assertEqual(set(seal['files']),set(current['C']));self.assertEqual(seal['identity'],stable_id(seal['files']))
            for cid,entry in seal['files'].items():
                shape=(session.case(cid).n_supports,len(current['genes']))
                self.assertEqual(entry['shape'],list(shape))
                for kind in ('d','f'):
                    record=entry[kind];self.assertEqual(file_record(record['path']),record)
                    values=np.load(record['path'],mmap_mode='r',allow_pickle=False)
                    self.assertEqual(values.shape,shape);self.assertTrue(np.isfinite(values).all());del values
            return seal

        def event(phase,**fields):
            real_event(phase,**fields);index=len(ledger.events)-1;current=active[0]
            if phase=='ALL_C_PREDICTIONS_SEALED':
                self.assertIsNotNone(current);self.assertTrue(current['C'])
                self.assertIsNone(current['seal']);self.assertFalse(current['C_access'])
                self.assertFalse(current['C_install_started'])
                seal=verify_C_files(current);self.assertEqual(fields['seal_identity'],seal['identity'])
                current['seal']=index
            elif phase=='C_TARGET_ARITHMETIC':
                self.assertIsNotNone(current['seal']);self.assertTrue(current['C_install_complete'])
                self.assertGreater(index,current['seal']);current['arithmetic'].append(index)
            elif phase=='ALL_ARM_HELD_PREDICTIONS_SEALED':
                self.assertIsNone(current);self.assertEqual([a['arm'] for a in arms],list(ARMS))
                saved=json.loads((output/'prediction_seal.json').read_text(encoding='utf-8'))
                self.assertTrue(saved['complete']);self.assertEqual(set(saved['predictions']),set(ARMS))
                self.assertTrue(all(set(saved['predictions'][arm])==set(held) for arm in ARMS))
                held_seal[0]=index

        def target_access(cid,origin):
            current=active[0]
            if cid in held:
                self.assertIsNotNone(held_seal[0],origin+' accessed held counts before all arm seals')
                self.assertIn(cid,truth_calls)
                self.assertTrue(any(e['phase']=='ORIGINAL_TRUTH_ENTRY' and e['case_id']==cid for e in ledger.events))
                held_access.append((cid,len(ledger.events)))
            if current is not None and cid in current['C']:
                self.assertIsNotNone(current['seal'],origin+' crossed this learner C barrier')
                self.assertTrue(current['C_install_started'])
                current['C_access'].append((cid,origin,len(ledger.events)))
                ledger.event('TEST_C_TARGET_ACCESS',arm=current['arm'],case_id=cid,origin=origin)

        def original_read(reader,*args,**kwargs):
            target_access(reader_cases[id(reader)],'original_read')
            return real_original_read(reader,*args,**kwargs)

        def panel_read(cache,*args,**kwargs):
            target_access(cache.case_id,'panel_read');return real_panel_read(cache,*args,**kwargs)

        def scan(cache,*args,**kwargs):
            target_access(cache.case_id,'panel_numeric_scan');return real_scan(cache,*args,**kwargs)

        def block(cid,*args,**kwargs):
            target_access(cid,'assay_block')
            if active[0] is not None and cid in active[0]['C']:
                self.assertTrue(active[0]['C_install_complete'])
            return real_block(cid,*args,**kwargs)

        def install(case_ids,gene_ids,destination,**kwargs):
            current=active[0];ids=tuple(case_ids);self.assertIsNotNone(current)
            if current['preparing']:
                self.assertEqual(set(ids),set(current['B']))
                self.assertFalse(set(ids)&set(current['C']))
                current['B_installs'].append(ids)
            else:
                self.assertEqual(set(ids),set(current['C']));self.assertTrue(ids)
                self.assertIsNotNone(current['seal']);verify_C_files(current)
                self.assertEqual(Path(destination),current['directory']/'C_seals'/'target_cache')
                self.assertFalse(current['C_install_started']);current['C_install_started']=True
                ledger.event('TEST_C_CACHE_INSTALL_ENTRY',arm=current['arm'])
            result=real_install(ids,gene_ids,destination,**kwargs)
            if not current['preparing']:
                current['C_install_complete']=True
                current['C_cache']={cid:session._panel_caches[cid] for cid in ids}
                ledger.event('TEST_C_CACHE_INSTALL_RETURN',arm=current['arm'])
            return result

        def prepare(*args,**kwargs):
            current=active[0];self.assertIsNone(current['seal']);current['preparing']=True
            try:
                prepared=real_prepare(*args,**kwargs);current['genes']=prepared.gene_ids;return prepared
            finally:current['preparing']=False

        def fit(fit_session,bank,B_ids,C_ids,**kwargs):
            arm=Path(kwargs['directory']).name;self.assertEqual(arm,ARMS[len(arms)])
            self.assertIs(fit_session,session);self.assertFalse(set(held)&set(session.assays))
            current=dict(arm=arm,B=tuple(B_ids),C=tuple(C_ids),directory=Path(kwargs['directory']),preparing=False,
                seal=None,C_install_started=False,C_install_complete=False,C_access=[],arithmetic=[],B_installs=[],
                raw_before={cid:session._panel_caches.get(cid) for cid in C_ids})
            active[0]=current;ledger.event('TEST_FIT_ENTRY',arm=arm)
            try:
                result=real_fit(fit_session,bank,B_ids,C_ids,**kwargs)
                self.assertEqual(len(current['B_installs']),1)
                if C_ids:
                    self.assertTrue(current['C_install_complete']);self.assertEqual(len(current['arithmetic']),1)
                    self.assertEqual({cid for cid,_,_ in current['C_access']},set(C_ids))
                    self.assertTrue(all(index>current['seal'] for _,_,index in current['C_access']))
                else:
                    self.assertIsNone(current['seal']);self.assertFalse(current['C_install_started'])
                arms.append(current);ledger.event('TEST_FIT_RETURN',arm=arm);return result
            finally:active[0]=None

        def truth(cid):
            self.assertIsNone(active[0]);self.assertIsNotNone(held_seal[0]);self.assertNotIn(cid,truth_calls)
            saved=json.loads((output/'prediction_seal.json').read_text(encoding='utf-8'))
            self.assertEqual(sum(len(v) for v in saved['predictions'].values()),len(ARMS)*len(held))
            truth_calls.append(cid);return stores[cid]

        with ExitStack() as stack:
            for owner,name,spy in ((study,'fit_native',fit),(learning,'prepare_native',prepare),
                    (session,'install_panel_cache',install),(session,'assay_block',block),(ledger,'event',event),
                    (DirectoryAssay,'read',original_read),(PanelCache,'read',panel_read),(PanelCache,'_scan_valid_values',scan)):
                stack.enter_context(mock.patch.object(owner,name,new=spy))
            plan=study.StudyPlan('invented_cache_barriers_v002',B,C,held)
            result=study.run_study(plan,session,factory=factory,base_reference=BASE,device='cpu',config=config,limits=limits,
                output_directory=output,total_seconds=180,truth_reader=truth)
        self.assertTrue(result['complete']);self.assertEqual(truth_calls,list(held))
        first,last=arms[0],arms[-1]
        self.assertTrue(all(cache is None for cache in first['raw_before'].values()))
        self.assertTrue(all(cache is not None for cache in last['raw_before'].values()))
        for cid in C:
            self.assertIs(first['C_cache'][cid],last['raw_before'][cid])
            self.assertIs(last['raw_before'][cid],last['C_cache'][cid])
            self.assertTrue(any(case==cid and origin=='panel_read' for case,origin,_ in last['C_access']))
        self.assertGreater(last['seal'],first['seal'])
        self.assertTrue(held_access);self.assertTrue(all(index>held_seal[0] for _,index in held_access))
        self.assertTrue(all(i>held_seal[0] for i,e in enumerate(ledger.events) if e['phase']=='ORIGINAL_TRUTH_ENTRY'))
        self.assertEqual(study.score_saved(output),result['score'])
        # Reuse this public-path study for the necessary saved-only/fresh-process
        # and H-only subset obligations, instead of running the old four-fit test.
        env=dict(os.environ);env['PYTHONPATH']=str(ROOT/'src')
        code='import json,sys;from virtualst.native_response_optimized_v001.study import score_saved;print(json.dumps(score_saved(sys.argv[1]),sort_keys=True))'
        child=subprocess.run([sys.executable,'-c',code,str(output)],env=env,capture_output=True,text=True,timeout=60)
        (directory/'fresh_rescore.stdout.txt').write_text(child.stdout,encoding='utf-8')
        (directory/'fresh_rescore.stderr.txt').write_text(child.stderr,encoding='utf-8')
        self.assertEqual(child.returncode,0,child.stderr);self.assertEqual(json.loads(child.stdout),result['score'])
        checked=preflight_h_only(output/'models'/'optimized_inverse',limits=limits)
        loaded,engine=load_h_only(checked,factory=factory,device='cpu',limits=limits,ledger=Ledger(),deadline=time.monotonic()+60)
        hsource=session.H_only()
        for forbidden in ('assays','_panel_caches','assay_block','install_panel_cache'):self.assertFalse(hasattr(hsource,forbidden))
        supports=tuple(reversed(session.case('h0').support_ids[:2]));genes=tuple(reversed(loaded.prep.gene_ids[:2]))
        subset=study.predict_native(loaded,engine,hsource,'h0',limits=limits,ledger=Ledger(),deadline=time.monotonic()+60,
            directory=directory/'newH_subset',support_ids=supports,gene_ids=genes)
        full=np.load(directory/'newH_subset'/'full_mean.npy',allow_pickle=False)
        selected=np.load(directory/'newH_subset'/'requested_mean.npy',allow_pickle=False)
        self.assertTrue(np.array_equal(selected,full[np.ix_([1,0],[loaded.prep.gene_ids.index(g) for g in genes])]))
        self.assertTrue(subset['subset_after_complete_context_and_solve'])

    def test_empty_C_fit_seals_empty_predictions_without_C_cache_or_target_reads(self):
        directory,session,stores,config,limits,ledger=make_session('cache_barriers_empty_C_v002',warm_steps=0,initializer_steps=0,joint_steps=0)
        B=('b0','b1','b2');deadline=time.monotonic()+120
        engine=ImageEngine(factory,device='cpu',base_reference=BASE,limits=limits,ledger=ledger)
        bank=engine.prepare(session.H_only(),B,directory/'bank',deadline)
        installed=[];real_install=session.install_panel_cache;real_read=DirectoryAssay.read
        allowed={id(stores[cid]) for cid in B}
        def install(case_ids,gene_ids,destination,**kwargs):
            ids=tuple(case_ids);self.assertEqual(set(ids),set(B));installed.append(ids)
            return real_install(ids,gene_ids,destination,**kwargs)
        def read(reader,*args,**kwargs):
            self.assertIn(id(reader),allowed,'Empty C fit numerically opened an unassigned target')
            return real_read(reader,*args,**kwargs)
        with mock.patch.object(session,'install_panel_cache',new=install),mock.patch.object(DirectoryAssay,'read',new=read):
            predictor,receipt=learning.fit_native(session,bank,B,(),engine=engine,config=config,limits=limits,ledger=ledger,
                deadline=deadline,directory=directory/'fit',mode='inverse')
        self.assertTrue(receipt['complete']);self.assertEqual(predictor.alpha,0.)
        self.assertEqual(len(installed),1);self.assertEqual(set(session._panel_caches),set(B))
        seal=json.loads((directory/'fit'/'C_seals'/'predictions_sealed.json').read_text(encoding='utf-8'))
        self.assertTrue(seal['complete']);self.assertEqual(seal['case_ids'],[]);self.assertEqual(seal['files'],{})
        self.assertFalse((directory/'fit'/'C_seals'/'target_cache').exists())
        self.assertEqual(receipt['calibration']['patient_D'],{});self.assertEqual(receipt['calibration']['alpha'],0.)
        self.assertEqual([e['patients'] for e in ledger.events if e['phase']=='C_TARGET_ARITHMETIC'],[0])


if __name__=='__main__':unittest.main()
