"""Tiny stdlib behavior checks; no Torch, array parsing, encoder or fits."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from work.research_hub_20261016 import d406_count_context_qualification_v041 as Q
from work.research_hub_20261016 import d406_worker_contract_v042 as W
ROOT=Q.ROOT
class Contract(unittest.TestCase):
    def identity_card(self):
        p=ROOT/'manifests/d406_worker_execution_identity_v042.json';b=p.read_bytes()
        return dict(owner='01a1917d-0459-71d1-9e6c-2128341ea36b',epoch=3,execution_identity=dict(path=p.relative_to(ROOT).as_posix(),bytes=len(b),sha256=hashlib.sha256(b).hexdigest()))
    def test_actual_identity(self):self.assertEqual(W.validate_identity(ROOT,self.identity_card())['epoch'],3)
    def test_old_owner_rejected(self):
        c=self.identity_card();c.update(owner='01a19081-3bfd-7892-8b14-23aafb13e512',epoch=2)
        with self.assertRaises(ValueError):W.validate_identity(ROOT,c)
    def test_identity_tamper(self):
        c=self.identity_card();c['execution_identity']['sha256']='0'*64
        with self.assertRaises(ValueError):W.validate_identity(ROOT,c)
    def test_missing_identity(self):
        with self.assertRaises(KeyError):W.validate_identity(ROOT,dict(owner='old',epoch=2))
    def test_path_escape(self):
        for p in ('../x','C:/x','/x','a\\b'):
            with self.assertRaises(ValueError):W.owned(ROOT,p)
    def test_linux_actual_parser(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'42';p.mkdir();(p/'status').write_text('VmSize: 100 kB\nVmPeak: 110 kB\nVmRSS: 20 kB\nVmHWM: 30 kB\n')
            s=W.linux_memory(42,Path(d));self.assertIsNone(s['private_bytes']);self.assertIsNone(s['OS_peak_commit_bytes']);self.assertEqual(W.budget_usage(s),102400);self.assertEqual(s['peak_RSS_bytes'],30720)
            peaks={};W.update_peaks(peaks,s);self.assertIsNone(peaks['private_bytes']);self.assertEqual(peaks['virtual_bytes'],102400)
    def test_linux_missing_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'42';p.mkdir();(p/'status').write_text('VmRSS: 2 kB\n')
            with self.assertRaises(OSError):W.linux_memory(42,Path(d))
    def test_linux_units_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'42';p.mkdir();(p/'status').write_text('VmSize: 100 MB\n')
            with self.assertRaises(OSError):W.linux_memory(42,Path(d))
    def test_linux_container_floor(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'self').mkdir();cg=root/'cg';(cg/'job').mkdir(parents=True)
            (root/'meminfo').write_text('MemAvailable: 9999999 kB\n');(root/'self/cgroup').write_text('0::/job\n');(root/'self/mountinfo').write_text('1 0 0:1 / '+cg.as_posix()+' rw - cgroup2 cgroup rw\n')
            (cg/'memory.max').write_text('max');(cg/'memory.current').write_text('10')
            (cg/'job/memory.max').write_text(str(3*1024**3));(cg/'job/memory.current').write_text(str(2*1024**3))
            self.assertEqual(W.linux_available(root),1024**3)
    def test_linux_unsupported_controller_stops(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'self').mkdir();(root/'meminfo').write_text('MemAvailable: 99 kB\n');(root/'self/cgroup').write_text('1:memory:/job\n');(root/'self/mountinfo').write_text('')
            with self.assertRaises(OSError):W.linux_available(root)
    def test_staged_controller_actual_card_interfaces(self):
        from unittest.mock import patch
        from work.research_hub_20261016 import hub042_worker_entry as E
        import uuid
        base=Q.HERE/('hub042_tiny_fixture_'+uuid.uuid4().hex);grant=base.with_suffix('.json')
        mpath=Q.HERE/'hub042_worker_transport_manifest.json';ms=Q.sha(mpath)
        identity=W.validate_identity(ROOT,self.identity_card());phases=[]
        g=dict(user_authorized_server_connection=True,user_authorized_selected_transfer=True,user_authorized_server_computation=True,transport_manifest_sha256=ms,worker_namespace=str(Q.ROOT),goal_scope='F3_FITTING_QUALIFICATION_ONLY',user_authorization_reference='SYNTHETIC_MOCK_ONLY_NO_ACTUAL_AUTHORIZATION',output_directory=base.relative_to(ROOT).as_posix())
        grant.write_text(json.dumps(g),encoding='utf-8')
        def fake_execute(card,sha,mode,output,prepared=None):
            v=Q.read_card(card,sha,mode);phases.append(mode)
            self.assertEqual(v['count_spec']['states'],8);self.assertEqual(v['count_spec']['seed'],405)
            self.assertEqual(v['budget']['live_available_bytes'],2*Q.GIB)
            out=Q.owned(output);out.mkdir()
            if mode=='prepare-h-only':Q.atomic_json(out/'prepared.json',dict(status='MOCK_ONLY',source_hashes=Q.source_hashes()))
            else:self.assertEqual(v['budget']['startup_available_bytes'],5*Q.GIB)
            return dict(status='RETURNED_FITTING_ONLY',MOCK_ONLY=True)
        def fake_resource(command,**kwargs):
            rc=json.loads(Q.owned(command[command.index('--card')+1]).read_text());W.validate_identity(ROOT,rc)
            output=Q.owned(rc['output_directory']);output.mkdir();Q.atomic_json(output/'result.json',dict(status='RESOURCE_PRIMITIVES_ONLY',source_hashes=Q.source_hashes(),prepared_manifest_sha256=rc['prepared_manifest_sha256'],H_supports=952,synthetic_count_shape=[952,13538],real_RNA_reads=0,optimizer_updates=0,fit_admission=False))
            return types.SimpleNamespace(returncode=0)
        with patch.object(E,'check',return_value=dict(identity=identity,runtime_distribution_versions={'torch':'MOCK','numpy':'MOCK'})),patch.object(Q,'execute',side_effect=fake_execute),patch.object(E.subprocess,'run',side_effect=fake_resource):
            result=E.execute(mpath.relative_to(ROOT).as_posix(),ms,grant.relative_to(ROOT).as_posix(),Q.sha(grant))
        self.assertTrue(result['MOCK_ONLY']);self.assertEqual(phases,['prepare-h-only','fit'])
        self.assertNotIn('torch',__import__('sys').modules)
    def control_classes(self):
        # Execute the actual FitControl/snapshot/stop bodies, with only Torch's
        # tensor type replaced by an unreachable sentinel for scalar metadata.
        tree=ast.parse((Q.HERE/'d406_fit_control_v041.py').read_text())
        names={'snapshot','FitStopped','FitControl'};nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
        ns=dict(copy=copy,time=time,Path=Path,torch=types.SimpleNamespace(Tensor=type('NeverTensor',(),{})))
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'actual_FitControl','exec'),ns);return ns
    def test_control_linux_cap(self):
        ns=self.control_classes();sample=dict(private_bytes=None,budget_used_bytes=9*1024**3,budget_basis='LINUX_VMSIZE_CONSERVATIVE_ENVELOPE',available_bytes=4*1024**3)
        c=ns['FitControl'](memory_limit_bytes=8*1024**3,min_available_bytes=2*1024**3,memory_sample=lambda:sample)
        with self.assertRaises(ns['FitStopped']) as x:c.check('fixture')
        self.assertEqual(x.exception.terminal,'RESOURCE_STOP')
    def test_control_OS_floor(self):
        ns=self.control_classes();c=ns['FitControl'](memory_limit_bytes=8*1024**3,min_available_bytes=2*1024**3,memory_sample=lambda:dict(private_bytes=1,available_bytes=2*1024**3-1))
        with self.assertRaises(ns['FitStopped']):c.check('fixture')
    def test_control_unavailable_metric(self):
        ns=self.control_classes();c=ns['FitControl'](memory_limit_bytes=8*1024**3,memory_sample=lambda:dict(private_bytes=None))
        with self.assertRaises(ns['FitStopped']):c.check('fixture')
    def test_resource_rejects_before_torch(self):
        import sys
        self.assertNotIn('torch',sys.modules)
        with self.assertRaises(KeyError):Q.run_resource_only(None,None,{},None)
        self.assertNotIn('torch',sys.modules)
    def test_current_source_closure(self):self.assertEqual(Q.checked_sources(Q.source_hashes()),Q.source_hashes())
    def test_transport_scope(self):
        m=json.loads((Q.HERE/'hub042_worker_transport_manifest.json').read_text())
        self.assertEqual(m['original14_count'],14);self.assertEqual(m['total_bytes'],sum(x['bytes'] for x in m['records']))
        self.assertTrue(all(x.get('case_id') in (None,'A1','B1','D1') for x in m['records']))
        self.assertFalse(m['sealed_numeric_payloads_included'])
    def test_windows_sampler_current(self):
        if os.name=='nt':self.assertGreater(Q.stdlib_memory()['private_bytes'],0)

def run():
    start=time.monotonic();suite=unittest.defaultTestLoader.loadTestsFromTestCase(Contract);out=unittest.TextTestRunner(verbosity=2).run(suite)
    result=dict(status='PASS' if out.wasSuccessful() else 'FAIL',tests=out.testsRun,failures=len(out.failures),errors=len(out.errors),seconds=time.monotonic()-start,source_hashes=Q.source_hashes(),real_fits=0,torch_imported='torch' in __import__('sys').modules,scope='STDLIB_IDENTITY_LINUX_FIXTURES_ACTUAL_FITCONTROL_AST_AND_METADATA_ONLY',goals='BOTH_ACTIVE_UNPROVEN')
    (Q.HERE/'hub042_offline_contract_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    if not out.wasSuccessful():raise SystemExit(1)
if __name__=='__main__':run()
