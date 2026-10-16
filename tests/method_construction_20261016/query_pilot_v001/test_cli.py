"""CLI default/help and rejected configurations must never import decoders."""
import os
from contextlib import redirect_stdout
import importlib
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from types import MappingProxyType,ModuleType,SimpleNamespace
import unittest
from unittest.mock import ANY,Mock,patch


MODULE='virtualst.method_construction_20261016.query_pilot_v001'
ROOT=Path(__file__).resolve().parents[3]


class InertCommandLine(unittest.TestCase):
    def invoke(self,*arguments):
        code='''import importlib.abc,runpy,sys
class BlockNumerics(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'numpy','torch','psutil'}:
   raise AssertionError('numeric import before approved execution: '+fullname)
sys.meta_path.insert(0,BlockNumerics())
sys.argv=['query_pilot']+sys.argv[1:]
runpy.run_module('''+repr(MODULE)+''',run_name='__main__')
'''
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'))
        return subprocess.run([sys.executable,'-X','utf8','-c',code,*arguments],
            cwd=ROOT,env=env,text=True,capture_output=True,timeout=20)

    def test_default_and_help_import_no_numerical_engine(self):
        for arguments in ((),('--help',)):
            with self.subTest(arguments=arguments):
                result=self.invoke(*arguments)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn('--execute-actual',result.stdout)

    def test_incomplete_or_unapproved_action_never_imports_engine(self):
        for arguments in (('--execute-actual',),('--config','not-a-release.json'),
                          ('--execute-actual','--config','not-a-release.json','--expected-config-sha256','0'*64)):
            with self.subTest(arguments=arguments):
                result=self.invoke(*arguments)
                self.assertNotEqual(result.returncode,0)
                self.assertNotIn('numeric import before',result.stderr)


class CompletedRunCommandLine(unittest.TestCase):
    def check_summary(self,status,exit_code):
        # Exercise the real CLI boundary with the same immutable mapping type
        # returned by VerifiedActualRelease.identity. The nested shape ensures
        # a shallow dict conversion cannot accidentally pass this regression.
        identity=MappingProxyType({'config_sha256':'a'*64,
            'ancestry':MappingProxyType({'execution_kind':'actual_scientific',
                'pins':(MappingProxyType({'path':'invented/source.py','bytes':17}),)})})
        result={'status':status,'release_identity':identity,
            'costs':{'scientific_fit_count':7,'scientific_optimizer_updates':100}}
        verified=SimpleNamespace(claim_output=Mock())
        runner=ModuleType(MODULE+'.runner')
        runner.run_actual_pilot=Mock(return_value=result)
        cli=importlib.import_module(MODULE+'.__main__')
        output=StringIO()
        with patch(MODULE+'.release.verify_actual_release',return_value=verified) as verifier, \
                patch.dict(sys.modules,{MODULE+'.runner':runner}),patch.dict(os.environ),redirect_stdout(output):
            code=cli.main(['--execute-actual','--config','invented-not-opened.json',
                '--expected-config-sha256','a'*64])
        self.assertEqual(code,exit_code)
        summary=json.loads(output.getvalue())
        self.assertEqual(summary,{'status':status,'release_identity':{
            'config_sha256':'a'*64,'ancestry':{'execution_kind':'actual_scientific',
                'pins':[{'path':'invented/source.py','bytes':17}]}},
            'scientific_fit_count':7,'accepted_optimizer_updates':100})
        verifier.assert_called_once_with('invented-not-opened.json','a'*64)
        verified.claim_output.assert_called_once_with()
        runner.run_actual_pilot.assert_called_once_with(verified,invocation_started=ANY)

    def test_completed_summary_serializes_nested_immutable_identity_and_exits_zero(self):
        self.check_summary('ACTUAL_COMPLETE',0)

    def test_incomplete_summary_serializes_same_identity_and_keeps_nonzero_exit(self):
        self.check_summary('ACTUAL_INCOMPLETE_FIXED_POPULATION',1)


if __name__=='__main__':
    unittest.main()
