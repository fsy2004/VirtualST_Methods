"""CLI default/help and rejected configurations must never import decoders."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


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


if __name__=='__main__':
    unittest.main()
