import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).resolve().parents[3]/"tools/research_hub_20261016/verify_native_psd_v002.py"
s=importlib.util.spec_from_file_location("saved_psd_checker_v002",p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class RestartAccountingTests(unittest.TestCase):
    def test_no_restart_and_rollback(self):
        m._spectral_counts(5,5,4,0)
    def test_restart_adds_projection(self):
        m._spectral_counts(5,7,5,2)
    def test_invalid_projection_rejected(self):
        with self.assertRaises(ValueError):m._spectral_counts(5,6,5,2)
    def test_invalid_commit_and_restart_rejected(self):
        for x in ((5,5,6,0),(5,11,5,6)):
            with self.assertRaises(ValueError):m._spectral_counts(*x)
if __name__=="__main__":unittest.main()
