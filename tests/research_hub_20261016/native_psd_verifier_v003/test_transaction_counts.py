import importlib.util
from pathlib import Path
import unittest
p=Path(__file__).resolve().parents[3]/"tools/research_hub_20261016/verify_native_psd_v003.py"
s=importlib.util.spec_from_file_location("saved_psd_checker_v003",p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def core(starts,attempts,executed,committed):
    return dict(optimizer_transaction_starts=starts,optimizer_attempts=attempts,optimizer_executed=executed,optimizer_committed=committed,status="time_cap",expired_stage="after_gradient_adapter_forward",optimizer_rollback_verified={k:True for k in ("factor","theta","model_Q","optimizer","gradients")})
class TransactionAccountingTests(unittest.TestCase):
    def test_completed(self):m._adam_history(core(2,2,2,2),[{"committed":True}]*2)
    def test_cancel_before_step(self):m._adam_history(core(3,2,2,2),[{"committed":True}]*2+[{"committed":False}])
    def test_cancel_after_step(self):m._adam_history(core(3,3,3,2),[{"committed":True}]*2+[{"committed":False}])
    def test_failed_rollback_rejected(self):
        c=core(3,2,2,2);c["optimizer_rollback_verified"]["theta"]=False
        with self.assertRaises(ValueError):m._adam_history(c,[{"committed":True}]*2+[{"committed":False}])
    def test_fabricated_attempt_rejected(self):
        with self.assertRaises(ValueError):m._adam_history(core(2,3,2,2),[{"committed":True}]*2)
    def test_restart_projection(self):m._spectral_counts(5,7,5,2)
if __name__=="__main__":unittest.main()
