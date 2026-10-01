import unittest
import numpy as np
from src.run_m1_registration_knownlaw import pooled_bank,primary_gate

class RunnerChecks(unittest.TestCase):
    def test_pooling_is_lawful_pre_decoder_and_shape_preserved(self):
        x=np.arange(24.).reshape(2,3,2,2);rho=np.array([[.1,.2,.7],[0,1,0]])
        result=pooled_bank(x,rho)
        np.testing.assert_allclose(result[:,0],np.einsum('pk,pknd->pnd',rho,x))
        for k in range(3):np.testing.assert_array_equal(result[:,k],result[:,0])
    def test_gate_cannot_omit_absorbing_control_or_query(self):
        arms=('joint','site_mixture','expected_log','mean_field','pooled_feature','native','MAP','flex_context','direct_reports')
        losses={a:np.full((4,2),2.) for a in arms};losses['joint'][:]=1
        result=primary_gate(losses,19,2000)
        self.assertEqual(result['decision'],'ARTIFICIAL_SIGNAL');self.assertEqual(len(result['contrasts']),8)
        losses['flex_context'][:,1]=.5
        self.assertEqual(primary_gate(losses,19,2000)['decision'],'STOP_ARTIFICIAL_STRONG_CONTROL_ABSORPTION')
        losses['flex_context'][:]=1
        self.assertEqual(primary_gate(losses,19,2000)['decision'],'STOP_ARTIFICIAL_STRONG_CONTROL_ABSORPTION')
if __name__=='__main__':unittest.main()
