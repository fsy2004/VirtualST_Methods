import copy
from dataclasses import replace
import tempfile
import time
import unittest
from unittest.mock import patch
import torch
from stream_fixture import setup_at,dense_loss,gradients
from virtualst.native_response_stream_v001 import learning
from virtualst.native_response_stream_v001.contracts import StreamLimits

class FullBReplayTests(unittest.TestCase):
    def compare(self,mode='inverse',beta=0.,alpha=1.,objective='inverse'):
        with tempfile.TemporaryDirectory() as temp:
            model,cases,stream,stores,limits=setup_at(temp,mode=mode)
            reference=dense_loss(model,cases,beta=beta,alpha=alpha,objective=objective)
            reference.backward();expected=gradients(model);value=float(reference.detach());model.zero_grad(set_to_none=True);model.clear_caches()
            report=learning.backward_native(model,stream,stores,limits=limits,beta=beta,alpha=alpha,objective=objective)
            actual=gradients(model);self.assertTrue(report['complete']);self.assertAlmostEqual(value,report['loss'],places=10)
            self.assertEqual(report['case_order'],[c.case_id for c in cases])
            self.assertEqual(report['patient_denominators'],{'p1':21,'p2':12})
            self.assertLessEqual(report['max_image_supports'],limits.support_block)
            self.assertLessEqual(report['max_gene_block_elements'],limits.support_block*limits.gene_block)
            for name,g in expected.items():
                self.assertEqual(g is None,actual[name] is None,name)
                if g is not None:torch.testing.assert_close(actual[name],g,rtol=5e-4,atol=3e-8,msg=name)
            image=[g for n,g in actual.items() if n.startswith('encoder.') and g is not None]
            self.assertTrue(image);self.assertGreater(max(float(g.abs().max()) for g in image),1e-10)
            self.assertEqual(report['image_no_grad_blocks'],report['image_replay_blocks'])
            return report

    def test_complete_inverse_all_named_gradients_and_nonuniform_patient_masks(self):self.compare()
    def test_direct_all_active_gradients_and_inactive_none(self):self.compare(mode='direct')
    def test_curriculum_and_fixed_deployed_alpha_paths(self):self.compare(beta=.4,alpha=.37,objective='deployed')
    def test_alpha_zero_still_preserves_connected_response_gradients(self):self.compare(alpha=0.,objective='deployed')

    def test_one_complete_optimizer_update_matches_same_objective_full_graph(self):
        with tempfile.TemporaryDirectory() as temp:
            model,cases,stream,stores,limits=setup_at(temp)
            before={n:p.detach().clone() for n,p in model.named_parameters()}
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=.01)
            initial=copy.deepcopy(opt.state_dict());dense_loss(model,cases).backward();opt.step()
            expected={n:p.detach().clone() for n,p in model.named_parameters()}
            expected_opt=copy.deepcopy(opt.state_dict())
            with torch.no_grad():
                for n,p in model.named_parameters():
                    if not torch.equal(p,before[n]):p.copy_(before[n])
            opt.load_state_dict(initial);model.zero_grad(set_to_none=True);model.clear_caches()
            report=learning.step_native(model,stream,stores,opt,limits=limits)
            self.assertTrue(report['complete'],report);self.assertEqual(report['optimizer_committed'],1)
            for n,p in model.named_parameters():torch.testing.assert_close(p,expected[n],rtol=5e-5,atol=2e-7,msg=n)
            for k,state in expected_opt['state'].items():
                for name,value in state.items():torch.testing.assert_close(opt.state_dict()['state'][k][name],value,rtol=8e-4,atol=3e-8)

    def test_failed_adjoint_rolls_back_values_optimizer_and_retains_live_work(self):
        with tempfile.TemporaryDirectory() as temp:
            model,cases,stream,stores,limits=setup_at(temp);original_features=learning._features;original_solve=learning.solve_response
            before={n:p.detach().clone() for n,p in model.named_parameters()}
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
            def zero(*a,**kw):
                h,r=original_features(*a,**kw);return h,r*0.
            def no_adjoint(*a,**kw):kw['max_iterations']=0;return original_solve(*a,**kw)
            with patch.object(learning,'_features',side_effect=zero),patch.object(learning,'solve_response',side_effect=no_adjoint):
                report=learning.step_native(model,stream,stores,opt,limits=limits)
            self.assertFalse(report['complete']);self.assertEqual(report['optimizer_rolled_back'],1)
            self.assertTrue(any(x['solver_report'].get('backward',{}).get('calls_failed',0) for x in report['gradient']['response_work']))
            self.assertFalse(opt.state_dict()['state'])
            for n,p in model.named_parameters():self.assertTrue(torch.equal(p,before[n]),n)

    def test_late_verification_failure_rolls_back_optimizer_rng_and_flags(self):
        with tempfile.TemporaryDirectory() as temp:
            model,cases,stream,stores,limits=setup_at(temp);before={n:p.detach().clone() for n,p in model.named_parameters()}
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4);rng=torch.get_rng_state().clone()
            def fail(*a,**kw):
                next(model.parameters()).requires_grad_(False);model.training=True;torch.rand(2)
                raise RuntimeError('LATE_VERIFY_FAILURE')
            with patch.object(learning,'loss_native',side_effect=fail):report=learning.step_native(model,stream,stores,opt,limits=limits)
            self.assertFalse(report['complete']);self.assertEqual(report['optimizer_returned'],1)
            self.assertEqual(report['optimizer_committed'],0);self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertFalse(opt.state_dict()['state']);self.assertFalse(model.training);model._validate()
            for n,p in model.named_parameters():self.assertTrue(torch.equal(p,before[n]),n)

    def test_optimizer_subset_or_foreign_parameter_rejected_before_step(self):
        with tempfile.TemporaryDirectory() as temp:
            model,_,stream,stores,limits=setup_at(temp);active=[p for p in model.parameters() if p.requires_grad]
            for params in (active[:-1],active+[torch.nn.Parameter(torch.ones(1))]):
                with self.assertRaises(ValueError):learning.step_native(model,stream,stores,torch.optim.AdamW(params),limits=limits)

    def test_current_tensor_replacement_data_mutation_and_roster_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            model,_,stream,stores,limits=setup_at(temp);p=stream[0].prepared;old=p.fixed
            p.fixed=old.clone()
            with self.assertRaises(ValueError):p.validate()
            p.fixed=old;p.fixed.data[0,0]+=.1
            with self.assertRaises(ValueError):p.validate()
            stream[1].counts.data[0,0]+=.1
            with self.assertRaises(ValueError):stream[1].validate()
            with self.assertRaises(ValueError):learning.backward_native(model,stream[:1],{stream[0].case_id:stores[stream[0].case_id]},limits=limits)

    def test_gene_workspace_and_invalid_objective_controls_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as temp:
            model,_,stream,stores,limits=setup_at(temp)
            with self.assertRaises(learning.IncompleteReplay):learning.backward_native(model,stream,stores,limits=replace(limits,max_work_bytes=10))
            for kw in (dict(beta=float('nan')),dict(alpha=-.1),dict(objective='implicit'),dict(alpha=.4)):
                with self.assertRaises(ValueError):learning.loss_native(model,stream,stores,limits=limits,**kw)

    def test_changed_preparation_and_selected_state_detected_within_traversal(self):
        with tempfile.TemporaryDirectory() as temp:
            model,_,stream,stores,limits=setup_at(temp);original=stores['c1'].features;called=[]
            def altered(*args,**kwargs):
                value=original(*args,**kwargs)
                if not called:
                    called.append(True);model.preparation._V.data[0,0]+=.1
                return value
            with patch.object(stores['c1'],'features',side_effect=altered):
                with self.assertRaises(learning.IncompleteReplay):learning.loss_native(model,stream,stores,limits=limits)

if __name__=='__main__':unittest.main()
