"""Independent numerical identities for an anchored count-dependence component."""
from dataclasses import replace
import unittest

import torch

from virtualst.mean_preserving_circuit import anchor_count_mean,separated_count_losses,assert_disjoint_parameters
from virtualst.molecular_circuit import CircuitState,mean,prior_marginals
from virtualst.observation import CountObservation


torch.set_num_threads(1)


class MeanPreservingCountChecks(unittest.TestCase):
    def setUp(self):
        self.mean_module=torch.nn.Linear(2,2,dtype=torch.float64)
        self.dep_module=torch.nn.Linear(2,2,dtype=torch.float64)
        self.x=torch.tensor([[.2,1.],[1.,-.4]],dtype=torch.float64)
        root=self.dep_module(self.x.mean(0)).log_softmax(0)
        transition=torch.tensor([[[.7,.3],[.2,.8]],[[.8,.2],[.4,.6]]],dtype=torch.float64).log()
        self.gates=CircuitState(root,transition,torch.zeros((2,2,1),dtype=torch.float64),
                                torch.tensor([-1,0,0]),torch.tensor([1,2]))
        self.dep_module.register_parameter('modulation',
            torch.nn.Parameter(torch.tensor([[1.,-.5],[-.7,.8]],dtype=torch.float64)))
        self.modulation=self.dep_module.modulation

    def test_prescribed_mean_and_stationary_rate_ratio_under_rich_changes(self):
        eta=self.mean_module(self.x)
        state=anchor_count_mean(self.gates,eta,self.modulation)
        torch.testing.assert_close(mean(state),eta.exp(),rtol=1e-13,atol=1e-13)
        ratio=state.log_rate[:,0]-state.log_rate[:,1]
        torch.testing.assert_close(ratio,(self.modulation[0]-self.modulation[1]).expand(2,-1))
        changed=anchor_count_mean(self.gates,eta,4*self.modulation)
        torch.testing.assert_close(mean(changed),eta.exp(),rtol=1e-13,atol=1e-13)
        # The mean constraint leaves genuinely different joint emission laws.
        self.assertGreater(float((state.log_rate-changed.log_rate).abs().max()),1)
        prior=prior_marginals(self.gates)[self.gates.leaf_nodes]
        weighted=torch.einsum('nk,nkg->ng',prior,state.log_rate.exp())
        torch.testing.assert_close(weighted,eta.exp(),rtol=1e-13,atol=1e-13)

    def test_joint_gradient_cannot_move_independent_mean_branch(self):
        eta=self.mean_module(self.x)
        obs=CountObservation(('a','b'),('g1','g2'),torch.tensor([[0.,3.],[2.,float('nan')]],dtype=torch.float64),
            torch.tensor([[True,True],[True,False]]),'constructed assay','constructed supports','constructed native counts')
        losses=separated_count_losses(eta,self.gates,self.modulation,obs,
            mean_module=self.mean_module,dependence_module=self.dep_module)
        mean_parameters=tuple(self.mean_module.parameters())
        gradients=torch.autograd.grad(losses.dependence_nll,mean_parameters,allow_unused=True,retain_graph=True)
        self.assertTrue(all(value is None for value in gradients))
        dependency=tuple(self.dep_module.parameters())
        unused=torch.autograd.grad(losses.mean_score,dependency,allow_unused=True,retain_graph=True)
        self.assertTrue(all(value is None for value in unused))
        before=tuple(parameter.detach().clone() for parameter in mean_parameters)
        optimizer=torch.optim.SGD(self.dep_module.parameters(),lr=.1)
        optimizer.zero_grad();losses.dependence_nll.backward();optimizer.step()
        for old,new in zip(before,mean_parameters):
            torch.testing.assert_close(old,new,rtol=0,atol=0)

    def test_single_state_and_invalid_or_shared_parameter_contracts(self):
        gates=CircuitState(torch.zeros(1,dtype=torch.float64),torch.empty((0,1,1),dtype=torch.float64),
            torch.zeros((1,1,1),dtype=torch.float64),torch.tensor([-1]),torch.tensor([0]))
        eta=torch.tensor([[.1,-1.]],dtype=torch.float64)
        state=anchor_count_mean(gates,eta,torch.tensor([[5.,-3.]],dtype=torch.float64))
        torch.testing.assert_close(state.log_rate[:,0,:],eta,atol=1e-14,rtol=1e-14)
        with self.assertRaises(ValueError):
            assert_disjoint_parameters(self.mean_module,self.mean_module)
        with self.assertRaises(ValueError):
            anchor_count_mean(gates,eta,torch.zeros((2,2),dtype=torch.float64))


if __name__=='__main__':
    unittest.main()
