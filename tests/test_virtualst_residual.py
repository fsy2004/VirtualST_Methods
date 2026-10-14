"""Unfitted repaired candidate; constructed baseline/gradient identities only."""
import unittest
import torch
from src.virtualst.model import CountQueryEstimator
from src.virtualst.observation import ImageCase
from src.virtualst.solver import SolverOptions

torch.set_num_threads(1)

def pair():
    torch.manual_seed(25)
    image=ImageCase('constructed','source',('i0','i1','i2'),
        torch.tensor([[.2,.6],[.5,-.1],[-.4,.3]],dtype=torch.float64),
        torch.tensor([[0,1],[1,2]]),'constructed','native','constructed H&E')
    q=torch.tensor([[.6,-.1],[.2,.5],[-.3,.7]],dtype=torch.float64)
    kwargs=dict(assay=image.assay,support=image.support,prior_source='fixed constructed q',
        prior_fit_groups=('source',),hidden_width=2,
        options=SolverOptions(atol=1e-12,rtol=1e-10,linear_rtol=1e-11,linear_atol=1e-14))
    base=CountQueryEstimator(2,('g0','g1','g2'),q,('g0','g2'),family='direct_mlp',**kwargs)
    base.fit_preprocessing((image,))
    with torch.no_grad():
        base.explicit[-1].weight.copy_(torch.tensor([[.4,-.2],[.1,.3]],dtype=torch.float64))
        base.explicit[-1].bias.copy_(torch.tensor([.2,-.15],dtype=torch.float64))
        base.intercept.copy_(torch.tensor([.1,-.2,.3],dtype=torch.float64))
    residual=CountQueryEstimator(2,('g0','g1','g2'),q,('g0','g2'),family='residual_state',**kwargs)
    residual.anchor_to_direct(base)
    return image,base,residual

class ResidualChecks(unittest.TestCase):
    def test_zero_correction_exactly_preserves_nonconstant_base(self):
        image,base,residual=pair()
        expected=base(image)
        actual=residual(image)
        self.assertGreater(float(expected.log_mean.std()),.05)
        torch.testing.assert_close(actual.log_mean,expected.log_mean,atol=0,rtol=0)
        torch.testing.assert_close(actual.state,expected.state,atol=0,rtol=0)
        self.assertEqual(actual.diagnostics['solver']['correction_state_norm'],0.)
        self.assertEqual(actual.diagnostics['solver']['newton_steps'],0)

    def test_zero_correction_preserves_base_gradient_and_trains_residual(self):
        image,base,residual=pair()
        weight=torch.arange(1.,10.,dtype=torch.float64).reshape(3,3)
        (base(image).log_mean*weight).sum().backward()
        (residual(image).log_mean*weight).sum().backward()
        base_params=dict(base.named_parameters())
        for name,value in residual.named_parameters():
            if name in base_params and base_params[name].grad is not None:
                torch.testing.assert_close(value.grad,base_params[name].grad,atol=2e-10,rtol=2e-10)
        self.assertGreater(float(residual.residual_drive.bias.grad.norm()),0.)

    def test_nonzero_correction_implicit_gradient_and_shared_queries(self):
        image,base,residual=pair()
        with torch.no_grad():
            residual.residual_drive.bias.copy_(torch.tensor([.07,-.03],dtype=torch.float64))
        value=residual(image).log_mean.square().sum()
        value.backward()
        gradient=residual.residual_drive.bias.grad.clone()
        numerical=torch.empty_like(gradient)
        with torch.no_grad():
            for j in range(2):
                residual.residual_drive.bias[j]+=1e-5
                plus=residual(image).log_mean.square().sum()
                residual.residual_drive.bias[j]-=2e-5
                minus=residual(image).log_mean.square().sum()
                residual.residual_drive.bias[j]+=1e-5
                numerical[j]=(plus-minus)/2e-5
        torch.testing.assert_close(gradient,numerical,atol=2e-8,rtol=2e-6)
        state=residual.infer(image)
        torch.testing.assert_close(residual.query(state,('g2','g0')).log_mean,
                                   residual.query(state).log_mean[:,[2,0]])

if __name__=='__main__':unittest.main(verbosity=2)
