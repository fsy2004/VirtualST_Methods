import io
import unittest
import torch
from tools.research_hub_20261016.virtual_he_compartments import lifecycle_step
from tools.research_hub_20261016.virtual_he_transport import route_program_mass
from tools.research_hub_20261016.virtual_he_territories import marginal_acceptance, laplace_acceptance
from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome, VirtualTranscriptomeConfig, save_predictor, load_predictor)


class LifecycleChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(59)

    def test_implicit_mass_balance_and_matrix_oracle(self):
        pools=torch.rand(4,dtype=torch.double)
        decay=torch.rand(4,dtype=torch.double)
        birth,mat,exp,bind,unbind = torch.rand(5,dtype=torch.double)
        dt=.3
        got=lifecycle_step(pools,birth,decay,mat,exp,bind,unbind,dt)
        generator=-torch.diag(decay+torch.stack((mat,exp,bind,unbind)))
        generator[1,0]=mat; generator[2,1]=exp; generator[3,2]=bind; generator[2,3]=unbind
        rhs=pools+dt*torch.stack((birth,birth*0,birth*0,birth*0))
        expected=torch.linalg.solve(torch.eye(4,dtype=torch.double)-dt*generator,rhs)
        torch.testing.assert_close(got,expected)
        torch.testing.assert_close((got-pools).sum(),dt*(birth-(decay*got).sum()))
        self.assertTrue(bool((got>=0).all()))
        # With no input or degradation, reversible binding preserves all RNA.
        zero=torch.zeros_like(birth)
        held=lifecycle_step(pools,zero,decay*0,mat,exp,bind,unbind,100.)
        torch.testing.assert_close(held.sum(),pools.sum())

    def test_laplace_bounds_accuracy_and_gradient(self):
        q=torch.rand(12,dtype=torch.double,requires_grad=True)
        territory=torch.arange(3).repeat_interleave(4)
        signs=torch.tensor([0,0,1,1]*3)
        p=torch.tensor([.2,.6,.9],dtype=torch.double,requires_grad=True)
        c=torch.tensor(.7,dtype=torch.double,requires_grad=True)
        exact=marginal_acceptance(q,territory,signs,p,c)
        lo,hi=laplace_acceptance(q,territory,signs,p,c,128)
        self.assertTrue(bool((lo<=exact+1e-12).all() and (hi>=exact-1e-12).all()))
        torch.testing.assert_close(lo,exact,rtol=2e-4,atol=1e-8)
        for a,b in zip(torch.autograd.grad(lo.sum(),(q,p,c)),torch.autograd.grad(exact.sum(),(q,p,c))):
            torch.testing.assert_close(a,b,rtol=2e-3,atol=1e-6)
        # 32 independent territories: no joint-sign enumeration is performed.
        q=torch.rand(64,dtype=torch.double)
        lo,hi=laplace_acceptance(q,torch.arange(32).repeat_interleave(2),
                                torch.tensor([0,1]*32),torch.full((32,),.5),c,128)
        self.assertTrue(bool(torch.isfinite(lo).all() and (lo>=0).all()))
        self.assertLessEqual(float(lo.sum()),float(c))
        logits=torch.tensor([-1000.,1000.],requires_grad=True)
        saturated,_=laplace_acceptance(torch.ones(4),torch.tensor([0,0,1,1]),
            torch.tensor([0,1,0,1]),logits.sigmoid(),torch.tensor(1.))
        saturated.sum().backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_retention_changes_space_at_equal_mature_total(self):
        end=[]
        for export in (4.,.1):
            pool=torch.zeros(4,dtype=torch.double)
            scalar=lambda x: torch.tensor(x,dtype=torch.double)
            for step in range(200):
                pool=lifecycle_step(pool,scalar(1. if step<100 else 0.),
                    torch.full((4,),.2,dtype=torch.double),scalar(4.),scalar(export),
                    scalar(0.),scalar(0.),.01)
            end.append(pool)
        torch.testing.assert_close(end[0][1:].sum(),end[1][1:].sum())
        deposits=[]
        for pool in end:
            mobile=torch.zeros(1,1,3,dtype=torch.double); mobile[0,0,1]=pool[2]
            field=route_program_mass(mobile,torch.ones_like(mobile),torch.ones(1),
                torch.tensor([[[1.,1.,1.]],[[0.,0.,0.]]]),torch.ones(1,3),
                torch.ones(1,3),torch.ones(1,3,dtype=torch.bool),1.)
            deposits.append(field['deposited'][0,0,2])
        self.assertGreater(float(deposits[0]),3*float(deposits[1]))

    def test_integrated_lifecycle_laplace_and_reload(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=4,scales_um=(1.,),
            history_steps=2,history_distance_um=.5,max_offset_um=.8,
            kinetics_model='lifecycle',orientation_scope='territory',marginalization='laplace')
        model=VirtualHETranscriptome(cfg).double()
        image=torch.rand(4,4,3,dtype=torch.double)*.7+.2
        tissue=torch.ones(4,4,dtype=torch.bool)
        masks=torch.eye(16,dtype=torch.double).reshape(16,4,4)
        territory=torch.tensor([[0,0,1,1]]*4)
        for mode in ('local','history','localization','joint'):
            result=model.predict(image,masks,1.,tissue,territories=territory,mode=mode)
            torch.testing.assert_close(result['program_field'].sum((1,2)),result['birth_budgets'].sum((1,2)))
            self.assertTrue(bool((result['retained']>=-1e-12).all()))
        result['counts'].square().sum().backward()
        self.assertGreater(float(model.lifecycle_map.weight.grad.abs().sum()),0.)
        self.assertTrue(bool(torch.isfinite(model.lifecycle_map.weight.grad).all()))
        saved=io.BytesIO(); save_predictor(model,saved,dict(gene_ids=['a','b','c'],pixel_size_um=1.,stain_convention='RGB',fitting_group_ids=[]))
        saved.seek(0); restored,_=load_predictor(saved)
        torch.testing.assert_close(result['counts'],restored.predict(image,masks,1.,tissue,territories=territory)['counts'])


if __name__=='__main__': unittest.main()
