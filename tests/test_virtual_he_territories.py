"""Constructed mathematical checks; no biological efficacy experiment."""
import io
from itertools import product
import unittest
import torch
from tools.research_hub_20261016.virtual_he_territories import marginal_acceptance, route_territory_mass
from tools.research_hub_20261016.virtual_he_transport import route_program_mass
from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome, VirtualTranscriptomeConfig, save_predictor, load_predictor)


class TerritoryChecks(unittest.TestCase):
    def test_two_territory_witness_and_gradients(self):
        q = torch.tensor([0., 1., 0., 1.], dtype=torch.double, requires_grad=True)
        labels = torch.tensor([0, 0, 1, 1]); signs = torch.tensor([0, 1, 0, 1])
        p = torch.tensor([.5, .5], dtype=torch.double, requires_grad=True)
        c = torch.tensor(1., dtype=torch.double, requires_grad=True)
        result = marginal_acceptance(q, labels, signs, p, c)
        torch.testing.assert_close(result.sum(), c.new_tensor(5/12))
        self.assertTrue(torch.autograd.gradcheck(lambda q,p,c: marginal_acceptance(q,labels,signs,p,c), (q,p,c)))

    def test_full_configuration_oracle(self):
        torch.manual_seed(59)
        mobile = torch.rand(2, 2, 3, 4, dtype=torch.double, requires_grad=True)
        territory = torch.tensor([[0,0,1,1]]*3)
        p = torch.tensor([.3,.7], dtype=torch.double, requires_grad=True)
        polarity = torch.randn(2,3,4,dtype=torch.double)*.2
        permeability = torch.rand(3,4,dtype=torch.double)*.5+.5
        tissue = torch.ones(3,4,dtype=torch.bool); tissue[0,1] = False
        capacity = torch.rand(3,4,dtype=torch.double,requires_grad=True)
        offsets = torch.tensor([.8,-1.3],dtype=torch.double)
        local = route_territory_mass(mobile,territory,p,offsets,polarity,permeability,capacity,tissue,1.)
        brute = {k: torch.zeros_like(mobile[0]) for k in local}
        for bits in product((0,1),repeat=2):
            z = torch.tensor(bits); select=z[territory].bool()[None]
            pool=torch.where(select,mobile[1],mobile[0])
            field=route_program_mass(pool,torch.ones_like(pool),offsets,
                polarity*(2*select-1),permeability,capacity,tissue,1.)
            weight=torch.where(z.bool(),p,1-p).prod()
            brute={k:brute[k]+weight*field[k] for k in brute}
        for k in local: torch.testing.assert_close(local[k],brute[k])
        for a,b in zip(torch.autograd.grad(local['field'].square().sum(),(mobile,p,capacity),retain_graph=True),
                       torch.autograd.grad(brute['field'].square().sum(),(mobile,p,capacity))):
            torch.testing.assert_close(a,b)
        mean=(1-p[territory][None])*mobile[0]+p[territory][None]*mobile[1]
        torch.testing.assert_close(local['field'].sum((1,2)),mean.sum((1,2)))
        self.assertTrue(bool((local['deposited'].sum(0)<=capacity+1e-12).all()))
        self.assertTrue(bool((local['retained']>=-1e-12).all()))

    def test_model_modes_reload_and_single_territory(self):
        torch.manual_seed(59); torch.set_num_threads(1)
        cfg=dict(genes=3,programs=2,channels=4,history_steps=2,
                 history_distance_um=.5,max_offset_um=.8,scales_um=(1.,))
        global_model=VirtualHETranscriptome(VirtualTranscriptomeConfig(**cfg)).double()
        model=VirtualHETranscriptome(VirtualTranscriptomeConfig(**cfg,orientation_scope='territory')).double()
        model.load_state_dict(global_model.state_dict())
        image=torch.rand(4,4,3,dtype=torch.double)*.7+.2
        tissue=torch.ones(4,4,dtype=torch.bool)
        masks=torch.eye(16,dtype=torch.double).reshape(16,4,4)
        territory=torch.zeros(4,4,dtype=torch.long)
        for mode in ('local','history','localization','joint'):
            a=global_model.predict(image,masks,1.,tissue,mode=mode)
            b=model.predict(image,masks,1.,tissue,mode=mode,territories=territory)
            torch.testing.assert_close(a['counts'],b['counts'])
        territory[:,2:]=1
        full=model.predict(image,masks,1.,tissue,territories=territory)
        subset=model.predict(image,masks[:2],1.,tissue,territories=territory,gene_indices=[2,0])
        torch.testing.assert_close(full['counts'][:2][:,[2,0]],subset['counts'])
        full['counts'].square().sum().backward()
        self.assertTrue(bool(torch.isfinite(model.orientation_map.weight.grad).all()))
        saved=io.BytesIO()
        save_predictor(model,saved,dict(gene_ids=['a','b','c'],pixel_size_um=1.,stain_convention='RGB',fitting_group_ids=[]))
        saved.seek(0); loaded,_=load_predictor(saved)
        torch.testing.assert_close(full['counts'],loaded.predict(image,masks,1.,tissue,territories=territory)['counts'])


if __name__ == '__main__': unittest.main()
