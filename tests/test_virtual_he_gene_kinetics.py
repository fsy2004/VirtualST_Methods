import io
import unittest
import torch
from tools.research_hub_20261016.virtual_he_gene_kinetics import kinetic_factorization, split_birth_and_rates
from tools.research_hub_20261016.virtual_he_compartments import lifecycle_step
from tools.research_hub_20261016.virtual_he_transport import route_program_mass
from tools.research_hub_20261016.virtual_he_territories import route_territory_mass
from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome,VirtualTranscriptomeConfig,save_predictor,load_predictor)


class GeneKineticsChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(59)

    def test_dense_gene_oracle_through_competition(self):
        w=torch.rand(2,3,dtype=torch.double).softmax(-1)
        a=torch.rand(3,2,dtype=torch.double).softmax(-1)
        z,v=kinetic_factorization(w,a)
        birth=torch.rand(2,2,3,dtype=torch.double)
        rates=torch.rand(8,2,2,3,dtype=torch.double)+.1
        log_mod=torch.randn(8,2,2,3,dtype=torch.double)*.3
        b,k=split_birth_and_rates(birth,rates,z,log_mod)
        torch.testing.assert_close(b.reshape(2,2,2,3).sum(1),birth)
        torch.testing.assert_close(torch.einsum('pr,prg->pg',z,v.reshape(2,2,3)),w)
        pools=torch.zeros(4,*b.shape,dtype=torch.double)
        joint=w[:,None,:]*a.T[None]
        dense_birth=(birth[:,None,None]*joint[:,:,:,None,None]).flatten(0,2)
        dense_rates=k[:, :, None].expand(-1,-1,3,-1,-1).flatten(1,2)
        dense=torch.zeros(4,*dense_birth.shape,dtype=torch.double)
        def step(x,b,k):
            dr,df,export,mat,bind,unbind,du,db=k
            return lifecycle_step(x,b,torch.stack((du,dr,df,db)),mat,export,bind,unbind,.1)
        for _ in range(10):
            pools=step(pools,b,k);dense=step(dense,dense_birth,dense_rates)
        offsets=torch.tensor([.6,.6,-.8,-.8],dtype=torch.double)
        polarity=torch.zeros(2,2,3,dtype=torch.double);polarity[0]=1
        permeability=torch.ones(2,3,dtype=torch.double);capacity=permeability*.1
        tissue=permeability.bool()
        def routed(x,offset,survival):
            r=route_program_mass(x[2],torch.ones_like(x[2]),offset,polarity,permeability,capacity,tissue,1.,transit_survival=survival)
            torch.testing.assert_close((r['field']+r['lost']).sum((1,2)),x[2].sum((1,2)))
            return r['field']+x[1]+x[3]
        survival=torch.exp(-k[1]*offsets.abs()[:,None,None]/2.)
        compressed=torch.einsum('khw,kg->ghw',routed(pools,offsets,survival),v)
        oracle=routed(dense,offsets.repeat_interleave(3),survival.repeat_interleave(3,0)).reshape(2,2,3,2,3).sum((0,1))
        torch.testing.assert_close(compressed,oracle)

    def test_shared_rate_collapse_and_reload(self):
        cfg=dict(genes=4,programs=2,channels=4,scales_um=(1.,),history_steps=2,
                 history_distance_um=.5,max_offset_um=.8,kinetics_model='lifecycle',
                 orientation_scope='territory',marginalization='laplace',transit_speed_um=2.)
        base=VirtualHETranscriptome(VirtualTranscriptomeConfig(**cfg)).double()
        split=VirtualHETranscriptome(VirtualTranscriptomeConfig(**cfg,kinetic_classes=3)).double()
        split.load_state_dict(base.state_dict(),strict=False)
        with torch.no_grad(): split.kinetic_rate_logits.zero_()
        image=torch.rand(4,4,3,dtype=torch.double)*.7+.2
        tissue=torch.ones(4,4,dtype=torch.bool); masks=torch.eye(16,dtype=torch.double).reshape(16,4,4)
        territory=torch.tensor([[0,0,1,1]]*4)
        for mode in ('local','history','localization','joint'):
            args=dict(tissue=tissue,territories=territory,mode=mode)
            torch.testing.assert_close(base.predict(image,masks,1.,**args)['counts'],
                                       split.predict(image,masks,1.,**args)['counts'])
        with torch.no_grad():
            split.kinetic_rate_logits[1].copy_(torch.tensor([-.7,0.,.7]))
            split.class_context_response.normal_(std=.2)
        result=split.predict(image,masks,1.,tissue,territories=territory)
        torch.testing.assert_close((result['program_field']+result['transport_loss']).sum((1,2)),
                                   result['birth_budgets'].sum((1,2)))
        subset=split.predict(image,masks[:2],1.,tissue,territories=territory,gene_indices=[3,1])
        torch.testing.assert_close(result['counts'][:2][:,[3,1]],subset['counts'])
        result['counts'].square().sum().backward()
        for p in (split.gene_class_logits,split.class_context_response,split.regulatory_context_map.weight):
            self.assertTrue(bool(torch.isfinite(p.grad).all()))
            self.assertGreater(float(p.grad.abs().sum()),0.)
        saved=io.BytesIO();save_predictor(split,saved,dict(gene_ids=list('abcd'),pixel_size_um=1.,stain_convention='RGB',fitting_group_ids=[]))
        saved.seek(0);restored,_=load_predictor(saved)
        torch.testing.assert_close(result['counts'],restored.predict(image,masks,1.,tissue,territories=territory)['counts'])

    def test_context_changes_gene_ratio_before_readout(self):
        w=torch.tensor([[.5,.5]],dtype=torch.double);a=torch.eye(2,dtype=torch.double)
        z,v=kinetic_factorization(w,a)
        birth=torch.ones(1,1,2,dtype=torch.double);rates=torch.ones(8,1,1,2,dtype=torch.double)
        mod=torch.zeros(8,2,1,2,dtype=torch.double)
        mod[1,:,0]=torch.tensor([[-2.,2.],[2.,-2.]])
        b,k=split_birth_and_rates(birth,rates,z,mod)
        x=torch.zeros(4,*b.shape,dtype=torch.double)
        for _ in range(100):
            dr,df,exp,mat,bind,unbind,du,db=k
            x=lifecycle_step(x,b,torch.stack((du,dr,df,db)),mat,exp,bind,unbind,.02)
        counts=torch.einsum('khw,kg->hwg',x[1]+x[2]+x[3],v)[0]
        self.assertGreater(float(counts[0,0]),float(counts[0,1]))
        self.assertLess(float(counts[1,0]),float(counts[1,1]))
        torch.testing.assert_close(counts[0],counts[1].flip(0))

    def test_transit_loss_and_blocked_departure(self):
        mobile=torch.zeros(2,1,1,3,dtype=torch.double);mobile[:,:,0,1]=1.
        tissue=torch.ones(1,3,dtype=torch.bool);ones=torch.ones(1,3,dtype=torch.double)
        polarity=torch.stack((ones,ones*0));survival=torch.full((1,1,3),.25,dtype=torch.double)
        args=(mobile,torch.zeros(1,3,dtype=torch.long),torch.tensor([.5]),
              torch.tensor([1.]),polarity,ones,ones*.1,tissue,1.)
        r=route_territory_mass(*args,transit_survival=survival)
        torch.testing.assert_close(r['lost'].sum(),ones.new_tensor(.75))
        torch.testing.assert_close(r['deposited'].sum(),ones.new_tensor(.25*.1/(.25+.1)))
        torch.testing.assert_close((r['field']+r['lost']).sum(),ones.new_tensor(1.))
        blocked=list(args);blocked[5]=ones*0
        r=route_territory_mass(*blocked,transit_survival=survival)
        self.assertEqual(float(r['lost'].sum()),0.)
        torch.testing.assert_close(r['field'],mobile[0])


if __name__=='__main__':unittest.main()
