import io
import unittest
from copy import deepcopy
from dataclasses import replace

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scipy.stats import gamma
import torch

from test_virtual_he_mobile_budget import pool_witness
from tools.research_hub_20261016.virtual_he_compartments import arrival_state_fractions
from tools.research_hub_20261016.virtual_he_crossfit_gate import (
    FoldCore,fit_crossfit_gate,fit_gate_moments,gate_influence,load_crossfit_predictor,save_crossfit_predictor)
from tools.research_hub_20261016.virtual_he_profile import ProfiledNativePredictor
from tools.research_hub_20261016.virtual_he_spatial_gate import spatial_section,diagnose_arrival_alias
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualHETranscriptome,VirtualTranscriptomeConfig


def arrival_fixture(rate,group,age_grid=(0.,.25,1.,4.),constants=(.25,.5,.75,1.),truth_age=1.):
    m=torch.tensor([[0.,0.,0.,0.],[0.,0.,0.,0.],[9.,1.,1.,9.]],dtype=torch.double)
    b=m.clone()
    b[2]=m.new_tensor([1.,9.,9.,1.])
    def at_age(t):
        return arrival_state_fractions(*[m.new_tensor(v) for v in (rate,.2,.6,.1)],t)[0].item()
    parts=pool_witness(m,b)
    candidates={("age",t):at_age(t) for t in age_grid}
    candidates.update({("constant",z):z for z in constants})
    profiles={}
    for key,value in candidates.items():
        columns=pool_witness(m,b,value)
        profiles[key]=(columns.protected_atoms,columns.eligible_atoms)
    parts.arrival_profiles=profiles
    y=pool_witness(m,b,at_age(truth_age)).molecular_atoms()[3]
    return spatial_section(group,parts,y,torch.ones_like(y,dtype=torch.bool)),y


class ArrivalChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(524)
        torch.set_num_threads(1)

    def test_erlang_survivor_oracle_and_rate_rescaling(self):
        rates=[torch.tensor(v,dtype=torch.double,requires_grad=True) for v in (1.8,.35,1.7,.08)]
        b,u,f,d=[x.item() for x in rates]
        generator=np.array([[-b-f,u],[b,-u-d]])
        for stages in (1,2,5):
            age=1.3
            mass,_=quad_vec(lambda t:expm(generator*t)[:,0]*gamma.pdf(t,stages,scale=age/stages),
                            0,60,epsabs=1e-12)
            observed=arrival_state_fractions(*rates,age,stages)
            np.testing.assert_allclose(observed.detach().numpy(),mass/mass.sum(),atol=1e-10)
            torch.testing.assert_close(observed,arrival_state_fractions(*(x*3 for x in rates),age/3,stages))
        self.assertTrue(torch.autograd.gradcheck(lambda *r:arrival_state_fractions(*r,1.2,3),tuple(rates)))
        zero=rates[0].new_zeros(())
        torch.testing.assert_close(arrival_state_fractions(zero,*rates[1:],1e4),zero.new_tensor([1.,0.]))
        torch.testing.assert_close(arrival_state_fractions(*rates,0.),zero.new_tensor([1.,0.]))

    def test_heterogeneous_regions_identify_age_on_declared_grid(self):
        rows=[arrival_fixture(rate,g)[0] for rate,g in zip((1.3/3,1.3,3.9),"ABC")]
        gate=fit_gate_moments(rows,"arrival_kinetic_spatial")
        self.assertEqual(gate["selected_age"],1.)
        self.assertEqual(gate["age_ties_at_roundoff"],[1.])
        self.assertLess(gate["gate_fitting_risk"]["stack"],1e-20)
        self.assertAlmostEqual(gate["matched_constant"]["gate_fitting_risk"]["stack"],2/3)
        self.assertEqual(len(gate_influence(rows,gate)),3)
        aliased=diagnose_arrival_alias(rows,gate)["constant"]
        self.assertAlmostEqual(aliased["pooled"]["cone_mse"],2/3)
        self.assertLess(aliased["group_specific_cone_mse"],1e-20)
        # The same kinetic contexts now occur within each group. Giving every
        # comparator group its own scale and mixture cannot absorb the effect.
        crossed=[dict(row,group=g) for g in "ABC" for row in rows]
        crossed_fit=fit_gate_moments(crossed,"arrival_kinetic_spatial")
        resolved=diagnose_arrival_alias(crossed,crossed_fit)["constant"]
        self.assertAlmostEqual(resolved["group_specific_cone_mse"],2/3)
        self.assertAlmostEqual(resolved["pooled"]["unrestricted_span_floor"],2/3)
        # Equal products of release fraction and arrival availability are
        # invisible at one binding rate. A second rate breaks that symmetry.
        def effective(f,t,b): return f/(1+t*b)
        self.assertEqual(effective(.5,1.,1.),effective(.375,.5,1.))
        self.assertNotEqual(effective(.5,1.,3.),effective(.375,.5,3.))
        flat=[arrival_fixture(1.3,g)[0] for g in "AB"]
        uncertain=fit_gate_moments(flat,"arrival_kinetic_spatial")
        self.assertGreater(len(uncertain["age_ties_at_roundoff"]),1)

    def test_destination_partition_precedes_capture_and_decode(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=3,scales_um=(.5,),
            kinetics_model="lifecycle",kinetic_classes=2,history_steps=2,history_distance_um=.4,
            max_offset_um=1.3,transit_speed_um=.7,burst_mode="mixture",marginalization="laplace",
            orientation_scope="territory",laplace_panels=5)
        core=VirtualHETranscriptome(cfg).double()
        model=ProfiledNativePredictor(core,[.3,-.2,.1],[.7,1.2],"joint")
        rgb=torch.rand(2,3,3,dtype=torch.double)*.7+.1
        grid=torch.eye(6,dtype=torch.double).reshape(6,2,3)
        labels=torch.tensor([[0,0,1],[0,1,1]])
        ages=(0.,.5,2.)
        pools,arrived=model.predict_arrival_pools(rgb,grid,1.,territories=labels,ages=ages,stages=2)
        torch.testing.assert_close(arrived.sum(1),pools[2].expand(len(ages),-1,-1))
        torch.testing.assert_close(arrived[0,0],pools[2])
        torch.testing.assert_close(arrived[0,1],torch.zeros_like(pools[2]))
        capture=grid[[1]]+.25*grid[[4]]
        _,subset=model.predict_arrival_pools(rgb,capture,1.,territories=labels,gene_indices=[2,0],
                                             ages=ages,stages=2)
        torch.testing.assert_close(subset,arrived[:,:,[1]][:,:,:,[2,0]]+.25*arrived[:,:,[4]][:,:,:,[2,0]])
        # Direct dense per-pixel oracle for a fixed-drive core and heterogeneous
        # destination/class coefficients. No averaging over the footprint first.
        fixed=VirtualHETranscriptome(replace(cfg,burst_mode="matched_mean")).double()
        fixed.load_state_dict(core.state_dict())
        with torch.no_grad():
            law_fields=[]
            for net in (fixed,core):
                out=net.predict(rgb,grid,1.,territories=labels,physical_shape=model.physical_shape)
                local=torch.nn.functional.softplus(net.lifecycle_map(out["program_state"][None]))[0].chunk(5)
                effects=(net.kinetic_rate_logits[:,:,None,None]+torch.einsum("krj,jhw->krhw",
                              net.class_context_response,out["regulatory_context"])).exp()
                k=(local[1][:,None]*effects[4]).flatten(0,1)
                u=(local[2][:,None]*effects[5]).flatten(0,1)
                db=(local[4][:,None]*effects[7]).flatten(0,1)
                df=out["mobile_decay_rate"]
                diag=torch.stack((torch.stack((-k-df,u),-1),torch.stack((k,-u-db),-1)),-2)
                resolvent=torch.linalg.inv(torch.eye(2,dtype=k.dtype)-.25*diag)
                state=(resolvent@resolvent)[...,0]
                shares=state/state.sum(-1,keepdim=True)
                deposited=shares*out["deposited"][...,None]
                law_fields.append(torch.einsum("phwk,pg,shw->ksg",deposited,out["gene_composition"],grid))
            torch.testing.assert_close(arrived[1],.7*law_fields[0]+1.2*law_fields[1])
        arrived[1,1].sum().backward()
        self.assertGreater(core.lifecycle_map.weight.grad.abs().sum().item(),0.)

    def test_matched_exponential_cannot_separate_free_loss_at_fixed_deposits(self):
        rows=[]
        m=torch.tensor([[0.,0.,0.,0.],[0.,0.,0.,0.],[45.,5.,5.,45.]],dtype=torch.double)
        b=m.clone(); b[2]=m.new_tensor([5.,45.,45.,5.])
        for group,loss,first in zip("ABC",(0.,1.875,5.625),(29.,28.,27.)):
            parts=pool_witness(m,b)
            profiles={}
            for law,n in (("age",2),("exponential",1)):
                for age in (0.,.5,2.,4.):
                    z=arrival_state_fractions(*[m.new_tensor(v) for v in (2.,0.,loss,.5)],age,n)[0].item()
                    variant=pool_witness(m,b,z)
                    profiles[law,age]=(variant.protected_atoms,variant.eligible_atoms)
            for z in (0.,.25,.5,1.):
                variant=pool_witness(m,b,z)
                profiles["constant",z]=(variant.protected_atoms,variant.eligible_atoms)
            parts.arrival_profiles=profiles
            y=m.new_tensor([[first],[first],[50-first],[50-first]])
            rows.append(spatial_section(group,parts,y,y.bool()))
        gate=fit_gate_moments(rows,"arrival_kinetic_spatial")
        self.assertEqual(gate["selected_age"],2.)
        self.assertLess(gate["score"],1e-20)
        for control in ("matched_constant","matched_exponential"):
            self.assertAlmostEqual(gate[control]["score"],2/3)

    def test_fold_fit_selected_age_and_new_query(self):
        core=VirtualHETranscriptome(VirtualTranscriptomeConfig(genes=2,programs=2,channels=2,
            scales_um=(.4,),history_steps=1,history_distance_um=0.,max_offset_um=.6,
            kinetics_model="lifecycle",burst_mode="shared",marginalization="laplace",laplace_panels=4)).double()
        def factory(rows):return FoldCore(deepcopy(core),(),("a","b"),"seed524")
        labels=torch.tensor([[0,0,1,1]])
        masks=torch.eye(4,dtype=torch.double).reshape(4,1,4)
        data=[dict(group_id=g,image=torch.rand(1,4,3,dtype=torch.double)*.6+.2,spot_masks=masks,
             observed_mask=torch.ones(4,2,dtype=torch.bool),counts=torch.tensor([[2,1],[4,3],[2,2],[3,5]])+i,
             tissue=torch.ones(1,4),pixel_size_um=1.,budget_regions=labels) for i,g in enumerate("ABC")]
        model,report=fit_crossfit_gate(data,factory,gene_ids=["a","b"],kind="arrival_kinetic_spatial",
            arrival_age_grid=(.25,1.),constant_grid=(.4,.9),arrival_stages=2,
            profile_options=dict(log_bound=0.,rounds=0))
        self.assertEqual(len(report["gate"]["profiled_scores"]),6)
        self.assertIn("matched_exponential",report["gate"])
        self.assertEqual(model.fit_ancestry["selected_age"],report["gate"]["selected_age"])
        with torch.no_grad():
            model.endpoints.copy_(model.endpoints.new_tensor([.1,.1,.2,.3,.2,.1]))
            model.burst.core.gene_logits[:,0].add_(.8)
            im=torch.rand(1,4,3,dtype=torch.double)*.6+.2
            parts=model.predict_availability(im,masks,1.,budget_regions=labels)
            stream=io.BytesIO()
            save_crossfit_predictor(model,stream,dict(gene_ids=["a","b"],pixel_size_um=1.,
                                   fitting_group_ids=list("ABC"),stain_convention="RGB"))
            stream.seek(0)
            loaded,_=load_crossfit_predictor(stream)
            for key in ("constant","exponential"):
                control=loaded.fitted_arrival_control(key)
                self.assertTrue(bool(torch.isfinite(control(im,masks,1.,budget_regions=labels)).all()))
            query=masks[[0]]+.4*masks[[3]]
            got=loaded(im,query,1.,budget_regions=labels,gene_indices=[1])
            torch.testing.assert_close(got,parts.sum(0)[[0],1:]+.4*parts.sum(0)[[3],1:])
