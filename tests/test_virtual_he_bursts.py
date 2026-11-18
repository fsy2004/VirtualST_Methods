import io
import itertools
import math
import unittest
from dataclasses import replace

import torch
from tools.research_hub_20261016.virtual_he_bursts import (
    PromoterLaw, burst_acceptance, promoter_law, capacity_matched_reference, fixed_drive_acceptance)
from tools.research_hub_20261016.virtual_he_territories import marginal_acceptance
from tools.research_hub_20261016.virtual_he_capture import CaptureEdgeVariation, CaptureProjector, PhysicalGrid
from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome, VirtualTranscriptomeConfig, save_predictor, load_predictor,
    training_objective)


def enumerate_edges(q, domain, sign, time, program, orientation, capacity, law):
    """Explicit probability table for tiny fixtures, independent of the transform."""
    phases,domains,programs,_ = law.multiplier.shape
    states = list(itertools.product((0,1),repeat=phases))
    local_rows,local_weights=[],[]
    for d in range(domains):
        rows,weights=[],[]
        path_prob={}
        for path in states:
            prob=law.initial[d,path[0]]
            for t in range(1,phases):
                prob=prob*law.transitions[t-1,d,path[t-1],path[t]]
            path_prob[path]=prob
        for shared in (True,False):
            share_prob = law.sharing[d] if shared else 1-law.sharing[d]
            for chosen in itertools.product(states,repeat=1 if shared else programs):
                weight=share_prob
                for chain in chosen:
                    weight=weight*path_prob[chain]
                for s in (0,1):
                    values=[]
                    for i,(dom,sig,t,p) in enumerate(zip(domain.tolist(),sign.tolist(),time.tolist(),program.tolist())):
                        chain=chosen[0 if shared else p]
                        values.append(q[i]*law.multiplier[t,d,p,chain[t]] if (dom,sig)==(d,s) else q[i]*0)
                    rows.append(torch.stack(values))
                    weights.append(weight*(orientation[d] if s else 1-orientation[d]))
        local_rows.append(torch.stack(rows))
        local_weights.append(torch.stack(weights))
    # The oracle fixture has exactly two territories.
    amounts=local_rows[0][:,None,:]+local_rows[1][None,:,:]
    weights=local_weights[0][:,None]*local_weights[1][None,:]
    return (weights[...,None]*amounts*capacity/(capacity+amounts.sum(-1,keepdim=True))).sum((0,1))


class Bursts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(516)
        torch.set_num_threads(1)

    def test_analytical_synchrony_at_matched_mean(self):
        q=torch.full((2,),.5,dtype=torch.double)
        ids=torch.zeros(2,dtype=torch.long)
        law=PromoterLaw(q[None],q.new_empty(0,1,2,2),q[:1,None],
                        q.new_tensor([[[[0.,2.],[0.,2.]]]]),q[:1],"shared")
        args=(q,ids,ids+1,ids,torch.arange(2),q.new_ones(1),q.new_tensor(1.))
        for mode,expected in (("shared",1/3),("independent",5/12),("mixture",3/8)):
            low,high=burst_acceptance(*args,replace(law,mode=mode),64)
            self.assertLessEqual(low.sum().item(),expected+1e-12)
            self.assertGreaterEqual(high.sum().item(),expected-1e-12)
            self.assertAlmostEqual(low.sum().item(),expected,places=7)

    def test_joint_markov_orientation_and_gradient_oracle(self):
        q=torch.rand(8,dtype=torch.double,requires_grad=True)
        d=torch.tensor([0,0,0,0,1,1,1,1]); s=torch.tensor([0,0,1,1,0,0,1,1])
        t=torch.tensor([0,1,0,1,1,0,1,0]); p=torch.tensor([1,0,0,1,1,0,1,0])
        orient=q.new_tensor([.4,.8],requires_grad=True)
        logits=q.new_tensor([[-1.,.2],[.4,-.5]],requires_grad=True)
        speed=q.new_tensor([.9,1.5],requires_grad=True)
        amp=q.new_tensor([2.,3.],requires_grad=True)
        share=q.new_tensor([.2,.45],requires_grad=True)
        law=promoter_law(logits,speed.expand(2,2),1.,q.new_tensor([.2,.8]),amp,share,"mixture")
        probs=torch.stack((1-law.on_probability,law.on_probability),-1)
        torch.testing.assert_close((probs[:,:,None,:]*law.multiplier).sum(-1),q.new_ones(2,2,2))
        args=(q,d,s,t,p,orient,q.new_tensor(.6),law)
        exact=enumerate_edges(*args)
        lower,upper=burst_acceptance(*args,64)
        self.assertTrue(bool((lower<=exact+1e-12).all() and (exact<=upper+1e-12).all()))
        torch.testing.assert_close(lower,exact,rtol=2e-6,atol=1e-10)
        params=(q,orient,logits,speed,amp,share)
        for a,b in zip(torch.autograd.grad(lower.square().sum(),params,retain_graph=True),
                       torch.autograd.grad(exact.square().sum(),params)):
            torch.testing.assert_close(a,b,atol=1e-8,rtol=2e-5)

    def test_dilution_by_independent_units_and_competitor_gain(self):
        q=torch.ones(2,dtype=torch.double)
        ids=torch.zeros(2,dtype=torch.long)
        law=PromoterLaw(q[None]/2,q.new_empty(0,1,2,2),q[:1,None]/2,
                        q.new_tensor([[[[1.,1.],[0.,2.]]]]),q[:1],"shared")
        args=(q,ids,ids+1,ids,torch.arange(2),q[:1],q.new_tensor(1.))
        previous_gap=1.
        for units in (1,4,16,64):
            accepted,upper=burst_acceptance(*args,replace(law,units=units),48)
            demand_B=torch.arange(units+1,dtype=q.dtype)*2/units
            weights=q.new_tensor([math.comb(units,k)*.5**units for k in range(units+1)])
            exact=torch.stack(((weights/(2+demand_B)).sum(),(weights*demand_B/(2+demand_B)).sum()))
            torch.testing.assert_close(accepted,exact)
            self.assertTrue(bool((upper>=exact-1e-12).all()))
            self.assertGreater(accepted[0].item(),1/3)
            gap=2/3-accepted.sum().item()
            self.assertGreater(gap,0.)
            self.assertLess(gap,previous_gap)
            previous_gap=gap

    def test_native_query_controls_and_saved_state(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=3,scales_um=(.5,),
             history_steps=2,history_distance_um=.5,max_offset_um=1.5,kinetics_model="lifecycle",
             kinetic_classes=2,transit_speed_um=1.,signaling="shared_receptor",signal_steps=4,
             receptor_history="feedback",signal_phases=2,orientation_scope="territory",
             marginalization="laplace",laplace_panels=20,burst_mode="mixture")
        model=VirtualHETranscriptome(cfg).double()
        with torch.no_grad():
            model.offset_logits.fill_(.8)
            model.capacity_map.bias.fill_(-4.)
            model.promoters.log_amplitude.fill_(1.5)
        image=torch.rand(3,4,3,dtype=torch.double)*.7+.1
        masks=torch.eye(12,dtype=torch.double).reshape(12,3,4)
        domains=torch.tensor([[0,0,1,1]]*3)
        def run(net,mode="joint"):
            return net.predict(image,masks,1.,territories=domains,mode=mode,trace_birth_phases=True)
        mean=VirtualHETranscriptome(replace(cfg,burst_mode="matched_mean")).double()
        mean.load_state_dict(model.state_dict())
        for mode in ("history","local"):
            torch.testing.assert_close(run(model,mode)["counts"],run(mean,mode)["counts"])
        result=run(model)
        mean_result=run(mean)
        torch.testing.assert_close(result["birth_budgets"],mean_result["birth_budgets"])
        self.assertGreater((result["counts"]-mean_result["counts"]).abs().max().item(),1e-9)
        whole=image.new_ones(1,3,4)
        mixed_masks=torch.cat((masks[:2],whole,masks[:1]*.25+whole*.5))
        sparse=CaptureProjector.from_dense_masks(PhysicalGrid(3,4,1.),mixed_masks)
        for geometry in (mixed_masks,sparse):
            paired=model.predict(image,geometry,1.,territories=domains,gene_indices=[1],
                                 burst_reference="matched_mean")
            separate=mean.predict(image,geometry,1.,territories=domains,gene_indices=[1])
            torch.testing.assert_close(paired["burst_reference_counts"],separate["counts"])
            self.assertGreater(paired["burst_contrast_counts"][:2].abs().max().item(),1e-9)
            for key in ("burst_contrast_counts","burst_contrast_lower","burst_contrast_upper"):
                self.assertEqual(float(paired[key][2]),0.)
            self.assertTrue(bool((paired["burst_contrast_lower"]<=paired["burst_contrast_counts"]+1e-14).all()))
            self.assertTrue(bool((paired["burst_contrast_upper"]>=paired["burst_contrast_counts"]-1e-14).all()))
        torch.testing.assert_close(result["counts"],result["birth_phase_counts"].sum(0))
        torch.testing.assert_close((result["program_field"]+result["transport_loss"]).sum((1,2)),
                                   result["birth_budgets"].sum((1,2)))
        subset=model.predict(image,masks[:2],1.,territories=domains,gene_indices=[2,0])
        torch.testing.assert_close(result["counts"][:2][:,[2,0]],subset["counts"])
        specimen=dict(image=image,tissue=torch.ones_like(domains,dtype=torch.bool),spot_masks=masks,
            pixel_size_um=1.,territories=domains,counts=image.new_ones(12,3),
            observed_mask=image.new_ones(12,3).bool(),group_id="constructed")
        training_objective(model,[specimen]).backward()
        for param in (model.promoters.context.weight,model.promoters.log_amplitude,model.promoters.signal_sensitivity):
            self.assertTrue(bool(torch.isfinite(param.grad).all()))
            self.assertGreater(param.grad.abs().sum().item(),0.)
        saved=io.BytesIO()
        save_predictor(model,saved,dict(gene_ids=list("abc"),pixel_size_um=1.,stain_convention="RGB",fitting_group_ids=[]))
        saved.seek(0)
        loaded,_=load_predictor(saved)
        torch.testing.assert_close(run(loaded)["counts"],result["counts"],rtol=0,atol=0)
        global_model=VirtualHETranscriptome(replace(cfg,orientation_scope="global")).double()
        global_model.load_state_dict(model.state_dict())
        only_one=torch.zeros_like(domains)
        torch.testing.assert_close(model.predict(image,masks,1.,territories=only_one)["counts"],
                                   global_model.predict(image,masks,1.)["counts"])
        paired=global_model.predict(image,mixed_masks,1.,burst_reference="matched_mean")
        self.assertEqual(paired["burst_contrast_upper"][2].abs().sum().item(),0.)
        fitted_capacity=model.predict(image,mixed_masks,1.,territories=domains,burst_reference="matched_capacity")
        self.assertEqual(fitted_capacity["burst_contrast_upper"][2].abs().sum().item(),0.)
        self.assertFalse(fitted_capacity["burst_reference_counts"].requires_grad)
        self.assertTrue(bool((fitted_capacity["burst_contrast_lower"]<=fitted_capacity["burst_contrast_upper"]+1e-12).all()))

    def test_signed_footprint_bounds_with_duplicate_memberships(self):
        grid=PhysicalGrid(1,3,1.)
        # Rows: full footprint and a fractional footprint with a repeated piece.
        capture=CaptureProjector.from_memberships(grid,[0,0,0,1,1,1],[0,1,2,0,0,2],
                torch.tensor([1.,1.,1.,.2,.3,.75],dtype=torch.double),2)
        variation=CaptureEdgeVariation(capture,capture.fractions,3)
        origin=torch.tensor([0,2]);dst=torch.tensor([2,1]);channel=torch.tensor([0,0])
        change=capture.fractions.new_tensor([-.1,.15])
        err1=change.new_tensor([.01,.04]);err0=change.new_tensor([.03,.06])
        value,lower,upper=variation.project(origin,dst,channel,1,change,err1,err0)
        self.assertEqual(upper[0,0].item(),0.)
        self.assertEqual(lower[0,0].item(),0.)
        vertices=[]
        for u,v in itertools.product((False,True),repeat=2):
            edge=change+torch.where(torch.tensor([u,v]),err1,-err0)
            vertices.append(float(edge[0]*.25-edge[1]*.75))
        self.assertAlmostEqual(lower[1,0].item(),min(vertices))
        self.assertAlmostEqual(upper[1,0].item(),max(vertices))
        self.assertAlmostEqual(value[1,0].item(),float(change[0]*.25-change[1]*.75))

    def test_capacity_refit_separates_total_and_composition(self):
        q=torch.ones(2,dtype=torch.double)
        dom=torch.zeros(2,dtype=torch.long)
        orientation=q.new_ones(1)
        def known_candidate(values):
            candidate=q.new_tensor(values)
            lo,hi=capacity_matched_reference(q,dom,dom+1,orientation,q.new_tensor(1.),
                                             (candidate,candidate),None)
            torch.testing.assert_close(lo,hi)
            return candidate-lo
        torch.testing.assert_close(known_candidate([.2,.2]),q*0)
        torch.testing.assert_close(known_candidate([.375,.25]),q.new_tensor([.0625,-.0625]))

        # Hidden signs give a mixture of demands. Solve the full enumerated
        # reference independently at a known capacity and recover its edges.
        q=q.new_tensor([.2,1.2,.7,.1])
        dom=torch.tensor([0,0,1,1]);sign=torch.tensor([0,1,0,1])
        prob=q.new_tensor([.3,.8])
        exact=marginal_acceptance(q,dom,sign,prob,q.new_tensor(.43))
        ref=lambda c: fixed_drive_acceptance(q,dom,sign,prob,c,96)
        lo,hi=capacity_matched_reference(q,dom,sign,prob,q.new_tensor(.9),(exact,exact),ref)
        self.assertTrue(bool((lo<=exact+1e-13).all() and (hi>=exact-1e-13).all()))
        self.assertLess((hi-lo).max().item(),.0002)

    def test_large_population_float32_and_long_paths(self):
        q=torch.ones(2,requires_grad=True)
        ids=torch.zeros(2,dtype=torch.long)
        law=PromoterLaw(q.detach()[None]/2,q.new_empty(0,1,2,2),q[:1,None]/2,
                q.new_tensor([[[[1.,1.],[0.,2.]]]]),q[:1],"shared",1000000)
        accepted,_=burst_acceptance(q,ids,ids+1,ids,torch.arange(2),q[:1].detach(),q.new_tensor(1.),law,32)
        torch.testing.assert_close(accepted,q.new_full((2,),1/3),atol=3e-7,rtol=0)
        self.assertTrue(bool(torch.isfinite(torch.autograd.grad(accepted.sum(),q)[0]).all()))

        phases,domains,programs=16,8,3
        total=phases*domains*programs*2
        t,d,p,s=torch.cartesian_prod(torch.arange(phases),torch.arange(domains),
                                     torch.arange(programs),torch.arange(2)).T
        q=torch.rand(total,dtype=torch.double)/total
        amp=q.new_tensor([1.,2.,4.],requires_grad=True)
        law=promoter_law(q.new_zeros(phases,domains),q.new_ones(phases,domains),1.,
                q.new_full((domains,),.5),amp,q.new_full((domains,),.3),"mixture",8)
        low,high=burst_acceptance(q,d,s,t,p,q.new_full((domains,),.4),q.new_tensor(.2),law,24)
        self.assertTrue(bool((low>=0).all() and (low<=high+1e-13).all()))
        self.assertLess(low.sum().item(),.2)
        self.assertTrue(bool(torch.isfinite(torch.autograd.grad(low.sum(),amp)[0]).all()))
