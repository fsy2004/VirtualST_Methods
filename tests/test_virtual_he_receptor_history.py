import io
import unittest
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp
import torch

from tools.research_hub_20261016.virtual_he_signaling import receptor_history, signal_field
from tools.research_hub_20261016.virtual_he_compartments import resident_mobile_step
from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome, VirtualTranscriptomeConfig, load_predictor, save_predictor,
    training_objective)


def pulse_challenge(phases, early=True, mode="feedback", gain=1.6, rates=(3.,2.)):
    """Half-interval pulse versus reversed pulse at the same time-integrated dose."""
    source = torch.zeros(phases,1,1,1,dtype=torch.double)
    source[:phases//2] = 4.
    if not early:
        source = source.flip(0)
    terminal = source.new_full((1,1,1),1.)
    return receptor_history(source,terminal,terminal*.7,terminal[0],terminal.new_ones(1),
                            1.,1,"local_receptor",mode,1.,*rates,gain)


def dense_pulse_reference(early=True, mode="feedback", rates=(3.,2.)):
    """Continuous one-site feedback, independent adaptive ODE integrator."""
    state = np.array([0.,.7])
    for source in ((4.,0.) if early else (0.,4.)):
        def derivative(_, y):
            memory,capacity = y
            b=1+(capacity if mode=="feedback" else .7)-source
            field=(np.sqrt(b*b+4*source)-b)/2
            occupied=capacity*field/(1+field)
            return [rates[0]*(occupied/(1+occupied)-memory),
                    rates[1]*(.7*np.exp(1.6*memory)-capacity)]
        sol=solve_ivp(derivative,(0.,.5),state,method="DOP853",rtol=1e-11,atol=1e-13)
        state=sol.y[:,-1]
    return state


class ReceptorHistoryChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(515)

    def test_order_and_independent_time_refinement(self):
        contrasts = []
        for rates in ((1.,1.),(3.,2.),(8.,8.)):
            outcomes=[pulse_challenge(64,order,"readout_only",rates=rates) for order in (True,False)]
            early,late=outcomes
            torch.testing.assert_close(early["signal_concentration"],late["signal_concentration"])
            for order,output in zip((True,False),outcomes):
                expected=dense_pulse_reference(order,"readout_only",rates)
                self.assertAlmostEqual(output["responsive_receptor"].item(),expected[1],delta=.001)
            contrasts.append((early["signal_response"]-late["signal_response"]).item())
        self.assertGreater(contrasts[0],.01)
        self.assertLess(abs(contrasts[1]),.001)
        self.assertLess(contrasts[2],-.2)
        reference=dense_pulse_reference()
        errors=[]
        for phases in (8,16,32):
            out=pulse_challenge(phases)
            errors.append(np.max(np.abs(reference-[out["receptor_memory"].item(),
                                                   out["responsive_receptor"].item()])))
        self.assertLess(errors[-1],2e-4)
        self.assertLess(errors[-1],errors[0]/10)

    def test_derivative_at_quadratic_branch_tie(self):
        source=torch.tensor([[[2.]]],dtype=torch.double,requires_grad=True)
        one=torch.ones_like(source)
        concentration=signal_field(source,one,one[0],one.flatten(),1.,1,"local_receptor")["signal_concentration"]
        derivative,=torch.autograd.grad(concentration.sum(),source)
        torch.testing.assert_close(derivative,1/(1+1/(1+concentration).square()))

    def test_adaptation_in_middle_changes_distal_exposure(self):
        end=torch.tensor([[[3.,0.,0.]]],dtype=torch.double)
        base=end.new_tensor([[[0.,1.,1.]]])
        args=(end.expand(8,-1,-1,-1),end,base,end.new_ones(1,3),end.new_ones(1),1.,32,"paracrine")
        gain=end.new_tensor([[[0.,1.6,0.]]])
        fixed=receptor_history(*args,"fixed",1.,None,None,None)
        open_loop=receptor_history(*args,"readout_only",1.,3.,2.,gain)
        coupled=receptor_history(*args,"feedback",1.,3.,2.,gain)
        torch.testing.assert_close(open_loop["signal_response"][...,2],fixed["signal_response"][...,2])
        self.assertLess(float(coupled["signal_response"][...,2]),float(open_loop["signal_response"][...,2]))
        torch.testing.assert_close(coupled["signal_uptake"],coupled["signal_response"])
        self.assertGreater(float(coupled["responsive_receptor"][...,1]),1.)
        collapsed=receptor_history(*args,"feedback",1.,3.,2.,gain*0)
        torch.testing.assert_close(fixed["signal_phase_response"],collapsed["signal_phase_response"])

    def test_time_aligned_rna_path_and_saved_patient_loss(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=3,scales_um=(.5,),
                history_steps=4, history_distance_um=.8, max_offset_um=.5, kinetics_model="lifecycle",
                kinetic_classes=2, signaling="shared_receptor", signal_steps=8,
                receptor_history="feedback",signal_phases=4,orientation_scope="territory")
        model=VirtualHETranscriptome(cfg).double()
        image=torch.rand(3,4,3,dtype=torch.double)*.7+.15
        masks=torch.eye(12,dtype=torch.double).reshape(12,3,4)
        territory=torch.tensor([[0,0,1,1]]*3)
        example=dict(image=image,tissue=torch.ones(3,4,dtype=torch.bool),spot_masks=masks,
                pixel_size_um=1.,territories=territory,counts=image.new_ones(12,3),
                observed_mask=torch.ones(12,3,dtype=torch.bool),group_id="constructed")
        training_objective(model,[example]).backward()
        for parameter in (model.signaling.feedback_logit,model.signaling.log_receptor_rate,
                          model.signaling.log_memory_rate,model.signaling.secretion_history.weight):
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(float(parameter.grad.abs().sum()),0.)
        def predict(net,mode="joint"):
            return net.predict(image,masks,1.,territories=territory,mode=mode)["counts"]
        saved=io.BytesIO()
        save_predictor(model,saved,dict(gene_ids=list("abc"),pixel_size_um=1.,
                                       stain_convention="RGB",fitting_group_ids=[]))
        saved.seek(0)
        clone,_=load_predictor(saved)
        torch.testing.assert_close(predict(clone),predict(model),rtol=0,atol=0)
        constant = VirtualHETranscriptome(replace(cfg,receptor_history="steady")).double()
        constant.load_state_dict({k:v for k,v in model.state_dict().items() if k in constant.state_dict()})
        with torch.no_grad():
            model.signaling.secretion_history.weight.zero_()
            model.signaling.secretion_history.bias.zero_()
            model.signaling.feedback_logit.zero_()
        for mode in ("local","history","localization","joint"):
            torch.testing.assert_close(predict(model,mode),predict(constant,mode))

    def test_phased_birth_sampled_at_chronological_path_position(self):
        config=VirtualTranscriptomeConfig(genes=1,programs=1,history_steps=4,history_distance_um=2.)
        model=VirtualHETranscriptome(config).double()
        x=torch.arange(9,dtype=torch.double)
        birth=(1+x).reshape(1,1,9)
        gains=torch.stack([(1+(j+1)*x/8).reshape_as(birth) for j in range(4)])
        ones=torch.ones_like(birth)
        axis=torch.cat((ones,ones*0))
        resident,mobile,_=model._compartment_pools(birth,ones*.3,ones*.2,ones*.5,axis,
                                                  ones[0],ones[0],1.,True,phase_gains=gains)
        for row,sign in enumerate((-1,1)):
            r,m=x.new_zeros(()),x.new_zeros(())
            for j in range(4):
                position=4+sign*(3.5-j)*.5
                source=np.interp(position,x.numpy(),(birth*gains[j]).flatten().numpy())
                r,m=resident_mobile_step(r,m,r.new_tensor(source),x.new_tensor(.3),
                                          x.new_tensor(.2),x.new_tensor(.5),.25)
            torch.testing.assert_close(resident[row,0,0,4],r)
            torch.testing.assert_close(mobile[row,0,0,4],m)

    def test_temporal_graph_control_has_matched_shapes_and_observation(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=4,scales_um=(.5,),
                signaling="paracrine",receptor_history="feedback",signal_phases=3,
                signal_steps=5,history_steps=3,history_distance_um=.5)
        physical=VirtualHETranscriptome(cfg).double()
        graph=VirtualHETranscriptome(replace(cfg,signaling="graph_context")).double()
        graph.load_state_dict(physical.state_dict(),strict=True)
        image=torch.rand(3,4,3,dtype=torch.double)*.6+.2
        masks=torch.eye(12,dtype=torch.double).reshape(12,3,4)
        outputs=graph.predict(image,masks,1.)
        subset=graph.predict(image,masks[:1],1.,gene_indices=[2])
        torch.testing.assert_close(outputs["counts"][:1,2:],subset["counts"])
        outputs["counts"].square().sum().backward()
        for p in (graph.signaling.feedback_logit,graph.signaling.secretion_history.weight):
            self.assertTrue(bool(torch.isfinite(p.grad).all()))
            self.assertGreater(p.grad.abs().sum().item(),0.)
