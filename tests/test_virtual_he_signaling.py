import io
import unittest
from dataclasses import replace

import torch
from tools.research_hub_20261016.virtual_he_signaling import signal_field
from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome, VirtualTranscriptomeConfig, load_predictor, save_predictor,
    training_objective)


def corridor(mechanism="paracrine", consumer=1., barrier=False, steps=96):
    source = torch.tensor([[[2., 0., 0.]]], dtype=torch.double)
    receptor = torch.tensor([[[0., consumer, 1.]]], dtype=torch.double)
    conductivity = torch.tensor([[1., 0. if barrier else 1., 1.]], dtype=torch.double)
    return signal_field(source, receptor, conductivity, source.new_tensor([1.]), 1.,
                        steps, mechanism)


class SignalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(514)

    def test_nonlocal_consumer_and_barrier(self):
        full = corridor()
        distal = full["signal_response"][0,0,-1]
        self.assertGreater(float(distal), 0)
        self.assertLess(float(distal), float(corridor(consumer=0.)["signal_response"][0,0,-1]))
        self.assertEqual(float(corridor(barrier=True)["signal_response"][0,0,-1]), 0)
        self.assertEqual(float(corridor("local_receptor")["signal_response"][0,0,-1]), 0)
        torch.testing.assert_close(corridor("diffusion_readout")["signal_response"][...,2],
                                   corridor("diffusion_readout", consumer=0.)["signal_response"][...,2])
        torch.testing.assert_close(full["signal_source"].sum(),
                                   full["signal_concentration"].sum()+full["signal_uptake"].sum())

    def test_independent_nonlinear_solution_and_gradient(self):
        # Independent dense Newton solve on the three-node no-flux graph.
        mat = torch.tensor([[2.,-1.,0.],[-1.,3.,-1.],[0.,-1.,2.]],dtype=torch.double)
        rhs = mat.new_tensor([2.,0.,0.])
        receptor = mat.new_tensor([0.,1.,1.])
        field = torch.ones_like(rhs)
        for _ in range(12):
            residual = mat @ field + receptor*field/(1+field) - rhs
            field = field - torch.linalg.solve(mat+torch.diag(receptor/(1+field).square()),residual)
        for steps in (1,4,96):
            out = corridor(steps=steps)
            err = field - out["signal_concentration"].flatten()
            self.assertGreaterEqual(float(err.min()),-1e-14)
            self.assertLessEqual(float(err.max()),float(out["signal_concentration_error_bound"])+1e-14)
        torch.testing.assert_close(out["signal_concentration"].flatten(),field)
        source = rhs.reshape(1,1,3).clone().requires_grad_()
        receptors = receptor.reshape_as(source).clone().requires_grad_()
        length = mat.new_tensor([1.2],requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda s,r,l: signal_field(s,r,mat.new_ones(1,3),l,1.,12)["signal_response"],
            (source,receptors,length)))

    def test_competing_signals_share_one_receptor(self):
        # Uniform field permits an independent analytic solution even when the
        # two channels have different diffusion coefficients.
        source = torch.tensor([1., 3.], dtype=torch.double)[:,None,None].expand(2,2,3)
        receptor = torch.ones_like(source[:1])
        args = (receptor, receptor[0], source.new_tensor([1.,.5]), 1.)
        total = (2 + 20**.5)/2  # total + total/(1+total) = 4
        exact = source * (total / 4)
        for steps in (2, 100):
            output = signal_field(source, *args, steps, "shared_receptor")
            error = (exact-output["signal_concentration"]).abs().sum()
            self.assertLessEqual(float(error),float(output["signal_concentration_l1_error_bound"])+1e-13)
        torch.testing.assert_close(output["signal_concentration"],exact)
        self.assertTrue(bool((output["signal_response"].sum(0)<=receptor[0]).all()))
        alone = signal_field(source[:1], receptor, receptor[0], source.new_ones(1),1.,100)
        self.assertTrue(bool((alone["signal_response"] > output["signal_response"][:1]).all()))

    def test_distant_image_change_reaches_native_counts(self):
        # Choose capture beyond the actual encoder kernel and disable both RNA
        # movement and history. Only the extracellular field carries this input.
        config = VirtualTranscriptomeConfig(genes=2,programs=1,channels=3,scales_um=(.3,),
                    kinetics_model="lifecycle",kinetic_classes=2,history_distance_um=0.,
                    history_steps=2,max_offset_um=0.,signaling="paracrine",signal_length_um=2.)
        model = VirtualHETranscriptome(config).double()
        with torch.no_grad():
            model.signaling.response_weights.fill_(1.)
        direct = VirtualHETranscriptome(replace(config,signaling="direct")).double()
        direct.load_state_dict({k:v for k,v in model.state_dict().items()
                                if not k.startswith("signaling.")})
        image = torch.full((3,9,3),.7,dtype=torch.double)
        altered = image.clone()
        altered[:,:2,0]=.1
        capture = image.new_zeros(1,3,9)
        capture[0,1,6]=1
        tissue = torch.ones(3,9,dtype=torch.bool)
        def predict(m,img):
            return m.predict(img,capture,1.,tissue=tissue,mode="local")["counts"]
        torch.testing.assert_close(predict(direct,image),predict(direct,altered),rtol=0,atol=0)
        self.assertGreater(float((predict(model,image)-predict(model,altered)).abs().max()),1e-10)
        graph = VirtualHETranscriptome(replace(config,signaling="graph_context")).double()
        graph.load_state_dict(model.state_dict())
        self.assertGreater(float((predict(graph,image)-predict(graph,altered)).abs().max()),1e-10)

        specimen = dict(image=image,tissue=tissue,spot_masks=capture,pixel_size_um=1.,
                        group_id="constructed",counts=image.new_zeros(1,2),
                        observed_mask=torch.ones(1,2,dtype=torch.bool))
        training_objective(model,[specimen],"local").backward()
        for par in (model.signaling.source_map.weight,model.signaling.receptor_map.weight,
                    model.signaling.log_length_ratio,model.signaling.response_weights):
            self.assertGreater(float(par.grad.abs().sum()),0.)
            self.assertTrue(bool(torch.isfinite(par.grad).all()))
        saved = io.BytesIO()
        save_predictor(model,saved,dict(gene_ids=["a","b"],pixel_size_um=1.,
                       stain_convention="RGB",fitting_group_ids=[]))
        saved.seek(0)
        loaded,_=load_predictor(saved)
        torch.testing.assert_close(predict(loaded,altered),predict(model,altered),rtol=0,atol=0)

    def test_shared_receptor_joint_territory_capture(self):
        config=VirtualTranscriptomeConfig(genes=3, programs=2, channels=3, scales_um=(.5,),
            history_distance_um=.4, history_steps=2, max_offset_um=.5,
            kinetics_model="lifecycle", kinetic_classes=2, transit_speed_um=1.,
            orientation_scope="territory", marginalization="laplace", signaling="shared_receptor")
        model=VirtualHETranscriptome(config).double()
        image=torch.rand(3,4,3,dtype=torch.double)*.7+.1
        masks=torch.eye(12,dtype=torch.double).reshape(12,3,4)
        territories=torch.tensor([[0,0,1,1]]*3)
        full=model.predict(image,masks,1.,territories=territories)
        subset=model.predict(image,masks[:2],1.,territories=territories,gene_indices=[2,0])
        torch.testing.assert_close(subset["counts"],full["counts"][:2][:,[2,0]])
        torch.testing.assert_close(full["birth_budgets"].sum((1,2)),
            (full["program_field"]+full["transport_loss"]).sum((1,2)))
        full["counts"].square().sum().backward()
        self.assertTrue(bool(torch.isfinite(model.signaling.receptor_map.weight.grad).all()))
        self.assertGreater(float(model.signaling.receptor_map.weight.grad.abs().sum()),0.)
