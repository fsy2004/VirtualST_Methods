import unittest
from dataclasses import replace

import torch
from tools.research_hub_20261016.virtual_he_capture import CaptureProjector, PhysicalGrid
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualHETranscriptome, VirtualTranscriptomeConfig


class BirthPhaseChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(515)
        torch.set_num_threads(1)

    def test_counts_and_gradients_add_under_competition(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=3,scales_um=(.5,),
                history_steps=3,history_distance_um=.5,max_offset_um=1.2,kinetics_model="lifecycle",
                kinetic_classes=2,transit_speed_um=1.,signaling="shared_receptor",signal_steps=6,
                receptor_history="feedback",signal_phases=3)
        image=torch.rand(3,4,3,dtype=torch.double)*.6+.2
        masks=torch.eye(12,dtype=torch.double).reshape(12,3,4)
        territories=torch.tensor([[0,0,1,1]]*3)
        for scope,method in (("global","exact"),("territory","exact"),("territory","laplace")):
            model=VirtualHETranscriptome(replace(cfg,orientation_scope=scope,marginalization=method)).double()
            with torch.no_grad():
                model.offset_logits.fill_(1.)
                model.capacity_map.bias.fill_(-4.)
            plain=model.predict(image,masks,1.,territories=territories)
            traced=model.predict(image,masks,1.,territories=territories,trace_birth_phases=True)
            tagged=traced["birth_phase_counts"]
            self.assertEqual(tuple(tagged.shape),(3,12,3))
            self.assertTrue(bool((tagged>=-1e-13).all()))
            torch.testing.assert_close(tagged.sum(0),plain["counts"])
            torch.testing.assert_close(traced["birth_phase_transport_loss"].sum(0),
                                       plain["transport_loss"].sum((1,2)))
            for key in ("counts","resident_pools","mobile_pools","birth_budgets","deposited","retained"):
                torch.testing.assert_close(traced[key],plain[key])
            params=(model.signaling.response_weights,model.gene_class_logits,model.capacity_map.weight)
            for a,b in zip(torch.autograd.grad(plain["counts"].square().sum(),params),
                           torch.autograd.grad(tagged.sum(0).square().sum(),params)):
                torch.testing.assert_close(a,b)
            sparse=CaptureProjector.from_dense_masks(PhysicalGrid(3,4,1.),masks[::2])
            subset=model.predict(image,sparse,1.,territories=territories,gene_indices=[2,0],
                                 trace_birth_phases=True)
            torch.testing.assert_close(subset["birth_phase_counts"],tagged[:,::2][:,:,[2,0]])

    def test_independent_age_oracle_with_steady_two_pool_model(self):
        # Isolate phase age in a one-pixel input. A unit born in an early
        # interval can undergo more decay before terminal capture.
        cfg=VirtualTranscriptomeConfig(genes=1,programs=1,history_steps=4,history_distance_um=0.,
                                       channels=2,scales_um=(1.,),max_offset_um=0.)
        model=VirtualHETranscriptome(cfg).double()
        image=torch.full((1,1,3),.5,dtype=torch.double)
        with torch.no_grad():
            for layer in (model.decay_map, model.mobile_decay_map):
                layer.weight.zero_()
                layer.bias.fill_(torch.log(torch.expm1(torch.tensor(1.,dtype=torch.double))).item())
            result=model.predict(image,image.new_ones(1,1,1),1.,mode="local",trace_birth_phases=True)
        # With identical compartment losses, total mass obeys backward Euler
        # for a scalar first-order decay law, regardless of release rate.
        dt=.25
        emitted=(result["birth_rate"]*result["source_density"]).item()*dt
        expected=image.new_tensor([emitted/(1+dt)**(4-j) for j in range(4)])
        torch.testing.assert_close(result["birth_phase_counts"].flatten(),expected)
