import io
import unittest
from copy import deepcopy

import numpy as np
import torch
from tools.research_hub_20261016.virtual_he_capture import PhysicalGrid, CaptureProjector
from tools.research_hub_20261016.virtual_he_crossfit_gate import (
    CrossfitNativePredictor, FoldCore, fit_crossfit_gate, fit_gate_moments, gate_influence,
    load_crossfit_predictor, save_crossfit_predictor)
from tools.research_hub_20261016.virtual_he_profile import ProfiledNativePredictor, profile_amplitudes
from tools.research_hub_20261016.virtual_he_spatial_gate import (
    PartitionedCounts, partition_capture, spatial_columns, spatial_section)
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualHETranscriptome, VirtualTranscriptomeConfig


def field_witness(capture,h,mean,burst,totals=False):
    split,spots=partition_capture(capture,h,include_total=totals)
    def project(field):
        if isinstance(split,torch.Tensor):
            reads=torch.einsum("shw,ghw->sg",split,field)
        else:
            reads=split.project(field)
        return reads.unflatten(0,(2,spots))
    m,b=project(mean),project(burst)
    if totals:
        return PartitionedCounts(m[:,:-1],b[:,:-1],h.mean(),m[:,-1],b[:,-1])
    return PartitionedCounts(m,b,h.mean())


class SpatialGateChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(520)
        torch.set_num_threads(1)

    def test_native_mixed_tissue_and_reversed_relation(self):
        mean=torch.tensor([[[8.,2.,5.,5.]]],dtype=torch.double)
        burst=mean.new_tensor([[[2.,8.,1.,9.]]])
        h=mean.new_tensor([[0.,0.,1.,1.]])
        pixels=torch.eye(4,dtype=torch.double).reshape(4,1,4)
        parts=field_witness(pixels,h,mean,burst)
        truth=parts.mix(mean.new_tensor([0.,1.]))
        valid=torch.ones_like(truth,dtype=torch.bool)
        rows=[spatial_section("donor0",parts,truth,valid),spatial_section("donor1",parts,truth,valid)]
        spatial=fit_gate_moments(rows,"spatial_program_diversity")
        uniform=fit_gate_moments(rows,"uniform")
        image=fit_gate_moments(rows,"program_diversity")
        np.testing.assert_allclose(spatial["coefficients"],[0,1],atol=1e-12)
        self.assertLess(spatial["gate_fitting_risk"]["stack"],1e-22)
        self.assertAlmostEqual(uniform["gate_fitting_risk"]["stack"],image["gate_fitting_risk"]["stack"])
        self.assertGreater(uniform["gate_fitting_risk"]["stack"],5.)
        _,rescaled=profile_amplitudes(mean.flatten().numpy()/2,burst.flatten().numpy()/2,truth.flatten().numpy()/2)
        self.assertGreater(rescaled.risk,5.)
        held_reverse=parts.mix(mean.new_tensor([1.,0.]))
        self.assertEqual((held_reverse-truth).square().mean().item(),26.)
        self.assertEqual(truth.sum().item(),mean.sum().item())
        self.assertEqual(len(gate_influence(rows,spatial)),2)

    def test_crossing_window_survives_zero_uniform_contrast(self):
        mean=torch.tensor([[[9.,1.]]],dtype=torch.double)
        burst=mean.flip((-1,))
        parts=field_witness(mean.new_ones(1,1,2),mean.new_tensor([[0.,1.]]),mean,burst)
        self.assertEqual(parts.mean.sum().item(),parts.burst.sum().item())
        target=mean.new_tensor([[18.]])
        row=spatial_section("x",parts,target,target.bool())
        fit=fit_gate_moments([row],"spatial_program_diversity")
        np.testing.assert_allclose(fit["coefficients"],[0,1],atol=1e-12)
        self.assertAlmostEqual(fit["gate_fitting_risk"]["stack"],0.)
        self.assertEqual(fit_gate_moments([row],"uniform")["gate_fitting_risk"]["stack"],64.)
        self.assertEqual(fit["whole_image_rank"],0)
        self.assertAlmostEqual(fit["placement_energy_after_image_gate"],64.)

    def test_gene_budget_restoration_and_local_shape_gain(self):
        # Physical whole-grid totals intentionally differ between genes and arms.
        m=torch.tensor([[[9.,1.]],[[1.,3.]],[[0.,0.]],[[8.,0.]]],dtype=torch.double)
        b=torch.tensor([[[1.,9.]],[[2.,8.]],[[0.,0.]],[[0.,8.]]],dtype=torch.double)
        h=m.new_tensor([[0.,1.]])
        pixels=torch.eye(2,dtype=torch.double).reshape(2,1,2)
        caps=torch.cat((pixels,pixels.sum(0,keepdim=True)))
        parts=field_witness(caps,h,m,b,True)
        atoms=parts.balanced_fields()
        mt=m.sum((1,2));bt=b.sum((1,2))
        expected=torch.stack((mt,(mt+bt)/2,(mt+bt)/2,bt))
        torch.testing.assert_close(atoms[:,2],expected)
        torch.testing.assert_close(atoms[:,:2].sum(1),atoms[:,2])
        self.assertTrue(bool(torch.isfinite(atoms).all() and (atoms>=0).all()))
        # The disfavored hybrid assigns zero raw mass for gene four; the
        # missing budget is placed by the reference gene distribution.
        torch.testing.assert_close(atoms[2,:2,3],m.new_tensor([4.,4.]))
        self.assertEqual(parts.mix(m.new_tensor([0.,1.]))[2,0].item(),18.)
        self.assertEqual(atoms[1,2,0].item(),10.)

        m=m.new_tensor([[[8.,2.,5.,5.]]]);b=m.new_tensor([[[2.,8.,1.,9.]]])
        parts=field_witness(torch.eye(4,dtype=m.dtype).reshape(4,1,4),m.new_tensor([[0.,0.,1.,1.]]),m,b,True)
        truth=parts.balanced_fields()[1]
        row=spatial_section("a",parts,truth,torch.ones_like(truth,dtype=torch.bool))
        fit=fit_gate_moments([row],"mass_balanced_spatial")
        self.assertLess(fit["gate_fitting_risk"]["stack"],1e-22)
        self.assertGreater(fit_gate_moments([row],"uniform")["gate_fitting_risk"]["stack"],5.)
        self.assertAlmostEqual(sum(fit["coefficients"]),1.)

    def test_balanced_capture_subset_and_save_with_distinct_cores(self):
        cfg=VirtualTranscriptomeConfig(genes=2,programs=2,channels=3,scales_um=(.5,),
            history_distance_um=0.,history_steps=1,max_offset_um=.5,burst_mode="shared",
            marginalization="laplace",laplace_panels=6)
        core=VirtualHETranscriptome(cfg).double()
        alternative=deepcopy(core)
        with torch.no_grad(): alternative.gene_logits[:,0].add_(1.)
        a=ProfiledNativePredictor(core,[0,0,0],[1.,0.],"joint")
        b=ProfiledNativePredictor(alternative,[.2,.2,0],[.3,1.],"joint")
        ancestry=dict(kind="mass_balanced_spatial",gene_ids=["a","b"],training_groups=["x"])
        model=CrossfitNativePredictor(a,b,[.1,.6,.2,.1],ancestry)
        h=torch.rand(2,3,3,dtype=torch.double)*.5+.2
        eye=torch.eye(6,dtype=h.dtype).reshape(6,2,3)
        masks=torch.stack((eye[1]+.4*eye[2],eye[4],eye[1]+.4*eye[2]+eye[4]))
        with torch.no_grad():
            oracle=masks.flatten(1)@model(h,eye,1.)
            sparse=CaptureProjector.from_dense_masks(PhysicalGrid(2,3,1.),masks)
            for cap in (masks,sparse):
                torch.testing.assert_close(model(h,cap,1.),oracle)
                torch.testing.assert_close(model(h,cap,1.,gene_indices=[1]),oracle[:,1:])
            torch.testing.assert_close(model(h,masks[:1],1.),oracle[:1])
            stream=io.BytesIO()
            save_crossfit_predictor(model,stream,dict(gene_ids=["a","b"],fitting_group_ids=["x"],
                                                 pixel_size_um=1.,stain_convention="RGB"))
            stream.seek(0)
            again,_=load_crossfit_predictor(stream)
            torch.testing.assert_close(again(h,sparse,1.),oracle)

    def test_full_predictor_before_capture_matches_pixel_oracle(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=3,scales_um=(.4,),
            history_distance_um=.4,history_steps=2,max_offset_um=.7,kinetic_classes=2,
            kinetics_model="lifecycle",signaling="shared_receptor",signal_steps=3,
            orientation_scope="territory",burst_mode="mixture",marginalization="laplace",laplace_panels=8)
        core=VirtualHETranscriptome(cfg).double()
        alt=deepcopy(core)
        with torch.no_grad():
            alt.gene_logits[:,1].add_(.9)
            alt.activity_map.bias.add_(.4)
        mean=ProfiledNativePredictor(core,[.2,-.1,.1],[1.2,0.],"joint")
        burst=ProfiledNativePredictor(alt,[-.1,.2,-.2],[.3,1.],"joint")
        rgb=torch.rand(2,3,3,dtype=torch.double)*.6+.2
        tissue=torch.ones(2,3,dtype=torch.bool)
        domains=torch.tensor([[0,0,1],[0,1,1]])
        eye=torch.eye(6,dtype=torch.double).reshape(6,2,3)
        masks=eye[[0,1,2]].clone()
        masks[0]+=eye[3]*.3; masks[1]+=eye[4]*.7
        masks[2]=masks[0]+masks[1]
        capacity=CaptureProjector.from_dense_masks(PhysicalGrid(2,3,1.),masks)
        with torch.no_grad():
            m=mean(rgb,eye,1.,tissue,territories=domains)
            b=burst(rgb,eye,1.,tissue,territories=domains)
            features=core.histology(rgb,tissue.double(),1.)["features"]
            p=core.program_map(features[None]).softmax(1)[0]
            h=(1-p.square().sum(0)).flatten()*2
            coeff=m.new_tensor([.1,.85])
            local=m+(b-m)*(.1+.75*h[:,None])
            expected=masks.flatten(1)@local
            ancestry=dict(kind="spatial_program_diversity",gene_ids=list("abc"),training_groups=["A"])
            net=CrossfitNativePredictor(mean,burst,coeff,ancestry)
            for capture in (masks,capacity):
                out=net(rgb,capture,1.,tissue,territories=domains)
                torch.testing.assert_close(out,expected)
                torch.testing.assert_close(out[2],out[0]+out[1])
                self.assertTrue(bool((out>=0).all()))
                torch.testing.assert_close(net(rgb,capture,1.,tissue,territories=domains,gene_indices=[2,0]),out[:,[2,0]])
            stream=io.BytesIO()
            save_crossfit_predictor(net,stream,dict(gene_ids=list("abc"),pixel_size_um=1.,
                                            stain_convention="RGB",fitting_group_ids=["A"]))
            stream.seek(0)
            loaded,_=load_crossfit_predictor(stream)
            torch.testing.assert_close(loaded(rgb,masks,1.,tissue,territories=domains),expected)

    def test_spatial_fit_uses_held_patient_rows(self):
        cfg=VirtualTranscriptomeConfig(genes=2,programs=2,channels=2,scales_um=(.5,),history_steps=1,
             history_distance_um=0.,burst_mode="shared",marginalization="laplace",laplace_panels=4)
        core=VirtualHETranscriptome(cfg).double()
        visits=[]
        def factory(rows):
            groups=tuple(sorted({r["group_id"] for r in rows}))
            visits.append(groups)
            return FoldCore(deepcopy(core),groups,("a","b"),"constructed")
        data=[]
        for j,g in enumerate(("A","A","B","C")):
            data.append(dict(image=torch.rand(1,2,3,dtype=torch.double)*.6+.2,tissue=torch.ones(1,2),
                 spot_masks=torch.eye(2).reshape(2,1,2),pixel_size_um=1.,group_id=g,
                 counts=torch.tensor([[j+1,2],[4,3]]),observed_mask=torch.tensor([[True,False],[True,True]])))
        net,report=fit_crossfit_gate(data,factory,gene_ids=["a","b"],kind="spatial_program_diversity",
                                     profile_options=dict(rounds=0,log_bound=0.))
        self.assertEqual(visits,[("B","C"),("A","C"),("A","B"),("A","B","C")])
        self.assertEqual(report["gate"]["observed_entries"],{"A":6,"B":3,"C":3})
        self.assertEqual(set(report["gate"]["same_held_rows_controls"]),{"uniform","program_diversity"})
        self.assertEqual(net.fit_ancestry["kind"],"spatial_program_diversity")
        visits.clear()
        balanced,report=fit_crossfit_gate(data,factory,gene_ids=["a","b"],kind="mass_balanced_spatial",
                                     profile_options=dict(rounds=0,log_bound=0.))
        self.assertEqual(visits,[("B","C"),("A","C"),("A","B"),("A","B","C")])
        self.assertEqual(len(balanced.endpoints),4)
        self.assertIn("spatial_program_diversity",report["gate"]["same_held_rows_controls"])
