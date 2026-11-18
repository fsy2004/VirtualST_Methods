import io
import unittest
from copy import deepcopy

import torch
from test_virtual_he_region_budget import regional_witness
from tools.research_hub_20261016.virtual_he_capture import CaptureProjector,PhysicalGrid
from tools.research_hub_20261016.virtual_he_crossfit_gate import (
    fit_crossfit_gate,fit_gate_moments,FoldCore,save_crossfit_predictor,load_crossfit_predictor)
from tools.research_hub_20261016.virtual_he_interfaces import RegionInterfaces
from tools.research_hub_20261016.virtual_he_spatial_gate import spatial_section
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualHETranscriptome,VirtualTranscriptomeConfig


def interface_witness(transmission,reach=2.):
    mean=torch.tensor([[[9.,1.,1.,9.]]],dtype=torch.double)
    burst=mean.new_tensor([[[1.,9.,9.,1.]]])
    local=mean.new_tensor([[0.,1.,0.,1.]])
    support=torch.ones_like(local)
    labels=torch.tensor([[0,0,1,1]])
    capture=torch.eye(4,dtype=mean.dtype).reshape(4,1,4)
    pore=mean.new_tensor([[1.,transmission,1.,1.]])
    return regional_witness(capture,local,support,mean,burst,labels,permeability=pore,reach=reach)


class InterfaceChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(522)

    def test_joint_donor_and_recipient_limits(self):
        ids=torch.tensor([[0,1,2]])
        tissue=torch.ones(1,3,dtype=torch.double)
        graph=RegionInterfaces.from_grid(ids,3,tissue,tissue,1.)
        target=tissue.new_tensor([[5.,1.],[2.,9.],[5.,1.]])
        raw=tissue.new_tensor([[1.,7.],[8.,1.],[1.,5.]])
        moved,flow=graph.exchange(target,raw,2.)
        torch.testing.assert_close(moved.sum(0),target.sum(0))
        outgoing=torch.zeros_like(target).index_add(0,graph.donor,flow)
        incoming=torch.zeros_like(target).index_add(0,graph.recipient,flow)
        self.assertTrue(bool((outgoing<=(target-raw).clamp_min(0)+1e-12).all()))
        self.assertTrue(bool((incoming<=(raw-target).clamp_min(0)+1e-12).all()))
        torch.testing.assert_close(moved[:,0],target.new_tensor([2.,8.,2.]))
        torch.testing.assert_close(moved[:,1],target.new_tensor([5.8,1.,4.2]))

    def test_physical_refinement_barrier_and_islands(self):
        ids=torch.tensor([[0,0,1],[0,2,1]])
        tissue=torch.ones(2,3,dtype=torch.double)
        perm=tissue.new_tensor([[.6,.3,.7],[.8,.5,.4]])
        target=tissue.new_tensor([[6.],[4.],[7.]])
        raw=tissue.new_tensor([[12.],[3.],[2.]])
        g=RegionInterfaces.from_grid(ids,3,tissue,perm,1.)
        repeat=lambda m:m.repeat_interleave(2,0).repeat_interleave(2,1)
        fine=RegionInterfaces.from_grid(repeat(ids),3,repeat(tissue),repeat(perm),.5)
        torch.testing.assert_close(g.area,fine.area)
        torch.testing.assert_close(g.open_length,fine.open_length)
        torch.testing.assert_close(g.exchange(target,raw,1.5)[0],fine.exchange(target,raw,1.5)[0])
        island=RegionInterfaces.from_grid(torch.tensor([[0,-1,1]]),2,tissue[:1],perm[:1],1.)
        final,flow=island.exchange(target[:2],raw[:2],100.)
        self.assertEqual(flow.numel(),0)
        torch.testing.assert_close(final,target[:2])

    def test_contact_changes_native_counts_and_conditional_fit(self):
        sections=[]
        for group,k in (("blocked",0.),("open",1.)):
            parts=interface_witness(k)
            truth=parts.contact_fields[3]
            torch.testing.assert_close(truth[:,0],truth.new_tensor([5+4*k,5+4*k,5-4*k,5-4*k]))
            sections.append(spatial_section(group,parts,truth,torch.ones_like(truth,dtype=torch.bool)))
        fitted=fit_gate_moments(sections,"contact_balanced_spatial")
        self.assertLess(fitted["gate_fitting_risk"]["stack"],1e-22)
        self.assertGreater(fit_gate_moments(sections,"compartment_balanced_spatial")["gate_fitting_risk"]["stack"],7.)
        self.assertAlmostEqual(fit_gate_moments(sections,"mass_balanced_spatial")["gate_fitting_risk"]["stack"],4.)
        half=interface_witness(.5).contact_fields[3,:,0]
        torch.testing.assert_close(half,half.new_tensor([7.,7.,3.,3.]))
        strict=interface_witness(1.,reach=0.)
        torch.testing.assert_close(strict.contact_fields[3],strict.compartment_fields[1])

    def test_saved_contact_length_and_sparse_query(self):
        core=VirtualHETranscriptome(VirtualTranscriptomeConfig(genes=2,programs=2,channels=2,
            scales_um=(.4,),history_distance_um=0.,history_steps=1,max_offset_um=.5,
            burst_mode="mixture",marginalization="laplace",laplace_panels=4)).double()
        def factory(rows):
            return FoldCore(deepcopy(core),(),("a","b"),"seed522")
        labels=torch.tensor([[0,0,1,1]])
        masks=torch.eye(4,dtype=torch.double).reshape(4,1,4)
        data=[dict(group_id=g,image=torch.rand(1,4,3,dtype=torch.double)*.6+.2,spot_masks=masks,
               observed_mask=torch.ones(4,2,dtype=torch.bool),counts=torch.tensor([[2,1],[4,3],[2,2],[3,5]])+i,
               tissue=torch.ones(1,4),pixel_size_um=1.,budget_regions=labels) for i,g in enumerate(("A","B","C"))]
        model,report=fit_crossfit_gate(data,factory,gene_ids=["a","b"],kind="contact_balanced_spatial",
                    contact_length_um=1.5,profile_options=dict(log_bound=0.,rounds=0))
        self.assertIn("compartment_balanced_spatial",report["gate"]["same_held_rows_controls"])
        # Use a declared nontrivial control mixture to exercise saved contact atoms.
        with torch.no_grad():
            model.endpoints.copy_(model.endpoints.new_tensor([.1,.1,.1,.45,.2,.05]))
            model.burst.core.gene_logits[:,0].add_(.8)
            x=torch.rand(1,4,3,dtype=torch.double)*.7+.1
            direct=model(x,masks,1.,budget_regions=labels)
            stream=io.BytesIO()
            save_crossfit_predictor(model,stream,dict(gene_ids=["a","b"],pixel_size_um=1.,
                                   fitting_group_ids=["A","B","C"],stain_convention="RGB"))
            stream.seek(0)
            loaded,_=load_crossfit_predictor(stream)
            self.assertEqual(loaded.fit_ancestry["contact_length_um"],1.5)
            sparse=CaptureProjector.from_dense_masks(PhysicalGrid(1,4,1.),masks[[0]]+.6*masks[[2]])
            torch.testing.assert_close(loaded(x,sparse,1.,budget_regions=labels,gene_indices=[0]),
                                       direct[[0],:1]+.6*direct[[2],:1])
