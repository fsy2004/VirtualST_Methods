import io
import unittest
from copy import deepcopy

import torch
from tools.research_hub_20261016.virtual_he_capture import PhysicalGrid,CaptureProjector
from tools.research_hub_20261016.virtual_he_crossfit_gate import (
    CrossfitNativePredictor,FoldCore,fit_crossfit_gate,save_crossfit_predictor,load_crossfit_predictor)
from tools.research_hub_20261016.virtual_he_profile import ProfiledNativePredictor
from tools.research_hub_20261016.virtual_he_spatial_gate import (
    regional_capture,tissue_components,_balanced_atoms,PartitionedCounts)
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualHETranscriptome,VirtualTranscriptomeConfig


def regional_witness(capture,context,support,mean,burst,labels=None,density=None,
                     permeability=None,reach=1.,spacing=1.):
    density=support.double() if density is None else density
    regions=regional_capture(capture,context,density,support,spacing,labels,permeability)
    r=len(regions.spot)
    def split(field):
        cells=regions.capture.project(field).reshape(2,r+regions.regions,-1)
        return cells[:,:r],cells[:,r:]
    m,mt=split(mean)
    b,bt=split(burst)
    local=_balanced_atoms(m,b,mt,bt,regions.context,regions.region)
    strict=regions.collapse(local)
    contact=None
    if regions.interfaces is not None:
        cross=regions.collapse(_balanced_atoms(m,b,mt,bt,regions.context,regions.region,regions.interfaces,reach))
        contact=torch.cat((strict[:3],cross[1:3],strict[3:]))
    return PartitionedCounts(regions.collapse(m),regions.collapse(b),
           (context*density).sum()/density.sum(),mt.sum(1),bt.sum(1),strict,contact)


class RegionalBudgetChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(521)
        torch.set_num_threads(1)

    def test_remote_island_cannot_supply_a_deficit(self):
        mean=torch.tensor([[[9.,1.,0.,1.,9.]]],dtype=torch.double)
        burst=torch.tensor([[[1.,9.,0.,9.,1.]]],dtype=torch.double)
        support=mean[0]>0
        h=mean.new_tensor([[0.,1.,0.,0.,1.]])
        labels=torch.full((1,5),7)
        eye=torch.eye(5,dtype=mean.dtype).reshape(5,1,5)
        footprints=torch.stack((eye[0]+eye[1],eye[3]+eye[4],eye[0]+eye[1]+eye[3]+eye[4],
                                .3*eye[0]+.7*eye[4],eye[2]))
        p=regional_witness(footprints,h,support,mean,burst,labels)
        torch.testing.assert_close(p.compartment_fields[1,:,0],mean.new_tensor([10.,10.,20.,5.,0.]))
        torch.testing.assert_close(p.balanced_fields()[1,:3,0],mean.new_tensor([18.,2.,20.]))
        # Change only the remote field, and separately crop it away.
        modified=burst.clone()
        modified[...,3:]*=4.
        changed=regional_witness(footprints,h,support,mean,modified,labels)
        self.assertEqual(p.compartment_fields[1,0].item(),changed.compartment_fields[1,0].item())
        crop=regional_witness(footprints[:1,:,:2],h[:,:2],support[:,:2],mean[:,:,:2],burst[:,:,:2])
        torch.testing.assert_close(crop.compartment_fields[:,0],p.compartment_fields[:,0])
        self.assertNotEqual(crop.balanced_fields()[1,0].item(),p.balanced_fields()[1,0].item())

    def test_fractional_footprint_and_distinct_context_on_each_label(self):
        mean=torch.tensor([[[2.,4.,6.,8.]],[[4.,3.,2.,1.]]],dtype=torch.double)
        burst=mean.new_tensor([[[7.,1.,2.,9.]],[[2.,8.,3.,4.]]])
        h=mean.new_tensor([[0.,.4,.8,1.]])
        support=torch.ones_like(h,dtype=torch.bool)
        labels=torch.tensor([[10,10,3,3]])
        density=mean.new_tensor([[1.,3.,3.,1.]])
        # Repeated pieces at pixel 0 add, and query 1 overlaps query 0.
        sparse=CaptureProjector.from_memberships(PhysicalGrid(1,4,1.),[0,0,0,1,1,1,1],
                [0,0,3,0,1,2,3],mean.new_tensor([.2,.3,.8,1.,1.,1.,1.]),3)
        parts=regional_witness(sparse,h,support,mean,burst,labels,density)
        cropped=[]
        for section in (slice(0,2),slice(2,4)):
            select=torch.eye(2,dtype=mean.dtype).reshape(2,1,2)
            cropped.append(regional_witness(select,h[:,section],support[:,section],mean[:,:,section],
                            burst[:,:,section],density=density[:,section]).compartment_fields)
        field=torch.cat(cropped,1)
        expected=torch.stack((.5*field[:,0]+.8*field[:,3],field.sum(1),field[:,0]*0),dim=1)
        torch.testing.assert_close(parts.compartment_fields,expected)
        # Diagonal contact is not face connectivity.
        lab,n=tissue_components(torch.eye(2,dtype=torch.bool))
        self.assertEqual(n,2)
        self.assertNotEqual(lab[0,0].item(),lab[1,1].item())

    def test_fit_domain_contract_and_reload(self):
        cfg=VirtualTranscriptomeConfig(genes=2,programs=2,channels=2,scales_um=(.4,),history_steps=1,
              history_distance_um=0.,max_offset_um=.7,burst_mode="mixture",marginalization="laplace",laplace_panels=5)
        base=VirtualHETranscriptome(cfg).double()
        data=[]
        labels=torch.tensor([[1,1,2]])
        geometry=torch.eye(3,dtype=torch.double).reshape(3,1,3)
        for i,g in enumerate(("x","y","z")):
            data.append(dict(image=torch.rand(1,3,3,dtype=torch.double)*.6+.2,tissue=torch.ones(1,3),
                spot_masks=geometry,pixel_size_um=1.,counts=torch.tensor([[i+1,2],[2,3],[4,1]]),
                observed_mask=torch.ones(3,2,dtype=torch.bool),group_id=g,budget_regions=labels))
        def factory(rows):
            return FoldCore(deepcopy(base),(),("a","b"),"seed521")
        trained,report=fit_crossfit_gate(data,factory,gene_ids=["a","b"],kind="compartment_balanced_spatial",
                                         profile_options=dict(rounds=0,log_bound=0.))
        self.assertEqual(trained.fit_ancestry["budget_region_source"],"explicit")
        self.assertIn("mass_balanced_spatial",report["gate"]["same_held_rows_controls"])
        with self.assertRaisesRegex(ValueError,"one H budget-region rule"):
            fit_crossfit_gate([*data[:2],dict(data[2],budget_regions=None)],factory,gene_ids=["a","b"],
                              kind="compartment_balanced_spatial")
        # Exercise a nontrivial saved combination on a new image.
        mean=ProfiledNativePredictor(base,[0.,0.,0.],[1.,0.],"joint")
        other=deepcopy(base)
        with torch.no_grad(): other.gene_logits[:,1].add_(1.)
        burst=ProfiledNativePredictor(other,[.1,0.,.1],[.4,1.],"joint")
        net=CrossfitNativePredictor(mean,burst,[.1,.6,.3,0.],trained.fit_ancestry)
        im=torch.rand(1,3,3,dtype=torch.double)*.7+.1
        with torch.no_grad():
            with self.assertRaisesRegex(ValueError,"requires its registered"):
                net(im,geometry,1.)
            pred=net(im,geometry,1.,budget_regions=labels)
            stream=io.BytesIO()
            save_crossfit_predictor(net,stream,dict(gene_ids=["a","b"],pixel_size_um=1.,
                                  fitting_group_ids=["x","y","z"],stain_convention="RGB"))
            stream.seek(0)
            loaded,_=load_crossfit_predictor(stream)
            window=geometry[[0]]+.5*geometry[[2]]
            sparse=CaptureProjector.from_dense_masks(PhysicalGrid(1,3,1.),window)
            out=loaded(im,sparse,1.,budget_regions=labels,gene_indices=[1])
            torch.testing.assert_close(out,pred[[0],1:]+.5*pred[[2],1:])
            void=loaded(im,sparse,1.,tissue=torch.zeros(1,3),budget_regions=labels)
            torch.testing.assert_close(void,torch.zeros_like(void))
