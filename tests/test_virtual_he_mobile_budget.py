import io
import unittest
from copy import deepcopy
from dataclasses import replace

import torch
from tools.research_hub_20261016.virtual_he_capture import CaptureProjector,PhysicalGrid
from tools.research_hub_20261016.virtual_he_compartments import resident_mobile_step
from tools.research_hub_20261016.virtual_he_crossfit_gate import (
    CrossfitNativePredictor,FoldCore,fit_crossfit_gate,fit_gate_moments,save_crossfit_predictor,load_crossfit_predictor)
from tools.research_hub_20261016.virtual_he_profile import ProfiledNativePredictor
from tools.research_hub_20261016.virtual_he_spatial_gate import (
    PartitionedCounts,regional_capture,pool_balancing,spatial_section,_balanced_atoms)
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualHETranscriptome,VirtualTranscriptomeConfig


def pool_witness(mean,burst,availability=1.,pore=1.):
    # [pool,4] amounts (resident, retained mobile, previously deposited)
    h=mean.new_tensor([[0.,1.,0.,1.]])
    labels=torch.tensor([[0,0,1,1]])
    support=torch.ones_like(h);perm=h.new_tensor([[1.,pore,1.,1.]])
    eye=torch.eye(4,dtype=h.dtype).reshape(4,1,4)
    regions=regional_capture(eye,h,support,support,1.,labels,perm)
    def project(pools):
        return regions.capture.project(pools.reshape(3,1,4)).T.reshape(3,2,6,1)
    m,b=project(mean),project(burst)
    protected,eligible=pool_balancing(regions,m,b,availability,2.)
    m,b=m.sum(0),b.sum(0)
    args=(m[:,:4],b[:,:4],m[:,4:],b[:,4:],regions.context,regions.region)
    strict=regions.collapse(_balanced_atoms(*args))
    contact=regions.collapse(_balanced_atoms(*args,regions.interfaces,2.))
    return PartitionedCounts(regions.collapse(m[:,:4]),regions.collapse(b[:,:4]),h.mean(),
                m[:,4:].sum(1),b[:,4:].sum(1),strict,
                torch.cat((strict[:3],contact[1:3],strict[-1:])),protected,eligible)


class MobileBudgetChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(523)

    def test_same_totals_opposed_pools(self):
        m=torch.tensor([[2.,8.,8.,2.],[8.,2.,2.,8.],[0.,0.,0.,0.]],dtype=torch.double)
        b=m[[1,0,2]]
        compartments=pool_witness(m,b)
        target=compartments.molecular_atoms()[3]
        torch.testing.assert_close(target[:,0],m.new_tensor([13.,13.,7.,7.]))
        torch.testing.assert_close(compartments.protected_atoms[3,:,0],m.new_full((4,),5.))
        torch.testing.assert_close(compartments.eligible_atoms[3,:,0],m.new_tensor([8.,8.,2.,2.]))
        self.assertTrue(bool(torch.all(compartments.contact_fields==10)))
        samples=[spatial_section(g,compartments,target,target.bool()) for g in ("A","B")]
        self.assertAlmostEqual(fit_gate_moments(samples,"mobile_contact_spatial")["gate_fitting_risk"]["stack"],0.)
        self.assertAlmostEqual(fit_gate_moments(samples,"contact_balanced_spatial")["gate_fitting_risk"]["stack"],9.)
        self.assertAlmostEqual(fit_gate_moments(samples,"pool_strict_spatial")["gate_fitting_risk"]["stack"],9.)
        blocked=pool_witness(m,b,pore=0.)
        torch.testing.assert_close(blocked.molecular_atoms()[3],blocked.molecular_atoms()[1])

    def test_arrival_eligibility_and_release_kinetics(self):
        # Same total fields at every release rate. Loss is identical in both
        # compartments; only the partition of surviving RNA changes.
        one=torch.tensor(1.,dtype=torch.double)
        mean=one.new_tensor([9.,1.,1.,9.]);burst=one.new_tensor([1.,9.,9.,1.])
        answers=[]
        for k in (.1,4.):
            r,f=one*0,one*0
            for _ in range(100):r,f=resident_mobile_step(r,f,one,.2*one,.2*one,k*one,.01)
            def pools(field):
                return torch.stack((field*r/(r+f),field*0,field*f/(r+f)))
            full=pool_witness(pools(mean),pools(burst))
            half=pool_witness(pools(mean),pools(burst),availability=.5)
            none=pool_witness(pools(mean),pools(burst),availability=0.)
            expected=5+4*f/(r+f)
            torch.testing.assert_close(full.molecular_atoms()[3,0,0],expected)
            torch.testing.assert_close(half.molecular_atoms()[3,0,0],(expected+5)/2)
            torch.testing.assert_close(none.molecular_atoms()[3,0,0],one*5)
            answers.append((r+f,expected))
        torch.testing.assert_close(answers[0][0],answers[1][0])
        self.assertGreater((answers[1][1]-answers[0][1]).item(),2.)

    def test_profiled_pool_readout_against_independent_fixed_drive(self):
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=2,scales_um=(.5,),
            history_steps=2,history_distance_um=.4,kinetics_model="lifecycle",kinetic_classes=2,
            transit_speed_um=.7,max_offset_um=1.3,burst_mode="mixture",marginalization="laplace",laplace_panels=6)
        im=torch.rand(2,3,3,dtype=torch.double)*.7+.1
        dense=torch.eye(6,dtype=torch.double).reshape(6,2,3)
        labels=torch.tensor([[0,0,1],[0,1,1]])
        for scope in ("global","territory"):
            actual=VirtualHETranscriptome(replace(cfg,orientation_scope=scope)).double()
            fixed=VirtualHETranscriptome(replace(cfg,orientation_scope=scope,burst_mode="matched_mean")).double()
            fixed.load_state_dict(actual.state_dict())
            prof=ProfiledNativePredictor(actual,[.2,.3,0.],[.8,.6],"joint")
            sparse=CaptureProjector.from_dense_masks(PhysicalGrid(2,3,1.),dense[::2])
            for mode in ("local","history","localization","joint"):
                prof.mode=mode
                pools=prof.predict_pools(im,sparse,1.,capture_efficiency=.7,territories=labels,gene_indices=[2,0])
                expected=[]
                for model in (fixed,actual):
                    out=model.predict(im,dense,1.,mode=mode,territories=labels,physical_shape=prof.physical_shape)
                    if scope=="global":
                        weight=out["orientation_weights"][1]
                    else:
                        weight=out["territory_positive_probability"][labels]
                    resident=torch.lerp(out["resident_pools"][0],out["resident_pools"][1],weight)
                    fields=torch.stack((resident,out["retained"]-resident,out["deposited"]))
                    expected.append(.7*(torch.einsum("shw,kphw->ksp",dense[::2],fields)@out["gene_composition"][:,[2,0]]))
                torch.testing.assert_close(pools,.8*expected[0]+.6*expected[1])
                torch.testing.assert_close(pools.sum(0),prof(im,sparse,1.,capture_efficiency=.7,territories=labels,gene_indices=[2,0]))
                self.assertTrue(bool((pools>=-1e-13).all()))

    def test_group_fit_availability_reload_and_queries(self):
        core=VirtualHETranscriptome(VirtualTranscriptomeConfig(genes=2,programs=2,channels=2,
               scales_um=(.4,),history_steps=1,history_distance_um=0.,max_offset_um=.6,
               kinetics_model="lifecycle",burst_mode="shared",marginalization="laplace",laplace_panels=4)).double()
        def factory(rows):return FoldCore(deepcopy(core),(),("a","b"),"seed523")
        labels=torch.tensor([[0,0,1,1]])
        eye=torch.eye(4,dtype=torch.double).reshape(4,1,4)
        data=[dict(group_id=g,image=torch.rand(1,4,3,dtype=torch.double)*.6+.2,spot_masks=eye,
               observed_mask=torch.ones(4,2,dtype=torch.bool),counts=torch.tensor([[2,1],[4,3],[2,2],[3,5]])+i,
               tissue=torch.ones(1,4),pixel_size_um=1.,budget_regions=labels) for i,g in enumerate(("A","B","C"))]
        model,report=fit_crossfit_gate(data,factory,gene_ids=["a","b"],kind="mobile_contact_spatial",
                    contact_length_um=2.,arrival_availability=.4,profile_options=dict(log_bound=0.,rounds=0))
        controls=report["gate"]["same_held_rows_controls"]
        self.assertTrue({"contact_balanced_spatial","pool_strict_spatial"}<=controls.keys())
        with torch.no_grad():
            model.endpoints.copy_(model.endpoints.new_tensor([.1,.2,.1,.3,.2,.1]))
            model.burst.core.gene_logits[:,0].add_(.8)
            im=torch.rand(1,4,3,dtype=torch.double)*.7+.1
            pools=model.predict_availability(im,eye,1.,budget_regions=labels)
            out=model(im,eye,1.,budget_regions=labels)
            torch.testing.assert_close(pools.sum(0),out)
            stream=io.BytesIO()
            save_crossfit_predictor(model,stream,dict(gene_ids=["a","b"],pixel_size_um=1.,
                                   fitting_group_ids=["A","B","C"],stain_convention="RGB"))
            stream.seek(0)
            loaded,_=load_crossfit_predictor(stream)
            self.assertEqual(loaded.fit_ancestry["arrival_availability"],.4)
            sparse=CaptureProjector.from_dense_masks(PhysicalGrid(1,4,1.),eye[[0]]+.5*eye[[2]])
            selected=loaded.predict_availability(im,sparse,1.,budget_regions=labels,gene_indices=[1])
            torch.testing.assert_close(selected,pools[:,[0],1:]+.5*pools[:,[2],1:])
