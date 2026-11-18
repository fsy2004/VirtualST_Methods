import io
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from tools.research_hub_20261016.virtual_he_profile import (
    fit_physical_columns, fit_profiled_pair, load_profiled_predictor,
    profile_amplitudes, save_profiled_predictor)
from tools.research_hub_20261016.virtual_he_transcriptome import (
    VirtualHETranscriptome, VirtualTranscriptomeConfig)


def two_program_columns(shape):
    """Two program-specific genes measured at source and destination."""
    source = np.array([np.exp(shape[0]),1.])
    capacity = np.exp(shape[1])

    def capture(q):
        accepted = q*capacity/(capacity+q.sum())
        return np.r_[q-accepted,accepted]

    mean = capture(source)
    burst = .5*(capture(source*[1.,0.])+capture(source*[1.,2.]))
    return mean/2,burst/2   # four observed entries in one patient


class NativeProfileChecks(unittest.TestCase):
    def test_conditional_faces_and_collinearity(self):
        m = np.array([1.,3.,2.])
        for y,expected in ((2*m,2.),(-m,0.)):
            mean,burst=profile_amplitudes(m,m,y)
            np.testing.assert_allclose(mean.weights,[expected,0])
            np.testing.assert_allclose(burst.weights,[expected,0])
        b = np.array([2.,1.,5.])
        _,fit=profile_amplitudes(m,b,2.*m+.3*b)
        np.testing.assert_allclose(fit.weights,[2.,.3],atol=1e-12)

    def test_reoptimized_mean_reaches_independent_rank_one_floor(self):
        y = np.array([10.,12.,6.,4.])
        def fit(target):
            return fit_physical_columns(two_program_columns,target/2.,np.full(2,-2.),
                                        np.full(2,2.),rounds=7,derivative_step=.003)
        report=fit(y)
        # Every mean response here is an outer product (retained/deposited
        # fractions times positive gene supply). The best rank-one matrix
        # gives an independent global lower bound, attained inside this box.
        floor=np.linalg.svd(y.reshape(2,2),compute_uv=False)[1]**2/4
        self.assertAlmostEqual(report["mean"]["risk"],floor,places=8)
        self.assertLess(report["burst"]["risk"],1e-20)
        self.assertGreater(report["tangent"]["residual_energy_fraction"],.01)
        self.assertLess(report["mean"]["risk"],report["mean"]["initial_profiled_risk"])

        # A changed source ratio and capacity produces a different contrast
        # at the initial shape, but nonlinear baseline refitting absorbs it.
        null=fit(np.array([4.,2.,4.,2.]))
        self.assertGreater(null["mean"]["initial_profiled_risk"],.1)
        self.assertLess(null["mean"]["risk"],1e-12)
        self.assertLess(null["burst"]["risk"],1e-12)

    def test_shape_homogeneity_and_patient_weighted_saved_prediction(self):
        torch.manual_seed(517)
        torch.set_num_threads(1)
        cfg=VirtualTranscriptomeConfig(genes=3,programs=2,channels=3,scales_um=(.5,),
                history_steps=2,history_distance_um=.4,max_offset_um=1.,kinetics_model="lifecycle",
                burst_mode="independent",orientation_scope="territory",marginalization="laplace",
                laplace_panels=6)
        net=VirtualHETranscriptome(cfg).double()
        shape=torch.tensor([.3,-.2,.4],dtype=torch.double)
        masks=torch.eye(6,dtype=torch.double).reshape(6,2,3)
        domains=torch.tensor([[0,0,1],[0,0,1]])
        data=[]
        with torch.no_grad():
            for index,group in enumerate(("A","A","B")):
                image=torch.rand(2,3,3,dtype=torch.double)*.65+.15
                obs=net.predict(image,masks,1.,territories=domains,physical_shape=shape,
                                burst_reference="matched_mean")
                counts=(600*(.8*obs["burst_reference_counts"]+.2*obs["counts"])).round()
                valid=torch.ones_like(counts,dtype=torch.bool)
                valid[index::3,index]=False
                counts[~valid]=float("nan")
                data.append(dict(image=image,tissue=torch.ones_like(domains),spot_masks=masks,
                     pixel_size_um=1.,territories=domains,counts=counts,observed_mask=valid,group_id=group))
        mean,burst,report=fit_profiled_pair(net,data,log_bound=[.6,.6,0.],rounds=1)
        self.assertLessEqual(report["burst"]["risk"],report["mean"]["risk"]+1e-10)
        self.assertEqual(report["observed_entries_per_group"],{"A":32,"B":16})
        for arm,model in (("mean",mean),("burst",burst)):
            errors={"A":[],"B":[]}
            with torch.no_grad():
                for s in data:
                    pred=model.predict(s["image"],masks,1.,tissue=s["tissue"],territories=domains)
                    valid=s["observed_mask"]
                    errors[s["group_id"]].append((pred[valid]-s["counts"][valid]).square())
            risk=np.mean([torch.cat(parts).mean().item() for parts in errors.values()])
            self.assertAlmostEqual(report[arm]["risk"],risk,places=9)
        saved=io.BytesIO()
        save_profiled_predictor(burst,saved,dict(gene_ids=list("abc"),pixel_size_um=1.,
                                stain_convention="RGB",fitting_group_ids=["A","B"]))
        saved.seek(0)
        loaded,meta=load_profiled_predictor(saved)
        self.assertEqual(meta["fitting_group_ids"],["A","B"])
        new_image=torch.rand(2,3,3,dtype=torch.double)*.5+.2
        with torch.no_grad():
            pred=loaded(new_image,masks[1::2],1.,territories=domains,gene_indices=[2,0])
            full=burst(new_image,masks,1.,territories=domains)
            torch.testing.assert_close(pred,full[1::2][:,[2,0]])

    def test_refinement_through_full_model_reprofiles_source_amplitude(self):
        torch.manual_seed(518)
        torch.set_num_threads(1)
        config=VirtualTranscriptomeConfig(genes=2,programs=1,channels=2,history_steps=1,
                 history_distance_um=0.,max_offset_um=0.,burst_mode="independent",
                 marginalization="laplace",laplace_panels=6)
        core=VirtualHETranscriptome(config).double()
        initial=core.gene_logits.detach().clone()
        image=torch.full((2,2,3),.6,dtype=torch.double)
        specimen=dict(image=image,tissue=torch.ones(2,2,dtype=torch.bool),
            spot_masks=torch.ones(1,2,2,dtype=torch.double),pixel_size_um=1.,
            counts=torch.tensor([[2.,14.]],dtype=torch.double),
            observed_mask=torch.ones(1,2,dtype=torch.bool),group_id="invented")
        mean,candidate,report=fit_profiled_pair(core,[specimen],log_bound=0.,mode="local",
                                rounds=0,core_rounds=3,core_radius=.6)
        for name,predictor in (("mean",mean),("burst",candidate)):
            self.assertLess(report[name]["risk"],.05*report["fixed_core_arms"][name]["risk"])
            out=predictor(image,specimen["spot_masks"],1.,tissue=specimen["tissue"])
            self.assertAlmostEqual(report[name]["risk"],(out-specimen["counts"]).square().mean().item())
        torch.testing.assert_close(core.gene_logits,initial)
        self.assertFalse(mean.core.gene_logits.requires_grad)
        self.assertNotEqual(mean.core.gene_logits.data_ptr(),candidate.core.gene_logits.data_ptr())

    def test_zero_mixture_face_can_reopen(self):
        # Exact model of a two-gene signed composition perturbation. Initially
        # the burst column points away from the target, so NNLS sets its weight to zero.
        class TwoGeneColumns(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config=SimpleNamespace(burst_mode="mixture",programs=1)
                self.promoters=torch.nn.Linear(1,1,bias=False).double()
                self.promoters.weight.data.fill_(-.1)
                self.register_buffer("gene_logits",torch.zeros(1,2,dtype=torch.double))

            def predict(self,image,masks,spacing,**kwargs):
                mean=torch.ones_like(self.gene_logits)
                b=mean+mean.new_tensor([[1.,-1.]])*self.promoters.weight.tanh()
                return dict(burst_reference_counts=mean,counts=b)

        net=TwoGeneColumns()
        sample=dict(image=torch.zeros(1,1,3),spot_masks=torch.ones(1,1,1),tissue=torch.ones(1,1),
                    pixel_size_um=1.,observed_mask=torch.ones(1,2,dtype=torch.bool),
                    counts=torch.tensor([[14,6]]),group_id="invented")
        mean,burst,report=fit_profiled_pair(net,[sample],rounds=0,log_bound=0.,
                                            core_rounds=1,core_radius=.8)
        self.assertEqual(report["fixed_core_arms"]["burst"]["weights"][1],0.)
        self.assertAlmostEqual(report["mean"]["risk"],16.)
        self.assertLess(report["burst"]["risk"],1e-20)
        self.assertIn("burst_alignment",report["burst"]["selected_proposal"])
