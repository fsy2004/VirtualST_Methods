import io
import unittest
from copy import deepcopy

import torch
from tools.research_hub_20261016.virtual_he_crossfit_gate import (
    CrossfitNativePredictor, FoldCore, fit_crossfit_gate, fit_gate_moments, gate_influence, section_moments,
    load_crossfit_predictor, save_crossfit_predictor)
from tools.research_hub_20261016.virtual_he_transcriptome import VirtualHETranscriptome, VirtualTranscriptomeConfig


def gate_case(group,h,n,target):
    y=torch.full((n,1),target,dtype=torch.double)
    return section_moments(group,h,y*0,y*0+10,y,torch.ones_like(y,dtype=torch.bool))


class CrossfitChecks(unittest.TestCase):
    def test_unequal_sections_shift_and_context(self):
        rows=[gate_case("low",.2,1,2),gate_case("high",.8,5,8),gate_case("high",.8,15,8)]
        uniform=fit_gate_moments(rows)
        self.assertAlmostEqual(uniform["coefficients"][0],.5)
        self.assertAlmostEqual(uniform["gate_fitting_risk"]["stack"],9.)
        contextual=fit_gate_moments(rows,"program_diversity")
        self.assertAlmostEqual(contextual["coefficients"][0],0.)
        self.assertAlmostEqual(contextual["coefficients"][1],1.)
        self.assertAlmostEqual(contextual["gate_fitting_risk"]["stack"],0.)
        shrunk=fit_gate_moments(rows,"program_diversity",1.)
        self.assertGreater(shrunk["coefficients"][0],0.)
        self.assertLess(shrunk["coefficients"][1],1.)
        # Unseen contexts obeying/reversing the fitted relation yield different risks.
        def fresh_risk(gate,ys):
            a,b=gate["coefficients"]
            return sum((y-10*((1-h)*a+h*b))**2 for h,y in zip((.2,.8),ys))/2
        self.assertAlmostEqual(fresh_risk(contextual,[2,8]),0.)
        self.assertAlmostEqual(fresh_risk(contextual,[8,2]),36.)
        self.assertAlmostEqual(fresh_risk(uniform,[8,2]),9.)
        tied=fit_gate_moments([gate_case("low",.2,1,2),gate_case("high",.2,5,8)],"program_diversity")
        self.assertEqual(*tied["coefficients"])
        self.assertAlmostEqual(tied["coefficients"][0],.5)

    def test_function_change_is_measured_in_native_units(self):
        rows=[gate_case("low",.2,2,2),gate_case("high",.8,10,8)]
        fit=fit_gate_moments(rows)
        deleted=gate_influence(rows,fit)
        self.assertEqual(len(deleted),2)
        for row in deleted:
            self.assertAlmostEqual(row["fixed_column_rms_prediction_change"],3.)
            self.assertGreaterEqual(row["fixed_column_mse_change_bound"],9.)
        factor=7.
        scaled=[dict(row,alignment=row["alignment"]*factor**2,
                         contrast_ss=row["contrast_ss"]*factor**2,
                         residual_ss=row["residual_ss"]*factor**2) for row in rows]
        new=fit_gate_moments(scaled)
        self.assertAlmostEqual(new["coefficients"][0],fit["coefficients"][0])
        self.assertAlmostEqual(gate_influence(scaled,new)[0]["fixed_column_rms_prediction_change"],21.)

    def test_whole_patient_training_boundary_and_reload(self):
        torch.manual_seed(519)
        torch.set_num_threads(1)
        cfg=VirtualTranscriptomeConfig(genes=2,programs=2,channels=2,scales_um=(.5,),history_steps=1,
               history_distance_um=0.,max_offset_um=.6,burst_mode="mixture",
               marginalization="laplace",laplace_panels=6)
        base=VirtualHETranscriptome(cfg).double()
        panel=("gene0","gene1")
        data=[]
        for i,group in enumerate(("A","A","B","C")):
            y=torch.tensor([[2.,4.],[4.,2.]],dtype=torch.double)+i
            v=torch.ones_like(y,dtype=torch.bool)
            v[0,1]=False
            y[~v]=float("nan")
            data.append(dict(group_id=group,gene_ids=panel,image=torch.rand(1,2,3,dtype=torch.double)*.7+.1,
                 tissue=torch.ones(1,2,dtype=torch.bool),pixel_size_um=1.,
                 spot_masks=torch.eye(2,dtype=torch.double).reshape(2,1,2),counts=y,observed_mask=v))
        boundaries=[]
        def factory(rows):
            model=deepcopy(base)
            groups=tuple(sorted({s["group_id"] for s in rows}))
            boundaries.append(groups)
            # Explicit target-informed initialization inside this fold.
            value=torch.cat([s["counts"][s["observed_mask"]] for s in rows]).mean()
            with torch.no_grad():
                model.activity_map.bias.fill_(value.log().item())
            return FoldCore(model,groups,panel,"constructed-fold-mean")
        options=dict(gene_ids=panel,kind="program_diversity",profile_options=dict(log_bound=0.,rounds=0))
        predictor,report=fit_crossfit_gate(data,factory,**options)
        self.assertEqual(boundaries,[("B","C"),("A","C"),("A","B"),("A","B","C")])
        self.assertEqual(report["gate"]["observed_entries"],{"A":6,"B":3,"C":3})
        with self.assertRaisesRegex(ValueError,"actual crossfit"):
            save_crossfit_predictor(predictor,io.BytesIO(),dict(gene_ids=list(reversed(panel)),
                fitting_group_ids=["A","B","C"],pixel_size_um=1.,stain_convention="RGB"))
        changed=[dict(s,counts=s["counts"]*3) if s["group_id"]=="A" else s for s in data]
        _,changed_report=fit_crossfit_gate(changed,factory,**options)
        for idx in (0,1):
            for name in ("mean_prediction_sum","burst_prediction_sum","context"):
                self.assertEqual(report["sections"][idx][name],changed_report["sections"][idx][name])
        new_image=torch.rand(1,2,3,dtype=torch.double)*.6+.2
        masks=data[0]["spot_masks"]
        saved=io.BytesIO()
        save_crossfit_predictor(predictor,saved,dict(gene_ids=list(panel),fitting_group_ids=["A","B","C"],
                                                     pixel_size_um=1.,stain_convention="RGB"))
        saved.seek(0)
        restored,_=load_crossfit_predictor(saved)
        self.assertEqual(restored.fit_ancestry,predictor.fit_ancestry)
        torch.testing.assert_close(restored(new_image,masks[:1],1.,gene_indices=[1]),
                                   predictor(new_image,masks,1.)[:1,1:])
        # The fitted fixture is a null contrast. Independently exercise the
        # interior, image-dependent deployment path at known distinct scales.
        alternative=deepcopy(predictor.burst)
        alternative.weights.mul_(1.75)
        interior=CrossfitNativePredictor(predictor.mean,alternative,[.1,.8])
        m,h=predictor.mean.predict_with_context(new_image,masks,1.)
        b=alternative(new_image,masks,1.)
        expected=m+(.1+.7*h)*(b-m)
        self.assertGreater((expected-m).abs().max().item(),.1)
        stream=io.BytesIO()
        save_crossfit_predictor(interior,stream,dict(gene_ids=list(panel),fitting_group_ids=["A","B","C"],
                                                     pixel_size_um=1.,stain_convention="RGB"))
        stream.seek(0)
        interior_again,_=load_crossfit_predictor(stream)
        torch.testing.assert_close(interior_again(new_image,masks[:1],1.,gene_indices=[0]),
                                   expected[:1,:1])
        with self.assertRaisesRegex(ValueError,"ancestry"):
            fit_crossfit_gate(data,lambda rows:FoldCore(base,("A","B","C"),panel,"leaky"),**options)
        with self.assertRaisesRegex(ValueError,"partition"):
            fit_crossfit_gate(data,factory,folds=[["A","B"],["B","C"]],**options)
