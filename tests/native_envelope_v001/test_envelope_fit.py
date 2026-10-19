"""Complete new fitting boundaries; invented inputs and one finite base fit."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from envelope_fixture import (
    BASE_REFERENCE,backbone_factory,make_batch,make_cases,cases_three_patients,
    make_compiled_base,block_manifest,
)
from virtualst.native_envelope_v001.contracts import SolverConfig,mix_native
from virtualst.native_envelope_v001.training import EnvelopeFitConfig,fit_envelope
from virtualst.native_envelope_v001.persistence import load_h_only
from virtualst.native_relation_v002.model import RelationConfig
from virtualst.native_relation_v002.training import FitConfig
import virtualst.native_envelope_v001.training as engine


def config():
    return EnvelopeFitConfig(seconds=90,base_config=FitConfig(seconds=25,
        warmup_steps=1,joint_steps=1,terminal_steps=1,weight_decay=0),
        solver_config=SolverConfig(ridge=.1,outer_steps=8,inner_steps=8,
                                   certificate_shrinks=4),basis_anchors=1)


def relation(mode="query"):
    return RelationConfig(width=8,heads=2,probe_width=2,code_width=4,seed=37,mode=mode)


def B_C():
    cases=cases_three_patients()
    B=tuple(case for case in cases if case.patient_id in ("p1","p2"))
    C=tuple(case for case in cases if case.patient_id=="p3")
    return cases,B,C


def stub(base):
    return SimpleNamespace(model=base,report={"complete_predictor":True,
        "status":"CONSTRUCTED_NO_FIT_STUB"},checkpoint=None)


class EnvelopeFitTests(unittest.TestCase):
    def test_zero_weight_reference_values_do_not_change_exact_null_fallback(self):
        direct=np.array([[.1],[.2]],dtype=np.float64)
        branches=np.array([[[.1],[2.]],[[11.],[13.]]],dtype=np.float64)
        coefficients=np.array([[[.3],[0.]]],dtype=np.float64)
        pi=np.ones((2,1),dtype=np.float64)
        calibration=mix_native(direct,branches,pi,coefficients)
        skipped=branches.copy();skipped[1]=direct
        deployment=mix_native(direct,skipped,pi,coefficients)
        np.testing.assert_array_equal(calibration,deployment)
        self.assertEqual(calibration[0,0],direct[0,0])
        self.assertGreater(calibration[1,0],direct[1,0])

    def test_one_complete_fit_keeps_C_outside_dictionary_and_exports_new_H(self):
        cases,B,C=B_C();predicted=set();events=[]
        real_forward=engine.decompose_batch;real_align=engine.align_case
        def forward(model,batch,*args,**kwargs):
            events.append(("H_forward",batch.case_id));predicted.add(batch.case_id)
            return real_forward(model,batch,*args,**kwargs)
        def align(case,*args,**kwargs):
            self.assertEqual(predicted,{value.case_id for value in C})
            events.append(("target_alignment",case.case_id))
            return real_align(case,*args,**kwargs)
        rng=torch.random.get_rng_state().clone()
        with tempfile.TemporaryDirectory(prefix="native_envelope_fit_") as temporary:
            destination=Path(temporary)/"predictor"
            with patch.object(engine,"decompose_batch",side_effect=forward), \
                 patch.object(engine,"align_case",side_effect=align):
                result=fit_envelope(cases,B_patient_ids=("p1","p2"),
                    block_manifest=block_manifest(B),backbone_factory=backbone_factory,
                    base_reference=BASE_REFERENCE,relation_config=relation(),panel_size=4,
                    config=config(),export_directory=destination)
            self.assertTrue(result.report["complete_predictor"],result.report)
            self.assertEqual(result.report["status"],"COMPLETE")
            self.assertEqual(result.report["base_fit"]["costs"]["committed_steps"],3)
            self.assertTrue(result.report["calibration"]["strict"])
            self.assertTrue(result.report["dictionary_frozen_before_C"])
            self.assertEqual(result.model.base_model.compiled_state.identity,
                             result.report["calibrated_dictionary_identity"])
            self.assertEqual(result.model.base_model.preprocessing.metadata["training_patient_ids"],["p1","p2"])
            self.assertEqual(result.report["costs"]["C_case_forwards"],len(C))
            self.assertEqual(events[:len(C)],[("H_forward",case.case_id) for case in C])
            self.assertEqual(result.report["export"],"COMPLETE_EXCLUSIVE_H_ONLY")
            new_H=make_batch("new_H","new_patient",offset=.27)
            prediction=result.model.predict_mean(new_H)
            restored,metadata=load_h_only(destination,backbone_factory=backbone_factory)
            torch.testing.assert_close(restored.predict_mean(new_H),prediction,rtol=0,atol=0)
            self.assertEqual(restored.prediction_identity(),result.model.prediction_identity())
            self.assertEqual({name:p.requires_grad for name,p in restored.base_model.named_parameters()},
                             {name:p.requires_grad for name,p in result.model.base_model.named_parameters()})
            # The fitted predictor, not a hand-assembled state, must survive a
            # fresh process with exactly the calibrated execution recipe.
            output=Path(temporary)/"fresh_prediction.npy"
            child="""
import sys,numpy as np,torch
torch.set_num_threads(1)
from envelope_fixture import backbone_factory,make_batch
from virtualst.native_envelope_v001.persistence import load_h_only
model,_=load_h_only(sys.argv[1],backbone_factory=backbone_factory)
batch=make_batch('new_H','new_patient',offset=.27)
np.save(sys.argv[2],model.predict_mean(batch).numpy(),allow_pickle=False)
"""
            fresh=subprocess.run([sys.executable,"-c",child,str(destination),str(output)],
                capture_output=True,text=True,timeout=60,env=os.environ.copy())
            self.assertEqual(fresh.returncode,0,(fresh.stdout+fresh.stderr)[-8000:])
            np.testing.assert_array_equal(np.load(output,allow_pickle=False),prediction.numpy())
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))

    def test_incomplete_solver_or_finalizer_never_becomes_a_completed_zero(self):
        cases,B,C=B_C()
        for broken in ("solver","finalizer"):
            with self.subTest(stage=broken):
                base=make_compiled_base(cases=B)
                target="fit_coefficients" if broken=="solver" else "compile_codes"
                with patch.object(engine,"fit_dictionary",return_value=stub(base)), \
                     patch.object(engine,target,side_effect=TimeoutError):
                    result=fit_envelope(cases,B_patient_ids=("p1","p2"),
                        block_manifest=block_manifest(B),backbone_factory=backbone_factory,
                        base_reference=BASE_REFERENCE,relation_config=relation(),panel_size=4,config=config())
                self.assertIsNone(result.model)
                self.assertFalse(result.report["complete_predictor"])
                self.assertIsNotNone(result.checkpoint)
                self.assertEqual(result.report["status"],"NO_COMPLETE_PREDICTOR")

    def test_low_patient_mode_is_explicit_and_uses_full_F_direct_ancestry(self):
        cases=make_cases();base=make_compiled_base(mode="direct",cases=cases)
        with patch.object(engine,"fit_dictionary",return_value=stub(base)) as fit, \
             patch.object(engine,"compile_codes",return_value=base.compiled_state):
            result=fit_envelope(cases,B_patient_ids=("p1",),block_manifest={},
                backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,
                relation_config=relation(),panel_size=4,config=config())
        self.assertTrue(result.report["complete_predictor"],result.report)
        self.assertEqual(result.report["status"],"DIRECT_LOW_PATIENT_MODE")
        self.assertEqual(fit.call_args.kwargs["relation_config"].mode,"direct")
        self.assertEqual({c.patient_id for c in fit.call_args.args[0]},{"p1","p2"})
        self.assertEqual(result.report["B_patient_ids"],["p1","p2"])
        self.assertEqual(result.report["C_patient_ids"],[])
        self.assertEqual(result.report["costs"]["C_case_forwards"],0)
        self.assertEqual(result.model.coefficients.shape[1],0)

    def test_invalid_B_split_or_existing_export_fails_before_any_fit(self):
        cases,B,C=B_C()
        with tempfile.TemporaryDirectory(prefix="native_envelope_existing_") as temporary, \
             patch.object(engine,"fit_dictionary",side_effect=AssertionError("unexpected fit")):
            for ids,destination in ((("absent_patient",),None),(("p1",),None),
                                    (("p1","p2"),Path(temporary))):
                with self.subTest(ids=ids,existing=destination is not None):
                    with self.assertRaises((ValueError,FileExistsError)):
                        fit_envelope(cases,B_patient_ids=ids,block_manifest=block_manifest(B),
                            backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,
                            relation_config=relation(),panel_size=4,config=config(),
                            export_directory=destination)

    def test_strong_direct_control_uses_all_F_and_preserves_the_common_panel(self):
        cases,B,C=B_C();base=make_compiled_base(mode="direct",cases=cases)
        panel=tuple(reversed(base.gene_ids))
        with patch.object(engine,"fit_dictionary",return_value=stub(base)) as fit:
            result=engine.fit_direct_control(cases,panel_gene_ids=panel,
                backbone_factory=backbone_factory,base_reference=BASE_REFERENCE,
                relation_config=relation(),config=config().base_config)
        restricted=fit.call_args.args[0]
        self.assertEqual({case.patient_id for case in restricted},{"p1","p2","p3"})
        self.assertTrue(all(case.gene_ids==panel for case in restricted))
        self.assertEqual(fit.call_args.kwargs["relation_config"].mode,"direct")
        self.assertEqual(result.report["control"]["common_panel"],list(panel))
        self.assertTrue(result.report["control"]["independent"])
        self.assertEqual(set(result.model.gene_ids),set(panel))


if __name__=="__main__":unittest.main()
