"""NEW constructed control calibration contracts; no scientific evidence."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import math
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from control_fixture import (BASE_REFERENCE, backbone_factory, make_batch, make_cases,
    cases_three_patients, block_manifest, joint_config, make_control)
import virtualst.native_joint_controls_v001.calibration as calibration
from virtualst.native_joint_controls_v001.calibration import (ControlCalibrationCase,
    ControlEnvelopeFitConfig, compile_control_scenarios, fit_control, fit_control_basis)
from virtualst.native_joint_controls_v001.contracts import ControlFitConfig, NativeTrainingCase, SolverConfig
from virtualst.native_joint_controls_v001.controls import ControlFitResult
from virtualst.native_envelope_v001.contracts import CalibrationCase as NumericCase
from virtualst.native_envelope_v001.risk import build_gene_operators


def fit_config(**changes):
    config = ControlEnvelopeFitConfig(seconds=180, base_config=ControlFitConfig(seconds=50,
        warmup_steps=1, joint_steps=1, terminal_steps=1, weight_decay=0.),
        solver_config=SolverConfig(outer_steps=3, inner_steps=3, certificate_shrinks=3))
    return replace(config, **changes)


def split_cases():
    cases = tuple(sorted(cases_three_patients(), key=lambda c: (c.patient_id, c.case_id)))
    return cases, tuple(c for c in cases if c.patient_id in ("p1", "p2")), tuple(c for c in cases if c.patient_id == "p3")


def stub(dictionary):
    return ControlFitResult(dictionary, dict(complete_predictor=True,
        status="NO_OPTIMIZATION_CONSTRUCTED_DICTIONARY", costs=dict(committed_steps=0)))


def call_fit(cases, B, *, kind="joint_regression", panel_gene_ids=None, **extra):
    return fit_control(kind, cases, B_patient_ids=tuple(sorted({case.patient_id for case in B})),
        block_manifest=block_manifest(B), backbone_factory=backbone_factory, base_reference=BASE_REFERENCE,
        joint_config=joint_config(), panel_size=4, config=fit_config(), panel_gene_ids=panel_gene_ids, **extra)


class ControlCalibrationTests(unittest.TestCase):
    def test_config_rejects_nonfinite_or_ambiguous_budgets(self):
        config = fit_config()
        for changes in (dict(seconds=True), dict(seconds=math.inf), dict(seconds=0),
            dict(base_config=object()), dict(solver_config=object()), dict(basis_anchors=True),
            dict(basis_anchors=257), dict(base_fraction=0), dict(finalization_fraction=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(config, **changes)

    def test_numeric_adapter_is_owned_and_public_axis_is_control(self):
        direct = np.ones((2, 2)); branches = np.full((1, 1, 2, 2), 2.)
        target = np.array([[3., np.nan], [1., 4.]])
        observed = np.array([[True, False], [True, True]])
        case = ControlCalibrationCase("cal", "patient", direct, branches, np.ones((2, 1)),
            target, observed, ("canonical",), ("a", "b"), ("joint_regression",))
        self.assertFalse(hasattr(case, "reference_ids"))
        self.assertEqual(case.operator_ids, ("joint_regression",))
        direct[:] = 19; branches[:] = 21; target[0, 0] = 77; observed[:] = False
        numeric = case.numeric_adapter()
        self.assertIs(type(numeric), NumericCase)
        self.assertEqual(numeric.reference_ids, ("joint_regression",))
        self.assertEqual(numeric.metadata["numerical_axis_kind"], "CONTROL_OPERATOR_NOT_REFERENCE_PATIENT")
        self.assertEqual(numeric.direct[0, 0], 1.)
        self.assertEqual(numeric.counts[0, 0], 3.)
        # The denominator is TOTAL patient entries over the complete panel (3),
        # including other genes; the one-gene independent design has two rows.
        operator = build_gene_operators((numeric,), 0, scale_squared=2.)
        self.assertEqual(operator.patient_n_obs, (3,))
        self.assertAlmostEqual(operator.G[0, 0, 0, 0], 2 / 6)
        with self.assertRaises(ValueError):
            ControlCalibrationCase("bad", "p", np.ones((1, 1)), np.ones((1, 1, 1, 1)),
                np.ones((1, 1)), np.ones((1, 1)), np.ones((1, 1), dtype=bool),
                ("canonical",), ("g",), ("fixed_extra_read",))

    def test_K1_has_no_probe_and_binds_actual_own_image_ancestry(self):
        cases = make_cases(); dictionary = make_control(cases=cases)
        base = dictionary.base_model; versions = base._versions()
        with patch.object(base, "probe", side_effect=AssertionError("K1 must not probe")):
            basis = fit_control_basis(dictionary, [case.image for case in cases], anchors=1)
        self.assertEqual(basis.metadata["dictionary_identity"], dictionary.identity)
        self.assertEqual(basis.metadata["model_identity"], base.prediction_identity())
        self.assertEqual(basis.dimension, 3 * base.config.probe_width)
        self.assertEqual(basis.metadata["costs"]["probe_case_forwards"], 0)
        np.testing.assert_array_equal(basis.mean, np.zeros(basis.dimension))
        np.testing.assert_array_equal(basis.scale, np.ones(basis.dimension))
        np.testing.assert_array_equal(basis.anchors, np.zeros((1, basis.dimension)))
        mean = basis.mean; mean[:] = 9
        self.assertFalse(np.any(basis.mean))
        self.assertEqual(base._versions(), versions)
        self.assertIsNone(base._compiled_state)
        wrong = [make_batch("unfitted", "p1")] + [case.image for case in cases[1:]]
        with self.assertRaises(ValueError): fit_control_basis(dictionary, wrong, anchors=1)

    def test_full_z_basis_is_deterministic_under_input_order(self):
        cases = make_cases(); dictionary = make_control(cases=cases)
        first = fit_control_basis(dictionary, [case.image for case in cases], anchors=3)
        second = fit_control_basis(dictionary, [case.image for case in reversed(cases)], anchors=3)
        np.testing.assert_array_equal(first.mean, second.mean)
        np.testing.assert_array_equal(first.scale, second.scale)
        np.testing.assert_array_equal(first.anchors, second.anchors)
        self.assertEqual(first.metadata["selected_anchor_ids"], second.metadata["selected_anchor_ids"])
        self.assertEqual(first.metadata["costs"]["probe_case_forwards"], len(cases))
        self.assertEqual(first.dimension, dictionary.base_model.config.dimension)
        self.assertGreater(first.metadata["costs"]["standardization_coordinates"], 0)

    def test_raw_beta_deletions_preserve_complete_B_and_match_independent_replay(self):
        cases = tuple(sorted(make_cases(), key=lambda c: (c.patient_id, c.case_id)))
        dictionary = make_control(cases=cases); base = dictionary.base_model
        references = []; original = calibration.solve_joint
        def solve(moments, refs, **kwargs):
            references.append((moments.patient_ids, tuple(refs)))
            return original(moments, refs, **kwargs)
        with patch.object(calibration, "solve_joint", side_effect=solve):
            bank = compile_control_scenarios(dictionary, cases, block_manifest(cases))
        np.testing.assert_array_equal(bank.betas[0], dictionary.beta)
        self.assertEqual(bank.operator_ids, ("joint_regression",))
        self.assertEqual(bank.canonical_identity, dictionary.identity)
        self.assertEqual(bank.metadata["response"], "RAW_NATIVE_BETA_NO_SCALE_ASINH_PHI")
        self.assertTrue(all(a == b == dictionary.training_patient_ids for a, b in references))
        self.assertEqual(bank.metadata["costs"]["patient_deletion_compilations"], len(dictionary.training_patient_ids))
        row = bank.metadata["scenarios"][0]
        moments = calibration.compile_contrast_moments(base, cases, base.preprocessing,
            excluded_supports={key: tuple(value) for key, value in row["excluded_supports"].items()})
        independent = original(moments, dictionary.training_patient_ids, config=base.config)
        np.testing.assert_array_equal(bank.betas[1], independent.beta.numpy())
        copied = bank.payloads; copied[:] = 87
        self.assertFalse(np.all(bank.betas == 87))
        self.assertIsNone(base._compiled_state)

    def test_original_B_ancestry_and_manifest_checked_before_deletion(self):
        cases = make_cases(); dictionary = make_control(cases=cases)
        changed = cases[0].counts.clone(); index = torch.nonzero(cases[0].observed)[0]
        changed[index[0], index[1]] += 1
        bad = (NativeTrainingCase(cases[0].image, cases[0].gene_ids, changed, cases[0].observed),) + tuple(cases[1:])
        with patch.object(calibration, "compile_contrast_moments", side_effect=AssertionError("must reject first")):
            with self.assertRaises(ValueError): compile_control_scenarios(dictionary, bad, block_manifest(cases))
            with self.assertRaises(ValueError): compile_control_scenarios(dictionary, cases, {})

    def test_complete_regression_seals_all_C_H_before_any_target_alignment(self):
        cases, B, C = split_cases(); original_C = C[0]
        extra = NativeTrainingCase(make_batch("extra_C", "p3", n=original_C.image.n_supports, offset=.29),
            original_C.gene_ids, original_C.counts.clone(), original_C.observed.clone())
        cases = cases + (extra,); C = C + (extra,)
        dictionary = make_control(cases=B); predicted = set()
        original_forward, original_align = calibration.decompose_control_batch, calibration.align_case
        def forward(model, image, *args, **kwargs):
            predicted.add(image.case_id); return original_forward(model, image, *args, **kwargs)
        def align(case, *args, **kwargs):
            self.assertEqual(predicted, {c.case_id for c in C})
            return original_align(case, *args, **kwargs)
        with patch.object(calibration, "fit_control_dictionary", return_value=stub(dictionary)) as fitter, \
                patch.object(calibration, "decompose_control_batch", side_effect=forward), \
                patch.object(calibration, "align_case", side_effect=align):
            result = call_fit(cases, B)
        self.assertTrue(result.report["complete_predictor"], result.report)
        self.assertTrue(result.report["calibration"]["strict"])
        self.assertEqual(result.report["costs"]["C_case_forwards"], 2)
        self.assertEqual(result.report["costs"]["C_target_alignments"], 2)
        self.assertEqual({case.case_id for case in fitter.call_args.args[0]}, {case.case_id for case in B})
        self.assertEqual(result.model.provenance["F_patient_ids"], ["p1", "p2", "p3"])
        self.assertEqual(set(result.model.provenance), {"mode", "B_patient_ids", "C_patient_ids", "F_patient_ids",
            "B_case_ids", "C_case_ids", "F_case_ids", "panel_gene_ids", "panel_B_patient_ids", "calibration_receipt_id"})
        self.assertEqual(result.model.dictionary.identity, dictionary.identity)
        self.assertIsNone(result.model.dictionary.base_model._compiled_state)

    def test_unusable_C_completes_exact_direct_only_after_canonical_replay(self):
        cases, B, C = split_cases()
        replacement = NativeTrainingCase(C[0].image, C[0].gene_ids,
            torch.full_like(C[0].counts, float("nan")), torch.zeros_like(C[0].observed))
        cases = tuple(case for case in cases if case.case_id != C[0].case_id) + (replacement,)
        dictionary = make_control(cases=B)
        with patch.object(calibration, "fit_control_dictionary", return_value=stub(dictionary)), \
                patch.object(calibration, "fit_coefficients", side_effect=AssertionError("no usable C")):
            result = call_fit(cases, B)
        self.assertTrue(result.report["complete_predictor"], result.report)
        self.assertEqual(result.report["status"], "DIRECT_NO_CALIBRATION_MODE")
        self.assertEqual(result.report["costs"]["final_code_replays"], 1)
        self.assertFalse(np.any(result.model.coefficients))
        image = make_batch("direct_deploy", "new_patient", offset=.21)
        direct = result.model.dictionary.predict_parts(image)[0]
        np.testing.assert_array_equal(result.model.predict_mean(image).numpy(), direct)

    def test_gene_missing_from_all_C_has_exact_zero_coefficient(self):
        cases, B, C = split_cases(); dictionary = make_control(cases=B)
        missing_gene = dictionary.gene_ids[0]; source = C[0].gene_ids.index(missing_gene)
        counts, observed = C[0].counts.clone(), C[0].observed.clone()
        counts[:, source] = float("nan"); observed[:, source] = False
        replacement = NativeTrainingCase(C[0].image, C[0].gene_ids, counts, observed)
        cases = tuple(case for case in cases if case.case_id != C[0].case_id) + (replacement,)
        with patch.object(calibration, "fit_control_dictionary", return_value=stub(dictionary)):
            result = call_fit(cases, B)
        self.assertTrue(result.report["complete_predictor"], result.report)
        self.assertTrue(result.report["calibration"]["strict"])
        np.testing.assert_array_equal(result.model.coefficients[:, :, 0], np.zeros((1, 1)))

    def test_fixed_full_F_preserves_caller_panel_and_never_solves_or_certifies(self):
        cases, B, _ = split_cases(); panel = tuple(reversed(cases[0].gene_ids)); seen = []
        def fit(fitting, **kwargs):
            seen.extend(fitting)
            self.assertEqual(kwargs["kind"], "fixed_extra_read")
            return stub(make_control("fixed_extra_read", fitting))
        with patch.object(calibration, "fit_control_dictionary", side_effect=fit), \
                patch.object(calibration, "compile_contrast_moments", side_effect=AssertionError("fixed has no moments")), \
                patch.object(calibration, "solve_joint", side_effect=AssertionError("fixed has no solve")), \
                patch.object(calibration, "fit_coefficients", side_effect=AssertionError("fixed has no C search")), \
                patch.object(calibration, "repair_and_certify", side_effect=AssertionError("fixed has no certificate")):
            result = call_fit(cases, B, kind="fixed_extra_read", panel_gene_ids=panel)
        self.assertTrue(result.report["complete_predictor"], result.report)
        self.assertEqual({case.patient_id for case in seen}, {"p1", "p2", "p3"})
        self.assertTrue(all(case.gene_ids == panel for case in seen))
        self.assertEqual(result.model.provenance["mode"], "FULL_F_FIXED_EXTRA_READ")
        self.assertEqual(result.model.provenance["panel_gene_ids"], list(panel))
        self.assertEqual(result.model.provenance["panel_B_patient_ids"], ["p1", "p2"])
        self.assertEqual(result.model.provenance["C_case_ids"], [])
        self.assertEqual(result.model.dictionary.training_patient_ids, ("p1", "p2", "p3"))
        self.assertEqual(result.report["calibration"]["status"], "NOT_APPLICABLE_CALIBRATION")
        np.testing.assert_array_equal(result.model.coefficients, np.ones((1, 1, 4)))
        self.assertEqual(result.model.basis.K, 1)
        image = make_batch("fixed_deploy", "new_patient", offset=.23)
        full_branch = result.model.dictionary.predict_parts(image)[1][0]
        np.testing.assert_array_equal(result.model.predict_mean(image).numpy(), full_branch)

    def test_low_F_or_unsupported_common_panel_returns_before_fit(self):
        cases = make_cases()
        with patch.object(calibration, "fit_control_dictionary", side_effect=AssertionError("must reject before fit")):
            result = call_fit(cases, cases)
            self.assertEqual(result.report["status"], "UNSUPPORTED_LOW_PATIENT_MODE")
            self.assertIsNone(result.model)
            result = call_fit(cases, cases, kind="fixed_extra_read")
            self.assertEqual(result.report["status"], "UNSUPPORTED_COMMON_PANEL")
            unknown = ("missing_gene",) + tuple(cases[0].gene_ids[:3])
            result = call_fit(cases, cases, kind="fixed_extra_read", panel_gene_ids=unknown)
            self.assertEqual(result.report["status"], "UNSUPPORTED_COMMON_PANEL")
            self.assertFalse(result.report["complete_predictor"])

    def test_solver_interruption_or_canonical_mismatch_never_completes_zero(self):
        cases, B, _ = split_cases(); dictionary = make_control(cases=B)
        with patch.object(calibration, "fit_control_dictionary", return_value=stub(dictionary)), \
                patch.object(calibration, "fit_coefficients", side_effect=TimeoutError("finite search interrupted")):
            result = call_fit(cases, B)
        self.assertFalse(result.report["complete_predictor"])
        self.assertIsNone(result.model)
        self.assertEqual(result.report["stopped_stage"], "C_operator_coefficient_fit")
        pending = SimpleNamespace(coefficients=np.zeros((1, 1, 4)), report=dict(finite_search_completed=False))
        with patch.object(calibration, "fit_control_dictionary", return_value=stub(dictionary)), \
                patch.object(calibration, "fit_coefficients", return_value=pending), \
                patch.object(calibration, "repair_and_certify", side_effect=AssertionError("pending search cannot certify")):
            result = call_fit(cases, B)
        self.assertFalse(result.report["complete_predictor"])
        self.assertEqual(result.report["calibration"]["status"], "INCOMPLETE_COEFFICIENT_SEARCH")
        original = calibration.compile_control_dictionary; calls = []
        def replay(*args, **kwargs):
            calls.append(1)
            value = original(*args, **kwargs)
            if len(calls) == 2: value._identity = "0" * 64
            return value
        with patch.object(calibration, "fit_control_dictionary", return_value=stub(dictionary)), \
                patch.object(calibration, "compile_control_dictionary", side_effect=replay):
            result = call_fit(cases, B)
        self.assertFalse(result.report["complete_predictor"])
        self.assertIsNone(result.model)
        self.assertEqual(result.report["stopped_stage"], "canonical_dictionary_identity_replay")

    def test_partial_export_is_failed_and_unloadable(self):
        cases, B, _ = split_cases(); dictionary = make_control(cases=B)
        def fail_export(model, directory, **kwargs):
            Path(directory).mkdir()
            (Path(directory) / "partial.txt").write_text("incomplete", encoding="utf-8")
            raise OSError("injected partial write")
        with tempfile.TemporaryDirectory(prefix="control_export_failure_") as temporary:
            destination = Path(temporary) / "predictor"
            with patch.object(calibration, "fit_control_dictionary", return_value=stub(dictionary)), \
                    patch("virtualst.native_joint_controls_v001.persistence.save_h_only", side_effect=fail_export):
                result = call_fit(cases, B, export_directory=destination)
            self.assertFalse(result.report["complete_predictor"])
            self.assertIsNone(result.model)
            self.assertEqual(result.report["export"], "FAILED_UNLOADABLE")
            from virtualst.native_joint_controls_v001.persistence import load_h_only
            with patch("virtualst.native_joint_controls_v001.persistence.NativeImageEncoder",
                    side_effect=AssertionError("failed state must reject before factory")):
                with self.assertRaises(ValueError): load_h_only(destination, backbone_factory=backbone_factory)


if __name__ == "__main__":
    unittest.main()
