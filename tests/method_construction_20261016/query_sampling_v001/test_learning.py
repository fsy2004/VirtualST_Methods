"""Small complete finite laws; no real numerical inputs or scientific fits."""
import dataclasses
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import (
    compile_finite_design, compile_geometry,
)
from virtualst.method_construction_20261016.query_sampling_v001.learning import (
    AUXILIARY_CENSUS_POLICY, CENTERING_POLICY, DIRECT_CENSUS_POLICY,
    DIRECT_SCALING_POLICY, NORMAL_RESIDUAL_TOL, DirectTrainingROI, InputAncestry,
    TrainingROI, design_objective_and_gradient, fit_direct_conditional_ridge,
    fit_supervised_helper, load_direct_conditional_ridge, load_helper,
)


SQUARE = ((0, 0), (1, 0), (0, 1), (1, 1))
RECTANGLE = SQUARE + ((2, 0), (2, 1))
WORK = Path(__file__).resolve().parents[3] / "work/method_construction_20261016/query_sampling_v001/learning"


def temporary_directory():
    WORK.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=WORK)


def geometry(points=SQUARE, source="A", roi="a1"):
    return compile_geometry(tuple(f"{x}x{y}" for x, y in points), np.array(points, dtype=np.int64),
                            query_id=roi, source_group=source, geometry_input_id=f"geometry:{roi}")


def training(source="A", roi="a1", points=SQUARE, X=None, full_t=None,
             feature_names=None, input_ancestry=None, **extra):
    design = geometry(points, source, roi)
    n = design.n_edges
    X = np.column_stack((np.arange(n), np.arange(n) ** 2)) if X is None else np.asarray(X, float)
    full_t = 3 + np.arange(n) ** 2 + np.sin(np.arange(n)) if full_t is None else full_t
    names = tuple(f"x{i}" for i in range(X.shape[1])) if feature_names is None else feature_names
    ancestry = (InputAncestry(f"H:{roi}", source),
                InputAncestry(f"truth:{roi}", source, modality="training_truth"))
    args = dict(source_group=source, roi_id=roi, design=design, X=X, full_t=full_t,
                feature_names=names, feature_identity="fixed-H-descriptor-v1",
                input_ancestry=ancestry if input_ancestry is None else input_ancestry)
    args.update(extra)
    return TrainingROI(**args)


def fit(rois, mode="rb", **extra):
    args = dict(allowed_fit_sources=("A", "B"), held_sources=("E",), mode=mode,
                evidence_kind="constructed")
    args.update(extra)
    return fit_supervised_helper(rois, **args)


def independent_system(rois, mode, roi_weights):
    """Use persisted raw sampling weights, not the implementation's contrast helper."""
    matrices, targets = [], []
    for roi, weight in zip(rois, roi_weights):
        raw = roi.design.rb_weights if mode == "rb" else roi.design.srs_weights
        contrasts = raw - np.ones((len(raw), 1)) / roi.design.n_edges
        Xc = roi.X - np.mean(roi.X, axis=0)
        scale = np.sqrt(weight * roi.design.probabilities)[:, None]
        matrices.append(scale * (contrasts @ Xc))
        targets.append(scale[:, 0] * (contrasts @ roi.full_t))
    return np.vstack(matrices), np.concatenate(targets)


def nonuniform_geometry(roi="a1", source="A"):
    base = geometry(source=source, roi=roi)
    return compile_finite_design(base, ((0,), (1,), (2,), (3,), (0, 1, 2, 3)),
                                 np.array([.1, .1, .1, .1, .6]), rule="constructed-singletons-or-census")


def census_geometry(roi="a1", source="A"):
    base = geometry(source=source, roi=roi)
    return compile_finite_design(base, base.draws, base.probabilities,
        rule="constructed-pad-to-all-active-vertices",
        observed_endpoint_sets=tuple(base.support_ids for _ in range(base.n_designs)))


def census_mask(design):
    active = {v for edge in design.edge_ids for v in edge}
    return np.array([active <= set(S) for S in design.endpoint_sets])


def direct_roi(source="A", roi="a1", H=0., target=3., design=None):
    base = training(source, roi)
    design = base.design if design is None else design
    n = design.n_designs
    Z = np.column_stack((np.ones(n), np.full(n, H), np.arange(n), np.full(n, 7.), np.zeros(n)))
    return DirectTrainingROI(source_group=source, roi_id=roi, design=design, Z=Z,
        target_T=target, state_probabilities=design.probabilities,
        feature_names=("intercept", "H", "observed_summary", "constant", "zero"),
        feature_identity="fixed-direct-descriptor-v1", input_ancestry=base.input_ancestry)


def fit_direct(rois, **extra):
    args = dict(allowed_fit_sources=("A", "B"), held_sources=("E",), evidence_kind="constructed")
    args.update(extra)
    return fit_direct_conditional_ridge(rois, **args)


class AuxiliaryLearningTests(unittest.TestCase):
    def test_exact_design_objective_gradient_and_augmented_solution(self):
        rois = (training("A", "a1"), training("A", "a2", RECTANGLE),
                training("B", "b1", full_t=[4, 19, 2, 11]))
        for mode in ("rb", "srs"):
            with self.subTest(mode=mode):
                A, target = independent_system(rois, mode, (.25, .25, .5))
                expected = np.linalg.solve(A.T @ A + np.eye(2), A.T @ target)
                model = fit(rois, mode)
                np.testing.assert_allclose(model.coefficients, expected, atol=3e-14, rtol=3e-14)
                augmented = np.vstack((A, np.eye(2)))
                augmented_target = np.r_[target, [0, 0]]
                np.testing.assert_allclose(model.coefficients,
                    np.linalg.lstsq(augmented, augmented_target, rcond=1e-12)[0], atol=3e-14)
                theta = np.array([.7, -.4])
                objective, gradient = design_objective_and_gradient(theta, rois,
                    allowed_fit_sources=("A", "B"), held_sources=("E",), mode=mode)
                error = A @ theta - target
                self.assertAlmostEqual(objective, float(error @ error + theta @ theta), places=12)
                numerical = []
                for k in range(2):
                    delta = np.zeros(2); delta[k] = 1e-5
                    values = [design_objective_and_gradient(theta + sign * delta, rois,
                        allowed_fit_sources=("A", "B"), held_sources=("E",), mode=mode)[0]
                        for sign in (1, -1)]
                    numerical.append((values[0] - values[1]) / 2e-5)
                np.testing.assert_allclose(gradient, numerical, atol=2e-9, rtol=2e-9)
                _, optimum_gradient = design_objective_and_gradient(model.coefficients, rois,
                    allowed_fit_sources=("A", "B"), held_sources=("E",), mode=mode)
                np.testing.assert_allclose(optimum_gradient, 0, atol=3e-12)
                self.assertLess(model.cost.relative_normal_residual, 1e-13)
                self.assertEqual(model.cost.fitting_objects, 1)
                self.assertEqual(model.cost.closed_solves, 1)
                self.assertEqual(model.cost.scientific_fitting_objects, 0)
                self.assertEqual(model.cost.scientific_closed_solves, 0)
                self.assertEqual(model.cost.optimizer_updates, 0)
                self.assertEqual(model.cost.augmented_rank, 2)
                self.assertEqual(model.training_design, mode)

    def test_source_equal_roi_uniform_differs_from_spot_and_roi_weights(self):
        rois = (training("A", "a1"), training("A", "a2", RECTANGLE),
                training("B", "b1", full_t=[19, 3, 9, 1]))
        model = fit(rois)
        self.assertEqual(tuple(r.risk_weight for r in model.fitting_records), (.25, .25, .5))
        for incorrect in ((1/3, 1/3, 1/3), tuple(r.design.n_edges / 15 for r in rois)):
            A, target = independent_system(rois, "rb", incorrect)
            wrong = np.linalg.solve(A.T @ A + np.eye(2), A.T @ target)
            self.assertGreater(np.linalg.norm(model.coefficients - wrong), .01)

    def test_rb_and_srs_fit_own_distinct_risk(self):
        roi = training(X=[[0, 0], [3, 1], [5, 4], [10, -2]], full_t=[3, 17, 9, 2])
        rb, srs = fit([roi], "rb"), fit([roi], "srs")
        self.assertGreater(np.linalg.norm(rb.coefficients - srs.coefficients), .01)
        for model in (rb, srs):
            own = design_objective_and_gradient(model.coefficients, [roi],
                allowed_fit_sources=("A",), held_sources=(), mode=model.mode)[0]
            other = srs if model is rb else rb
            wrong = design_objective_and_gradient(other.coefficients, [roi],
                allowed_fit_sources=("A",), held_sources=(), mode=model.mode)[0]
            self.assertLess(own, wrong)

    def test_centered_signed_prediction_and_constant_column_penalty(self):
        X = np.column_stack((np.ones(4), [0, 1, 2, 4], [0, 2, 4, 8], np.zeros(4)))
        roi = training(X=X, feature_names=("intercept", "x", "twox", "zero"))
        model = fit([roi])
        self.assertEqual(model.centering_policy, CENTERING_POLICY)
        np.testing.assert_allclose(model.coefficients[[0, 3]], 0, atol=1e-14)
        self.assertEqual(model.penalty, 1.)
        self.assertEqual(model.cost.augmented_rank, 4)
        prediction = model.predict(X, feature_names=roi.feature_names,
                                   feature_identity=roi.feature_identity)
        self.assertAlmostEqual(float(prediction.mean()), 0, places=14)
        self.assertTrue(np.any(prediction < 0))
        shifted = X + [900, -10, 85, 55]
        np.testing.assert_allclose(model.predict(shifted, feature_names=roi.feature_names,
            feature_identity=roi.feature_identity), prediction, atol=1e-14)
        shifted_roi = dataclasses.replace(roi, X=shifted)
        np.testing.assert_allclose(fit([shifted_roi]).coefficients, model.coefficients, atol=1e-14)
        self.assertFalse(prediction.flags.writeable)
        for immutable in (prediction, model.coefficients, roi.X, roi.full_t):
            with self.assertRaises(ValueError):
                immutable.setflags(write=True)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            model.penalty = 0

    def test_census_null_risk_and_no_added_intercept(self):
        for points in (((0, 0), (1, 0)), ((0, 0), (1, 0), (2, 0))):
            roi = training(points=points)
            for mode in ("rb", "srs"):
                model = fit([roi], mode)
                np.testing.assert_array_equal(model.coefficients, [0, 0])
                self.assertEqual(model.cost.objective, 0)
                self.assertEqual(len(model.coefficients), roi.X.shape[1])
                objective, gradient = design_objective_and_gradient([2, -3], [roi],
                    allowed_fit_sources=("A",), held_sources=(), mode=mode)
                self.assertEqual(objective, 13.)
                np.testing.assert_array_equal(gradient, [4, -6])

    def test_training_source_roles_and_input_ancestry(self):
        roi = training()
        for extra in (dict(allowed_fit_sources=("B",)), dict(held_sources=("A",)),
                      dict(allowed_fit_sources=()), dict(mode="bad")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                fit([roi], **extra)
        with self.assertRaises(ValueError):
            fit([roi, roi])
        for role in ("evaluation", "held", "deployment"):
            with self.assertRaises(ValueError):
                dataclasses.replace(roi, role=role)
            with self.assertRaises(ValueError):
                InputAncestry("rna", "A", role=role, modality="training_truth")
        for ancestry in ((InputAncestry("H", "A"),),
                         (InputAncestry("H", "E"), InputAncestry("truth", "A", modality="training_truth")),
                         ("untyped-H", "untyped-truth")):
            with self.assertRaises(ValueError):
                dataclasses.replace(roi, input_ancestry=ancestry)
        with self.assertRaises(ValueError):
            dataclasses.replace(roi, source_group="E")
        with self.assertRaises(ValueError):
            dataclasses.replace(roi, roi_id="unmatched")
        shared = (InputAncestry("shared-H-A", "A"),
                  InputAncestry("shared-truth-A", "A", modality="training_truth"))
        model = fit([training(input_ancestry=shared), training(roi="a2", input_ancestry=shared)])
        self.assertEqual(model.input_ancestry, shared)
        conflict = (InputAncestry("shared-H-A", "A", modality="training_truth"),
                    InputAncestry("different-H-A", "A"))
        with self.assertRaises(ValueError):
            fit([training(input_ancestry=shared), training(roi="a2", input_ancestry=conflict)])

    def test_shapes_schema_empty_and_nonfinite_rejection(self):
        roi = training()
        for extra in (dict(X=np.ones((3, 2))), dict(full_t=[1, 2]),
                      dict(X=np.ones((4, 0))), dict(X=np.full((4, 2), np.nan)),
                      dict(full_t=[1, 2, np.inf, 4]), dict(feature_names=("x", "x")),
                      dict(X=roi.X.astype(complex) + 1j), dict(full_t=roi.full_t.astype(complex) + 1j)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                dataclasses.replace(roi, **extra)
        with self.assertRaises(ValueError):
            training(points=((0, 0), (2, 2)))
        other = training(roi="a2", feature_identity="different")
        with self.assertRaises(ValueError):
            fit([roi, other])
        model = fit([roi])
        for X, names, identity in ((roi.X, ("x1", "x0"), roi.feature_identity),
                                   (roi.X, roi.feature_names, "changed"),
                                   (np.zeros((0, 2)), roi.feature_names, roi.feature_identity),
                                   (np.zeros((4, 1)), roi.feature_names, roi.feature_identity)):
            with self.assertRaises(ValueError):
                model.predict(X, feature_names=names, feature_identity=identity)

    def test_no_pickle_roundtrip_and_metadata_npz_tamper(self):
        roi, model = training(), fit([training()])
        with temporary_directory() as tmp:
            folder = Path(tmp) / "model"
            manifest = model.save(folder)
            loaded = load_helper(manifest)
            self.assertEqual(loaded.identity, model.identity)
            np.testing.assert_array_equal(loaded.coefficients, model.coefficients)
            np.testing.assert_array_equal(loaded.predict(roi.X, feature_names=roi.feature_names,
                feature_identity=roi.feature_identity), model.predict(roi.X, feature_names=roi.feature_names,
                feature_identity=roi.feature_identity))
            with self.assertRaises(FileExistsError):
                model.save(folder)
            original = manifest.read_bytes()
            metadata = json.loads(original)
            for field, value in (("feature_identity", "changed"), ("mode", "srs"),
                                 ("centering_policy", "none"), ("penalty", 0),
                                 ("solve_relative_tolerance", 1e-4), ("census_policy", "none")):
                changed = dict(metadata); changed[field] = value
                manifest.write_text(json.dumps(changed), encoding="utf-8")
                with self.subTest(field=field), self.assertRaises(ValueError):
                    load_helper(folder)
            manifest.write_bytes(original)
            arrays = folder / "coefficients.npz"
            original_arrays = arrays.read_bytes()
            np.savez(arrays, coefficients=model.coefficients + 1)
            with self.assertRaises(ValueError):
                load_helper(folder)
            # Even a refreshed archive checksum cannot conceal content mutation.
            metadata["arrays_sha256"] = hashlib.sha256(arrays.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_helper(folder)
            arrays.write_bytes(original_arrays); manifest.write_bytes(original)
            self.assertEqual(load_helper(folder).identity, model.identity)

    def test_nonuniform_variable_size_design_uses_probability_weights(self):
        roi = dataclasses.replace(training(), design=nonuniform_geometry())
        for mode in ("rb", "ordinary"):
            model = fit([roi], mode)
            raw = roi.design.rb_weights if mode == "rb" else roi.design.ordinary_weights
            contrast = raw - roi.design.uniform_weights
            centered = roi.X - roi.X.mean(axis=0)
            A = np.sqrt(roi.design.probabilities)[:, None] * (contrast @ centered)
            target = np.sqrt(roi.design.probabilities) * (contrast @ roi.full_t)
            expected = np.linalg.solve(A.T @ A + np.eye(2), A.T @ target)
            np.testing.assert_allclose(model.coefficients, expected, atol=2e-14)
            uniform_A = contrast @ centered / np.sqrt(len(raw))
            uniform_target = contrast @ roi.full_t / np.sqrt(len(raw))
            wrong = np.linalg.solve(uniform_A.T @ uniform_A + np.eye(2), uniform_A.T @ uniform_target)
            self.assertGreater(np.linalg.norm(wrong - model.coefficients), .01)
            self.assertEqual(model.mode, mode)
            self.assertEqual(model.geometry_fingerprints, (roi.design.fingerprint,))

    def test_whole_design_census_zeroes_effective_ordinary_risk_without_reweighting(self):
        noncensus = training(roi="a1")
        known = dataclasses.replace(training(roi="a2", full_t=[900, 4, 20, 100]),
                                    design=census_geometry("a2"))
        # Raw ordinary geometry remains nonzero; the deployed known-T wrapper
        # determines the auxiliary training loss, not this history variance.
        self.assertGreater(np.linalg.norm(known.design.covariance("ordinary")), .1)
        for mode in ("rb", "ordinary", "srs"):
            model = fit([noncensus, known], mode)
            A, target = independent_system([noncensus], mode, [.5])
            expected = np.linalg.solve(A.T @ A + np.eye(2), A.T @ target)
            np.testing.assert_allclose(model.coefficients, expected, atol=1e-14)
            self.assertEqual(tuple(r.risk_weight for r in model.fitting_records), (.5, .5))
            self.assertEqual(tuple(r.n_census_states for r in model.fitting_records), (2, 6))
            self.assertEqual(model.census_policy, AUXILIARY_CENSUS_POLICY)
            all_known = fit([known], mode)
            np.testing.assert_array_equal(all_known.coefficients, [0, 0])
            self.assertEqual(all_known.cost.n_design_rows, 6)
            self.assertEqual(all_known.cost.objective, 0)
            self.assertGreater(np.linalg.norm(model.coefficients - fit([noncensus], mode).coefficients), .01)

    def test_wrong_auxiliary_closed_solve_and_invalid_persisted_diagnostics_are_rejected(self):
        def wrong(A, target, rcond):
            return np.zeros(A.shape[1]), np.array([]), A.shape[1], np.ones(A.shape[1])
        with mock.patch("numpy.linalg.lstsq", side_effect=wrong):
            with self.assertRaisesRegex(ValueError, "residual tolerance"):
                fit([training()])
        model = fit([training()])
        self.assertEqual(model.solve_relative_tolerance, NORMAL_RESIDUAL_TOL)
        with self.assertRaisesRegex(ValueError, "residual tolerance"):
            dataclasses.replace(model, cost=dataclasses.replace(model.cost, relative_normal_residual=1e-4))


class DirectConditionalLearningTests(unittest.TestCase):
    def test_weighted_fit_only_standardizer_and_exact_ridge_solution(self):
        rois = (direct_roi("A", "a1", H=0, target=3), direct_roi("A", "a2", H=10, target=11),
                direct_roi("B", "b1", H=20, target=25, design=nonuniform_geometry("b1", "B")))
        model = fit_direct(rois)
        Z = np.vstack([r.Z for r in rois])
        weights = np.r_[.25 * rois[0].state_probabilities, .25 * rois[1].state_probabilities,
                        .5 * rois[2].state_probabilities]
        targets = np.r_[np.full(6, 3), np.full(6, 11), np.full(5, 25)]
        centers = weights @ Z
        centers[0] = 0
        scales = np.sqrt(weights @ ((Z - centers) ** 2))
        scales[[0, 3, 4]] = 1
        centers[3], centers[4] = 7, 0
        np.testing.assert_allclose(model.centers, centers, atol=1e-14)
        np.testing.assert_allclose(model.scales, scales, atol=1e-14)
        standardized = (Z - centers) / scales
        effective_weights = weights * ~np.concatenate([census_mask(r.design) for r in rois])
        A = np.sqrt(effective_weights)[:, None] * standardized
        target = np.sqrt(effective_weights) * targets
        regularizer = np.diag([0, 1, 1, 1, 1])
        expected = np.linalg.solve(A.T @ A + regularizer, A.T @ target)
        np.testing.assert_allclose(model.coefficients, expected, atol=2e-13)
        augmented = np.vstack((A, regularizer))
        np.testing.assert_allclose(model.coefficients, np.linalg.lstsq(
            augmented, np.r_[target, np.zeros(5)], rcond=1e-12)[0], atol=2e-13)
        prediction = standardized @ model.coefficients
        expected_loss = float(effective_weights @ ((prediction - targets) ** 2) + np.sum(model.coefficients[1:] ** 2))
        self.assertAlmostEqual(model.cost.objective, expected_loss, places=11)
        gradient = 2 * (A.T @ (A @ model.coefficients - target) + regularizer @ model.coefficients)
        np.testing.assert_allclose(gradient, 0, atol=2e-13)
        np.testing.assert_allclose(model.predict_features(Z, feature_names=model.feature_names,
            feature_identity=model.feature_identity), prediction, atol=1e-13)
        np.testing.assert_allclose(model.predict_features(Z[:1], feature_names=model.feature_names,
            feature_identity=model.feature_identity), prediction[:1], atol=1e-13)
        self.assertEqual(model.scaling_policy, DIRECT_SCALING_POLICY)
        self.assertEqual(model.cost.fitting_components, 2)
        self.assertEqual(model.cost.learned_transform_components, 1)
        self.assertEqual(model.cost.closed_solves, 1)
        self.assertEqual(model.cost.scientific_fitting_objects, 0)
        self.assertEqual(model.cost.scientific_closed_solves, 0)
        self.assertEqual(model.cost.augmented_rank, 5)
        np.testing.assert_allclose(model.coefficients[3:], 0, atol=1e-14)
        self.assertEqual(tuple(r.risk_weight for r in model.fitting_records), (.25, .25, .5))
        # A state-row average would give the nonuniform last ROI the wrong scale.
        self.assertGreater(abs(model.centers[1] - Z[:, 1].mean()), .1)

    def test_direct_census_loss_original_weights_and_all_row_scaler(self):
        rois = (direct_roi("A", "a1", H=0, target=3),
                direct_roi("A", "a2", H=40, target=900, design=census_geometry("a2")),
                direct_roi("B", "b1", H=20, target=17))
        model = fit_direct(rois)
        weights = np.r_[.25 * rois[0].state_probabilities, .25 * rois[1].state_probabilities,
                        .5 * rois[2].state_probabilities]
        effective = weights * ~np.concatenate([census_mask(r.design) for r in rois])
        Z = np.vstack([r.Z for r in rois])
        target = np.repeat([3, 900, 17], 6)
        standardized = (Z - model.centers) / model.scales
        regularizer = np.diag([0, 1, 1, 1, 1])
        gram = standardized.T @ (effective[:, None] * standardized)
        rhs = standardized.T @ (effective * target)
        expected = np.linalg.solve(gram + regularizer, rhs)
        np.testing.assert_allclose(model.coefficients, expected, atol=1e-13)
        renormalized = np.linalg.solve(gram / effective.sum() + regularizer, rhs / effective.sum())
        self.assertGreater(np.linalg.norm(renormalized - model.coefficients), .01)
        self.assertAlmostEqual(float(model.centers[1]), 20, places=13)
        self.assertEqual(tuple(r.risk_weight for r in model.fitting_records), (.25, .25, .5))
        self.assertEqual(tuple(r.n_census_states for r in model.fitting_records), (2, 6, 2))
        self.assertEqual(model.cost.n_design_rows, 18)
        self.assertEqual(model.cost.augmented_rows, 23)
        self.assertEqual(model.census_policy, DIRECT_CENSUS_POLICY)
        # No state contributes loss, but every row still fits the scaler.
        known = (direct_roi("A", "a1", H=4, target=19, design=census_geometry()),
                 direct_roi("B", "b1", H=20, target=999, design=census_geometry("b1", "B")))
        all_known = fit_direct(known)
        np.testing.assert_array_equal(all_known.coefficients, np.zeros(5))
        self.assertAlmostEqual(float(all_known.centers[1]), 12, places=13)
        self.assertEqual(all_known.cost.augmented_rank, 4)
        self.assertEqual(all_known.cost.n_design_rows, 12)
        self.assertEqual(all_known.cost.objective, 0)
        self.assertEqual(all_known.cost.relative_normal_residual, 0)
        with temporary_directory() as tmp:
            loaded = load_direct_conditional_ridge(all_known.save(Path(tmp) / "all-census"))
            self.assertEqual(loaded.identity, all_known.identity)
            self.assertEqual(loaded.census_policy, DIRECT_CENSUS_POLICY)
            np.testing.assert_array_equal(loaded.coefficients, np.zeros(5))

    def test_wrong_direct_closed_solve_is_rejected_by_normal_residual(self):
        def wrong(A, target, rcond):
            return np.zeros(A.shape[1]), np.array([]), A.shape[1], np.ones(A.shape[1])
        with mock.patch("numpy.linalg.lstsq", side_effect=wrong):
            with self.assertRaisesRegex(ValueError, "residual tolerance"):
                fit_direct([direct_roi()])

    def test_constant_target_unpenalized_intercept_and_prediction_frozen_scaler(self):
        roi = direct_roi(H=12, target=19)
        model = fit_direct([roi])
        np.testing.assert_allclose(model.coefficients, [19, 0, 0, 0, 0], atol=1e-13)
        query = roi.Z[[0]].copy(); query[0, 1:3] = [999, -1000]
        np.testing.assert_allclose(model.predict_features(query, feature_names=roi.feature_names,
            feature_identity=roi.feature_identity), [19], atol=1e-11)
        np.testing.assert_array_equal(model.centers, [0, 12, 2.5, 7, 0])
        for values in (model.coefficients, model.centers, model.scales, roi.Z, roi.state_probabilities):
            with self.assertRaises(ValueError):
                values.setflags(write=True)
        intercept_only = dataclasses.replace(roi, Z=roi.Z[:, :1], feature_names=("intercept",))
        np.testing.assert_allclose(fit_direct([intercept_only]).coefficients, [19], atol=1e-13)

    def test_direct_input_shape_probability_roles_and_source_contracts(self):
        roi = direct_roi()
        mutations = (dict(role="evaluation"), dict(Z=roi.Z[:-1]), dict(Z=np.zeros_like(roi.Z)),
                     dict(Z=np.full_like(roi.Z, np.nan)), dict(feature_names=("intercept",)),
                     dict(Z=roi.Z.astype(complex) + 1j), dict(target_T=3+1j),
                     dict(feature_names=("free_bias", "H", "observed_summary", "constant", "zero")),
                     dict(state_probabilities=np.full(6, .2)), dict(target_T=[1, 2]),
                     dict(source_group="E"), dict(roi_id="changed"), dict(input_ancestry=()))
        for mutation in mutations:
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                dataclasses.replace(roi, **mutation)
        with self.assertRaises(ValueError):
            fit_direct([roi], held_sources=("A",))
        with self.assertRaises(ValueError):
            fit_direct([roi, roi])
        with self.assertRaises(ValueError):
            fit_direct([roi, dataclasses.replace(direct_roi(roi="a2"), feature_identity="changed")])
        with self.assertRaises(ValueError):
            fit_direct([training()])
        with self.assertRaises(ValueError):
            fit([roi])
        model = fit_direct([roi])
        for Z, names, identity in ((roi.Z, roi.feature_names, "changed"),
                                  (roi.Z[:, :-1], roi.feature_names, roi.feature_identity),
                                  (np.zeros_like(roi.Z), roi.feature_names, roi.feature_identity)):
            with self.assertRaises(ValueError):
                model.predict_features(Z, feature_names=names, feature_identity=identity)

    def test_direct_no_pickle_roundtrip_and_scaler_tamper(self):
        roi = direct_roi()
        model = fit_direct([roi])
        with temporary_directory() as tmp:
            folder = Path(tmp) / "direct"
            manifest = model.save(folder)
            loaded = load_direct_conditional_ridge(manifest)
            self.assertEqual(loaded.identity, model.identity)
            for key in ("coefficients", "centers", "scales"):
                np.testing.assert_array_equal(getattr(model, key), getattr(loaded, key))
            np.testing.assert_array_equal(model.predict_features(roi.Z, feature_names=roi.feature_names,
                feature_identity=roi.feature_identity), loaded.predict_features(roi.Z,
                feature_names=roi.feature_names, feature_identity=roi.feature_identity))
            original = manifest.read_bytes()
            metadata = json.loads(original)
            changed = dict(metadata); changed["scaling_policy"] = "target-refit"
            manifest.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_direct_conditional_ridge(folder)
            manifest.write_bytes(original)
            arrays = folder / "direct_arrays.npz"
            np.savez(arrays, coefficients=model.coefficients, centers=model.centers + 1,
                     scales=model.scales)
            metadata["arrays_sha256"] = hashlib.sha256(arrays.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_direct_conditional_ridge(folder)


if __name__ == "__main__":
    unittest.main()
