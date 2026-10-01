"""Toy in-memory correctness only; no data readers or real scientific fits."""
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.optimize import lsq_linear as independent_bvls
from src import m1_bounded_partition_learner as m

FIT_INVOCATIONS = 0


def counted_fit(prep, arm, alpha, penalty):
    global FIT_INVOCATIONS
    FIT_INVOCATIONS += 1
    return m.fit_arm(prep, arm, alpha, penalty)


def toy_image(patient, index=0, operator=True):
    n = 25
    x = np.zeros((n, 768))
    t = np.arange(n)[:, None]+.17*index
    x[:, :6] = np.sin(t*(np.arange(6)+1)*.29)+.2*np.cos(t*(np.arange(6)+2)*.17)
    tumor = np.arange(n) < 17
    stroma = (np.arange(n) >= 17) & (np.arange(n) < 23)
    depth = np.full(n, np.nan); depth[:17] = np.linspace(0, 1, 17)
    present = np.ones(n, bool); present[-1] = False
    a = np.zeros(n); a[:17] = (depth[:17]-.5)/np.sum((depth[:17]-.5)**2)
    return m.ImagePatient(patient, x, depth, tumor, tumor, stroma, present, a if operator else None)


def toy_fold(endpoint=None):
    images = {p: toy_image(p, i) for i, p in enumerate(("J", "K", "L", "M"))}
    truths = {}
    for i, (p, image) in enumerate(images.items()):
        y = .025+.007*np.sin(np.arange(25)*.35+i*.2)
        if endpoint is not None: y[:] = endpoint
        y[~image.count_present] = np.nan
        truths[p] = m.FitTruth(p, y, image.count_present, image.operator, True)
    return images, truths


class PartitionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.truths = toy_fold()
        cls.prep = m.prepare_fold(cls.images, cls.truths)
        cls.held = toy_image("HELD", 5)
        cls.models = {}
        for arm in m.ARMS:
            configs = ((.75, .01), (1.5, 1.)) if arm == "CE16_NATIVE_ONLY" else ((.75, .001), (1.5, .1))
            for alpha, penalty in configs:
                cls.models[(arm, alpha)] = counted_fit(cls.prep, arm, alpha, penalty)

    def test_all_seven_arms_two_configs_fresh_acceptance(self):
        self.assertEqual(len(self.models), 14)
        for model in self.models.values():
            self.assertTrue(model.accepted, model.diagnostics)
            self.assertEqual(model.status, "CONVERGED")
            self.assertEqual(model.counters["model_fit_invocations"], 1)
            self.assertTrue(np.isfinite(model.diagnostics["objective"]))

    def test_lawful_full_native_fields_and_unrestricted_raw(self):
        for (arm, _), model in self.models.items():
            packet = m.predict_arm(model, self.held)
            self.assertEqual(packet["diagnostics"]["status"], "VALIDATED")
            if arm == "DIRECT_PARTITION_REPORT":
                self.assertIsNone(packet["field"])
                value = packet["direct_fraction_report"]
                self.assertLessEqual(value, self.held.operator.clip(0).sum())
                self.assertGreaterEqual(value, self.held.operator.clip(max=0).sum())
            else:
                self.assertEqual(packet["field"].shape, (25,))
                self.assertTrue(np.isfinite(packet["field"]).all())
                self.assertTrue(((packet["field"] >= 0) & (packet["field"] <= 1)).all())
                if arm.startswith("UNRESTRICTED"):
                    np.testing.assert_array_equal(packet["field"], np.clip(packet["raw_field"], 0, 1))
                else:
                    self.assertIsNone(packet["raw_field"])

    def test_independent_augmented_identity(self):
        global FIT_INVOCATIONS
        model = self.models[("BOX_NATIVE_REPORT", .75)]
        rows, rhs = [], []
        for p in sorted(self.images):
            image, truth = self.images[p], self.truths[p]
            z = np.clip(self.prep.basis.transform(self.prep.mapping.transform(image)[2])[:, 1:], -6, 6)
            logits = -((z[:, None]-self.prep.centers)**2).sum(2)/(2*.75**2*self.prep.H*76)
            weights = np.exp(logits-logits.max(1, keepdims=True)); phi = weights/weights.sum(1, keepdims=True)
            valid = truth.valid_native
            rows.append(phi[valid]/(self.prep.sigma*np.sqrt(4*valid.sum())))
            rhs.append(truth.fraction[valid]/(self.prep.sigma*np.sqrt(4*valid.sum())))
            support = image.anchored_tumor & image.count_present
            factor = self.prep.sigma*np.linalg.norm(image.operator)*np.sqrt(4)
            rows.append((image.operator[support] @ phi[support])[None]/factor)
            rhs.append(np.array([image.operator[support] @ truth.fraction[support]])/factor)
        factor = np.sqrt(.001/16)/self.prep.sigma
        rows.append(factor*np.eye(16)); rhs.append(np.full(16, factor*self.prep.mean_y))
        FIT_INVOCATIONS += 1
        result = independent_bvls(np.vstack(rows), np.concatenate(rhs), bounds=(0, 1), method="bvls", tol=1e-12, max_iter=1000)
        np.testing.assert_allclose(model.coef, result.x, rtol=1e-10, atol=1e-12)

    def test_complete_S_including_zero_coefficient(self):
        images, truths = toy_fold()
        p = "J"; truth = truths[p]; valid = truth.valid_native.copy(); valid[8] = False
        y = truth.fraction.copy(); y[8] = np.nan
        self.assertEqual(images[p].operator[8], 0.)
        truths[p] = m.FitTruth(p, y, valid, truth.operator, True)
        with self.assertRaises(ValueError): m.prepare_fold(images, truths)

    def test_nan_outside_S_is_not_multiplied(self):
        for p in self.images:
            image, truth = self.images[p], self.truths[p]
            self.assertTrue(np.isnan(truth.fraction[-1]))
            expected = image.operator[:17] @ truth.fraction[:17]
            self.assertAlmostEqual(m.primary_target(image, truth), expected, places=15)
        for model in self.models.values():
            self.assertTrue(np.isfinite(model.diagnostics["objective"]))

    def test_features_and_centers_RNA_blind_and_order_stable(self):
        images, truths = toy_fold()
        changed = {}
        for p, truth in truths.items():
            y = truth.fraction.copy(); y[truth.valid_native] = 1-y[truth.valid_native]
            changed[p] = m.FitTruth(p, y, truth.valid_native, truth.operator, True)
        mutant = m.prepare_fold(images, changed)
        reverse = m.prepare_fold(dict(reversed(list(images.items()))), dict(reversed(list(truths.items()))))
        np.testing.assert_array_equal(mutant.centers, self.prep.centers)
        np.testing.assert_array_equal(reverse.centers, self.prep.centers)
        np.testing.assert_array_equal(mutant.mapping.components, self.prep.mapping.components)
        self.assertNotEqual(mutant.mean_y, self.prep.mean_y)

    def test_fitting_patient_deployment_forbidden(self):
        model = self.models[("BOX_NATIVE_REPORT", .75)]
        with self.assertRaises(ValueError): m.predict_arm(model, self.images["J"])
        self.assertEqual(tuple(inspect.signature(m.predict_arm).parameters), ("model", "image"))

    def test_same_ID_substitution_not_reused(self):
        model = self.models[("BOX_NATIVE_REPORT", .75)]
        first = m.predict_arm(model, self.held)
        alternate = toy_image("HELD", 12)
        second = m.predict_arm(model, alternate)
        self.assertFalse(np.array_equal(first["field"], second["field"]))
        self.assertEqual(second["diagnostics"]["counters"]["partition_evaluations"], 1)

    def test_partition_and_remote_descriptor_stochastic(self):
        for alpha in (.75, 1.5):
            phi = m.partition_weights(self.prep.centers, self.prep.centers, self.prep.H, alpha)
            np.testing.assert_allclose(phi.sum(1), 1, atol=1e-15)
            self.assertTrue((phi >= 0).all())
        tiny = m.partition_weights(np.full((2, 76), 6.), self.prep.centers, 1e-12, .75)
        self.assertTrue(np.isfinite(tiny).all())
        np.testing.assert_array_equal(tiny.sum(1), np.ones(2))

    def test_centers_and_preprocessing_counters_disjoint(self):
        self.assertEqual(self.prep.centers.shape, (16, 76))
        self.assertEqual(self.prep.counters["PCA_fits"], 1)
        self.assertEqual(self.prep.counters["lloyd_updates"], 20)
        self.assertNotIn("model_fit_invocations", self.prep.counters)
        for model in self.models.values():
            self.assertNotIn("PCA_fits", model.counters)
            self.assertNotIn("lloyd_updates", model.counters)

    def test_fresh_KKT_and_linear_residuals(self):
        for (arm, _), model in self.models.items():
            if arm.startswith("BOX"):
                self.assertLessEqual(model.diagnostics["relative_feasibility"], 1e-10)
                self.assertLessEqual(model.diagnostics["relative_kkt"], 1e-8)
            elif arm == "CE16_NATIVE_ONLY":
                self.assertLessEqual(model.diagnostics["relative_stationarity"], 1e-8)
                self.assertEqual(model.counters["CE_fresh_gradient_validations"], 1)
            else:
                self.assertLessEqual(model.diagnostics["relative_normal_residual"], 1e-9)

    def test_CE_derivatives_and_penalty_constant_direction(self):
        phi = np.eye(16); y = np.linspace(0, 1, 16); w = np.full(16, 1/16)
        u = .03*np.cos(np.arange(16))
        value, grad, hess = m.ce_value_gradient_hessian(u, phi, y, w, -3., .04, .1)
        self.assertGreaterEqual(np.linalg.eigvalsh(hess).min(), .1-1e-12)
        for index in (0, 7, 15):
            delta = np.zeros(16); delta[index] = 1e-6
            plus = m.ce_value_gradient_hessian(u+delta, phi, y, w, -3., .04, .1)[0]
            minus = m.ce_value_gradient_hessian(u-delta, phi, y, w, -3., .04, .1)[0]
            self.assertAlmostEqual((plus-minus)/2e-6, grad[index], places=7)
        self.assertTrue(np.isfinite(value))

    def test_CE_endpoint_labels_finite(self):
        for endpoint in (0., 1.):
            images, truths = toy_fold(endpoint)
            prep = m.prepare_fold(images, truths)
            model = counted_fit(prep, "CE16_NATIVE_ONLY", .75, 1.)
            self.assertTrue(model.accepted, model.diagnostics)
            self.assertTrue(np.isfinite(model.coef).all())
            self.assertLessEqual(model.diagnostics["relative_stationarity"], 1e-8)

    def test_solver_success_without_fresh_KKT_rejected_and_counted(self):
        bogus = SimpleNamespace(x=np.zeros(16), success=True, status=2, nit=1, message="claimed success")
        with patch.object(m, "lsq_linear", return_value=bogus):
            failed = counted_fit(self.prep, "BOX_NATIVE_REPORT", .75, .001)
        self.assertFalse(failed.accepted)
        self.assertEqual(failed.counters["box_solver_calls"], 1)
        self.assertGreater(failed.diagnostics["relative_kkt"], 1e-8)
        packet = m.predict_arm(failed, self.held)
        self.assertIsNone(packet["field"])

    def test_invalid_menu_call_counts_failure(self):
        failed = counted_fit(self.prep, "BOX_NATIVE_REPORT", .5, .001)
        self.assertFalse(failed.accepted)
        self.assertEqual(failed.counters["model_fit_invocations"], 1)
        self.assertEqual(failed.counters.get("box_solver_calls", 0), 0)

    def test_missing_image_operator_direct_only(self):
        target = toy_image("NO_QUERY", 5, operator=False)
        direct = m.predict_arm(self.models[("DIRECT_PARTITION_REPORT", .75)], target)
        self.assertIsNone(direct["direct_fraction_report"])
        self.assertEqual(direct["diagnostics"]["status"], "UNAVAILABLE_IMAGE_OPERATOR")
        field = m.predict_arm(self.models[("BOX_NATIVE_REPORT", .75)], target)["field"]
        self.assertEqual(field.shape, (25,))

    def test_snapshots_are_finite_and_truth_free(self):
        for model in self.models.values():
            snapshot = m.model_snapshot(model)
            for key in ("PCA_mean", "PCA_components", "PCA_sd", "basis_mean", "basis_sd", "centers", "H", "coef"):
                self.assertIn(key, snapshot)
            self.assertNotIn("truths", snapshot)
            for value in snapshot.values():
                array = np.asarray(value)
                self.assertNotEqual(array.dtype.kind, "O")
                if array.dtype.kind in "fc": self.assertTrue(np.isfinite(array).all())

    def test_prepare_failure_has_eager_counters(self):
        images, truths = toy_fold()
        with patch.object(m.ImageMap, "fit", side_effect=ValueError("mocked rank failure")):
            with self.assertRaises(m.NumericalFailure) as caught: m.prepare_fold(images, truths)
        self.assertEqual(caught.exception.diagnostics["counters"]["PCA_fits"], 1)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PartitionContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print("AUTHOR_TOY_FIT_INVOCATIONS=" + str(FIT_INVOCATIONS), flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)

