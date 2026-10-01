"""One bounded D127 synthetic suite; every fit/forward callback is registered."""
from dataclasses import replace
import json
import sys
import unittest
from unittest.mock import patch
import numpy as np
from src import m1_query_risk_affine as learner

COUNTS = {"fit_callbacks": 0, "prediction_callbacks": 0,
          "independent_ROW_forward_callbacks": 0, "accepted_numeric_fits": 0,
          "failed_or_mock_fit_callbacks": 0}


def fit(prep, arm, alpha=.01, weight=1., mocked=False):
    COUNTS["fit_callbacks"] += 1
    result = learner.fit_arm(prep, arm, alpha, weight)
    key = "accepted_numeric_fits" if result.accepted and not mocked else "failed_or_mock_fit_callbacks"
    COUNTS[key] += 1
    return result


def predict(model, image):
    COUNTS["prediction_callbacks"] += 1
    return learner.predict_arm(model, image)


def independent_row(prep, image, bank):
    COUNTS["independent_ROW_forward_callbacks"] += 1
    return learner.soft._packet(image, prep.mapping, prep.basis, bank, .5, {}, "ROW_RESIDUAL")["row"]


def patients(sizes, prefix, seed):
    rng = np.random.default_rng(seed)
    images, truths = {}, {}
    for j, n in enumerate(sizes):
        p = prefix+str(j)
        embedding = rng.normal(size=(n, 768))
        depth = np.linspace(0., 1., n)
        operator = (depth-depth.mean())/np.sum((depth-depth.mean())**2)
        yes, no = np.ones(n, bool), np.zeros(n, bool)
        image = learner.ImagePatient(p, embedding, depth, yes, yes, no, yes, operator)
        y = .35+.13*depth+.08*np.tanh(embedding[:, 0])+j*.025
        images[p], truths[p] = image, learner.FitTruth(p, y, yes, operator, True)
    return images, truths


class AffineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.truths = patients((9, 9, 9), "F", 7101)
        cls.prep = learner.prepare_fitting_group(cls.images, cls.truths)
        cls.alias = learner.alias_report(cls.prep)
        cls.baseline = dict(cls.prep.counters)
        cls.models = {arm: fit(cls.prep, arm, weight=None if arm in learner.ARMS[2:4] else 1.)
                      for arm in learner.ARMS}
        cls.rows = {p: independent_row(cls.prep, cls.images[p], cls.prep.reference_banks[p])
                    for p in cls.prep.patients}
        ui, ut = patients((9, 11, 13), "U", 7102)
        cls.unequal = learner.prepare_fitting_group(ui, ut)
        target_images, _ = patients((9,), "HELD", 7103)
        cls.target = replace(target_images["HELD0"], operator=None)

    def test_all_six_match_dense_normal_equations_and_objectives(self):
        prep = self.prep
        zs = [prep.z[p] for p in prep.patients]
        z = np.vstack(zs)
        d = np.concatenate([np.full(len(x), 1/(len(zs)*len(x))) for x in zs])
        x = z-d @ z
        D = np.diag(d); C = np.zeros_like(D); A = np.zeros((3, len(z)))
        cursor = 0
        for j, p in enumerate(prep.patients):
            n = len(prep.z[p]); block = slice(cursor, cursor+n)
            C[block, block] = np.eye(n)-np.ones((n, n))/n
            A[j, block] = prep.images[p].operator
            cursor += n
        for arm, model in self.models.items():
            self.assertTrue(model.accepted, model.diagnostics)
            r = np.concatenate([(self.truths[p].fraction-(0. if arm == learner.ARMS[5] else self.rows[p]))/prep.sigma
                                for p in prep.patients])
            rc = r-d @ r
            raw_query = A.T @ A/(3*prep.c_F)
            normalized = A.T @ np.diag([1/prep.operator_norms[p] for p in prep.patients]) @ A/3
            H = {learner.ARMS[0]: D+raw_query, learner.ARMS[1]: D+normalized,
                 learner.ARMS[2]: D, learner.ARMS[3]: raw_query,
                 learner.ARMS[4]: D+D @ C, learner.ARMS[5]: D+D @ C}[arm]
            normal = x.T @ H @ x+model.rho*np.eye(76)
            rhs = x.T @ H @ rc
            np.testing.assert_allclose(normal @ model.coef, rhs, atol=1e-9, rtol=1e-9)
            error = rc-x @ model.coef
            objective = error @ H @ error+model.rho*(model.coef @ model.coef)
            self.assertAlmostEqual(model.diagnostics["objective"], objective, places=9)
            self.assertAlmostEqual(model.intercept, d @ r-(d @ z) @ model.coef, places=12)
            self.assertLess(abs(np.ones(len(z)) @ H @ error), 1e-9)

    def test_equal_norm_identity_and_common_units(self):
        self.assertTrue(self.alias["family_numerical_alias"])
        np.testing.assert_allclose(self.models[learner.ARMS[0]].coef,
                                   self.models[learner.ARMS[1]].coef, atol=1e-11, rtol=1e-11)
        model = self.models[learner.ARMS[0]]
        self.assertEqual(model.diagnostics["lambda_effective"], 1/self.prep.c_F)
        self.assertEqual(model.rho, .01*self.prep.trace/76)

    def test_unequal_norm_difference(self):
        alias = learner.alias_report(self.unequal)
        self.assertFalse(alias["family_numerical_alias"])
        raw = fit(self.unequal, learner.ARMS[0])
        normalized = fit(self.unequal, learner.ARMS[1])
        self.assertTrue(raw.accepted and normalized.accepted)
        self.assertGreater(np.linalg.norm(raw.coef-normalized.coef), 1e-7)

    def test_projected_null_is_algebraic_mock_design(self):
        # Current lawful psi76 includes depth: this limit is not a real-data claim.
        z = {}
        for j, p in enumerate(self.prep.patients):
            value = np.zeros_like(self.prep.z[p]); value[:, 0] = j-1
            z[p] = learner._frozen(value)
        gram = np.zeros((76, 76)); gram[0, 0] = 2/3
        prep = replace(self.prep, z=z, zbar=np.zeros(76), native_gram=gram,
                       centered_gram=np.zeros((76, 76)), trace=2/3,
                       projected_reports={p: np.zeros(76) for p in z},
                       counters={}, cache={}, deployment_cache={})
        alias = learner.alias_report(prep)
        self.assertTrue(alias["zero_projected_query"])
        raw = fit(prep, learner.ARMS[0]); native = fit(prep, learner.ARMS[2], weight=None)
        self.assertTrue(raw.accepted and native.accepted)
        np.testing.assert_allclose(raw.coef, native.coef, atol=1e-12, rtol=1e-12)

    def test_exact_zero_trace_prescribed_mean_state(self):
        prep = replace(self.prep, z={p: np.zeros_like(z) for p, z in self.prep.z.items()},
                       zbar=np.zeros(76), native_gram=np.zeros((76, 76)),
                       centered_gram=np.zeros((76, 76)), trace=0.,
                       projected_reports={p: np.zeros(76) for p in self.prep.patients},
                       counters={}, cache={}, deployment_cache={})
        model = fit(prep, learner.ARMS[5])
        self.assertTrue(model.accepted)
        np.testing.assert_array_equal(model.coef, np.zeros(76))
        self.assertEqual(model.counters.get("affine_cholesky_attempts", 0), 0)
        packet = predict(model, self.target)
        self.assertEqual(packet["diagnostics"]["status"], "VALIDATED")
        np.testing.assert_allclose(packet["raw_field"], prep.mean_y, atol=1e-12)

    def test_all_fields_complete_bounded_and_zero_offset(self):
        for arm, model in self.models.items():
            packet = predict(model, self.target)
            self.assertEqual(packet["diagnostics"]["status"], "VALIDATED")
            self.assertEqual(packet["field"].shape, (9,))
            self.assertTrue(np.isfinite(packet["raw_field"]).all())
            np.testing.assert_array_equal(packet["field"], np.clip(packet["raw_field"], 0, 1))
            np.testing.assert_array_equal(packet["raw_field"], packet["unclipped_field"])
            if arm == learner.ARMS[5]:
                np.testing.assert_array_equal(packet["row_field"], np.zeros(9))

    def test_clipping_and_signed_constant_shift_limit(self):
        base = self.models[learner.ARMS[0]]
        shifted = replace(base, coef=np.zeros(76), rbar=2/base.sigma)
        packet = predict(shifted, self.target)
        self.assertTrue(np.all(packet["raw_field"] > 1))
        np.testing.assert_array_equal(packet["field"], np.ones(9))
        a, g = np.array([-1., 1.]), np.array([-.2, .4])
        self.assertAlmostEqual(a @ (g+.1)-a @ g, 0., places=14)
        self.assertNotEqual(a @ np.clip(g+.1, 0, 1), a @ np.clip(g, 0, 1))

    def test_snapshot_reconstructs_original_mapping_forward(self):
        model = self.models[learner.ARMS[0]]
        packet = predict(model, self.target)
        snap = learner.model_snapshot(model)
        mapping = learner.soft.ImageMap(model.patients, snap["PCA_mean"], snap["PCA_components"], snap["PCA_sd"])
        basis = learner.soft.BasisScale(snap["basis_mean"], snap["basis_sd"])
        bank = learner.soft.ReferenceBank(tuple(snap["reference_patients"]), snap["reference_centers"],
                                          snap["reference_capacity"], snap["reference_values"])
        COUNTS["independent_ROW_forward_callbacks"] += 1
        forward = learner.soft._packet(self.target, mapping, basis, bank, snap["tau"], {}, "ROW_RESIDUAL")
        raw = forward["row"]+snap["sigma"]*(snap["rbar"]+(forward["psi"][:, 1:]-snap["zbar"]) @ snap["theta"])
        np.testing.assert_array_equal(raw, packet["raw_field"])
        for value in snap.values():
            array = np.asarray(value)
            self.assertNotEqual(array.dtype.kind, "O")
            if array.dtype.kind in "fc":
                self.assertTrue(np.isfinite(array).all())

    def test_target_truth_rejected_F_role_and_identity_cache(self):
        model = self.models[learner.ARMS[0]]
        with self.assertRaises(learner.NumericalFailure) as caught:
            predict(model, self.images["F0"])
        self.assertEqual(caught.exception.diagnostics["counters"]["prediction_invocations"], 1)
        target_truth = learner.FitTruth(self.target.patient, np.zeros(9), np.ones(9, bool), None, False)
        with self.assertRaises(learner.NumericalFailure):
            predict(model, target_truth)
        first, second = predict(model, self.target), predict(model, self.target)
        np.testing.assert_array_equal(first["field"], second["field"])
        self.assertEqual(second["diagnostics"]["counters"]["deployment_packet_cache_hits"], 1)
        changed = replace(self.target, embeddings=self.target.embeddings+3.)
        new_packet = predict(model, changed)
        self.assertEqual(new_packet["diagnostics"]["counters"]["image_transformations"], 1)
        self.assertGreater(np.linalg.norm(new_packet["raw_field"]-first["raw_field"]), 1e-6)

    def test_invalid_menu_negative_trace_and_bad_fresh_residual(self):
        invalid = fit(self.prep, learner.ARMS[0], alpha=.1)
        self.assertFalse(invalid.accepted)
        self.assertEqual(invalid.counters["model_fit_invocations"], 1)
        bad_prep = replace(self.prep, trace=-1.)
        negative = fit(bad_prep, learner.ARMS[0])
        self.assertFalse(negative.accepted)
        with patch.object(learner, "cho_solve", return_value=np.ones(76)):
            bad = fit(self.prep, learner.ARMS[0], mocked=True)
        self.assertEqual(bad.status, "AFFINE_FRESH_NORMAL_RESIDUAL_FAILED")
        self.assertGreater(bad.diagnostics["relative_normal_residual"], 1e-9)
        self.assertEqual(bad.counters["affine_fresh_validations"], 1)

    def test_full_S_zero_a_and_failed_PCA_counters(self):
        images, truths = dict(self.images), dict(self.truths)
        valid = truths["F0"].valid_native.copy(); valid[4] = False
        fraction = truths["F0"].fraction.copy(); fraction[4] = np.nan
        self.assertEqual(images["F0"].operator[4], 0.)
        truths["F0"] = replace(truths["F0"], valid_native=valid, fraction=fraction)
        with self.assertRaises(learner.NumericalFailure) as caught:
            learner.prepare_fitting_group(images, truths)
        self.assertEqual(caught.exception.diagnostics["counters"],
                         {"preparation_attempts": 1, "preparation_failures": 1})
        images = {p: replace(image, embeddings=np.zeros_like(image.embeddings)) for p, image in self.images.items()}
        with self.assertRaises(learner.NumericalFailure) as caught:
            learner.prepare_fitting_group(images, self.truths)
        self.assertEqual(caught.exception.diagnostics["counters"]["PCA_fits"], 1)
        self.assertEqual(caught.exception.diagnostics["counters"].get("image_transformations", 0), 0)

    def test_menu_prior_and_disjoint_cost_accounting(self):
        for arm in learner.ARMS:
            self.assertEqual(len(learner.menu_for(arm)), 4)
        self.assertEqual(learner.menu_for(learner.ARMS[2]), tuple((a, None) for a in learner.ALPHA_MENU))
        self.assertEqual(self.models[learner.ARMS[3]].rbar, self.models[learner.ARMS[0]].rbar)
        models = list(self.models.values())
        self.assertEqual(sum(m.counters.get("ROW_packet_attempts", 0) for m in models), 3)
        self.assertEqual(sum(m.counters.get("PCA_fits", 0) for m in models), 0)
        self.assertEqual(self.baseline["PCA_fits"], 1)
        self.assertEqual(self.prep.mapping.patients, self.prep.patients)


class GuardRepairTests(unittest.TestCase):
    @staticmethod
    def cached_preparation(trace):
        # Fully constructed sufficient statistics; no image/PCA/reference work.
        gram = np.eye(76) if trace == 76. else np.diag(np.r_[trace, np.zeros(75)])
        rhs = np.arange(76)*.1 if trace == 76. else np.zeros(76)
        stats = {"rbar": .3, "native_rhs": rhs, "native_constant": 10000.}
        return learner.Preparation({}, {}, ("T0", "T1", "T2"), sigma=1.,
                                   zbar=np.zeros(76), native_gram=gram, trace=trace,
                                   cache={"ROW": stats})

    def test_positive_trace_rho_underflow_rejected_before_solver(self):
        trace = float(np.nextafter(0., 1.))
        self.assertGreater(trace, 0.)
        self.assertEqual(.01*trace/76, 0.)
        model = fit(self.cached_preparation(trace), learner.ARMS[2], weight=None)
        self.assertFalse(model.accepted)
        self.assertEqual(model.status, "AFFINE_RHO_FAILED")
        self.assertEqual(model.diagnostics["rho"], 0.)
        self.assertEqual(model.diagnostics["feature_trace"], trace)
        self.assertEqual(model.counters.get("affine_cholesky_attempts", 0), 0)
        self.assertEqual(model.counters.get("affine_linear_solves", 0), 0)
        self.assertEqual(model.counters["model_fit_failures"], 1)

    def test_ordinary_accepted_state_matches_unchanged_equation(self):
        model = fit(self.cached_preparation(76.), learner.ARMS[2], weight=None)
        self.assertTrue(model.accepted, model.diagnostics)
        self.assertEqual(model.rho, .01)
        np.testing.assert_allclose(model.coef, np.arange(76)*.1/1.01, atol=1e-14, rtol=1e-14)
        self.assertEqual(model.intercept, .3)
        self.assertLessEqual(model.diagnostics["relative_normal_residual"], 1e-9)
        self.assertEqual(model.counters["affine_cholesky_attempts"], 1)
        self.assertEqual(model.counters["affine_linear_solves"], 1)


if __name__ == "__main__":
    selected = GuardRepairTests if "--guard-repair" in sys.argv else AffineTests
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(selected))
    callbacks = sum(COUNTS[k] for k in ("fit_callbacks", "prediction_callbacks", "independent_ROW_forward_callbacks"))
    print(json.dumps(dict(COUNTS, registered_toy_callbacks=callbacks,
                          checks=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                          real_input_reads=0, resource_fixture_replays=0)))
    raise SystemExit(0 if result.wasSuccessful() and callbacks <= 40 else 1)
