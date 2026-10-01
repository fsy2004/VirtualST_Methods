"""Deterministic numerical dummy checks only; no biological teacher or data readers."""
import inspect
import json
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from src import m1_soft_reference_learner as m


def dummy_image(patient, index=0, operator=True):
    # Six independent numeric columns, unrelated to the dummy fractions below.
    n = 12
    x = np.zeros((n, 768))
    x[:, :6] = np.cos((np.arange(n)[:, None]+1+.13*index)*(np.arange(6)[None]+1)*np.pi/17)
    tumor = np.arange(n) < 8
    stroma = (np.arange(n) >= 8) & (np.arange(n) < 10)
    d = np.full(n, np.nan); d[:8] = np.linspace(0, 1, 8)
    count = np.ones(n, bool); count[-1] = False
    a = np.zeros(n); a[:8] = (d[:8]-.5)/np.sum((d[:8]-.5)**2)
    return m.ImagePatient(patient, x, d, tumor, tumor, stroma, count, a if operator else None)


def dummy_truth(image, index=0):
    y = np.array([.2, .3, .4, .5, .6, .7, .8, .2, .4, .5, .3, np.nan])
    y[image.count_present] += .005*index
    return m.FitTruth(image.patient, y, image.count_present, image.operator, image.operator is not None)


def dummy_fold():
    images = {p: dummy_image(p, i) for i, p in enumerate(("J", "K", "L", "M"))}
    truths = {p: dummy_truth(im, i) for i, (p, im) in enumerate(images.items())}
    return images, truths


class LearnerContracts(unittest.TestCase):
    def setUp(self):
        self.images, self.truths = dummy_fold()
        self.prep = m.prepare_fold(self.images, self.truths)
        self.target = dummy_image("HELD", 4)

    def test_analytic_scalar_ridge_and_weighted_report_oracle(self):
        coef, stats = m.solve_ridge(np.array([[1.], [2.]]), np.array([1., 1.]), 1.)
        self.assertAlmostEqual(coef[0], .5, places=14)
        self.assertLess(stats["normal_gradient_residual"], 1e-14)
        a = np.array([-1., 0., 1.]); psi = np.array([[0.], [.5], [1.]])
        records = [m.RegressionRecord(psi, np.zeros(3), m.FitTruth(p, y, np.ones(3, bool), a, True))
                   for p, y in [("a", [.1, .2, .3]), ("b", [.2, .4, .6])]]
        design, target = m.regression_system(records, 1.)
        coef, _ = m.solve_ridge(design, target, .5)
        # Independent hand-derived H=17/12, rhs=7/20.
        self.assertAlmostEqual(coef[0], 21/85, places=14)

    def test_bias_envelope_matches_central_finite_differences(self):
        packets = [m._training_packet(self.prep, p, "LEARNED_GLOBAL_BIAS", .5) for p in sorted(self.images)]
        truths = [self.truths[p] for p in sorted(self.images)]
        b = .02*np.sin(np.arange(77))
        value, gradient, _, _ = m.bias_objective_gradient(b, packets, truths, self.prep.sigma, self.prep.mean_y, .01)
        self.assertTrue(np.isfinite(value))
        for j in (0, 10, 40, 76):
            eps = np.zeros(77); eps[j] = 1e-6
            plus = m.bias_objective_gradient(b+eps, packets, truths, self.prep.sigma, self.prep.mean_y, .01)[0]
            minus = m.bias_objective_gradient(b-eps, packets, truths, self.prep.sigma, self.prep.mean_y, .01)[0]
            self.assertAlmostEqual((plus-minus)/2e-6, gradient[j], places=6)
        direction = np.cos(np.arange(77)); direction /= np.linalg.norm(direction)
        plus = m.bias_objective_gradient(b+1e-6*direction, packets, truths, self.prep.sigma, self.prep.mean_y, .01)[0]
        minus = m.bias_objective_gradient(b-1e-6*direction, packets, truths, self.prep.sigma, self.prep.mean_y, .01)[0]
        self.assertAlmostEqual((plus-minus)/2e-6, gradient @ direction, places=6)

    def test_pca_and_bank_are_order_invariant_and_RNA_blind(self):
        reverse = m.prepare_fold(dict(reversed(list(self.images.items()))), dict(reversed(list(self.truths.items()))))
        np.testing.assert_array_equal(self.prep.mapping.mean, reverse.mapping.mean)
        np.testing.assert_array_equal(self.prep.mapping.components, reverse.mapping.components)
        changed = {}
        for p, truth in self.truths.items():
            y = truth.fraction.copy(); y[truth.valid_native] = 1-y[truth.valid_native]
            changed[p] = m.FitTruth(p, y, truth.valid_native, truth.operator, truth.primary_available)
        mutant = m.prepare_fold(self.images, changed)
        np.testing.assert_array_equal(self.prep.mapping.components, mutant.mapping.components)
        for p in self.images:
            np.testing.assert_array_equal(self.prep.reference_banks[p].centers, mutant.reference_banks[p].centers)
            np.testing.assert_array_equal(self.prep.reference_banks[p].capacity, mutant.reference_banks[p].capacity)
            np.testing.assert_array_equal(self.prep.reference_banks[p].centers, reverse.reference_banks[p].centers)

    def test_whole_recipient_reference_exclusion(self):
        for p in self.images:
            self.assertNotIn(p, self.prep.reference_banks[p].patients)
            self.assertEqual(set(self.prep.reference_banks[p].patients), set(self.images)-{p})
        changed = dict(self.truths); p = "J"
        y = self.truths[p].fraction.copy(); y[self.truths[p].valid_native] *= .5
        changed[p] = m.FitTruth(p, y, self.truths[p].valid_native, self.truths[p].operator, True)
        mutant = m.prepare_fold(self.images, changed)
        np.testing.assert_array_equal(self.prep.reference_banks[p].values, mutant.reference_banks[p].values)

    def test_prediction_has_no_target_RNA_and_all_native_slots(self):
        model = m.fit_arm(self.prep, "ROW_RESIDUAL", .5, .01)
        self.assertTrue(model.accepted)
        self.assertEqual(tuple(inspect.signature(m.predict_arm).parameters), ("model", "image"))
        first = m.predict_arm(model, self.target)
        held_truth = dummy_truth(self.target)
        mutated = held_truth.fraction.copy(); mutated[held_truth.valid_native] = 0.
        held_truth = m.FitTruth("HELD", mutated, held_truth.valid_native, held_truth.operator, True)
        second = m.predict_arm(model, self.target)
        np.testing.assert_array_equal(first["field"], second["field"])
        self.assertEqual(first["field"].shape, (12,))
        self.assertTrue(np.isfinite(first["field"][-1]))  # unmeasured unknown native site retained
        with self.assertRaises(TypeError):
            m.predict_arm(model, self.target, held_truth)
        with self.assertRaises(ValueError):
            m.predict_arm(model, self.images["J"])
        json.dumps(first["diagnostics"])

    def test_context_tau_alias_and_ZERO_no_fit(self):
        a = m.fit_arm(self.prep, "PLAIN_CONTEXT", .5, .01)
        b = m.fit_arm(self.prep, "PLAIN_CONTEXT", 2., .01)
        np.testing.assert_array_equal(a.coef, b.coef)
        np.testing.assert_array_equal(m.predict_arm(a, self.target)["field"], m.predict_arm(b, self.target)["field"])
        self.assertEqual(a.counters.get("soft_solver_calls", 0), 0)
        self.assertEqual(a.counters.get("row_closed_form_calls", 0), 0)
        zero = m.fit_arm(self.prep, "ZERO", .5, .01)
        self.assertEqual(zero.status, "NO_FIT")
        self.assertEqual(zero.counters["supervised_fits"], 0)
        np.testing.assert_array_equal(m.predict_arm(zero, self.target)["field"], np.zeros(12))

    def test_raw_row_identity_and_constant_gradient_mean_null(self):
        packet = m._training_packet(self.prep, "J", "ROW_RESIDUAL", .5)
        score = np.log(packet["nu"])[None]-packet["cost"]/.5
        score -= score.max(1, keepdims=True)
        weights = np.exp(score); weights /= weights.sum(1, keepdims=True)
        np.testing.assert_allclose(packet["row"], weights @ packet["r"], atol=1e-14)
        a = self.images["J"].operator
        corrected = packet["row"]+float(packet["nu"] @ packet["r"]-packet["mu"] @ packet["row"])
        self.assertAlmostEqual(a @ corrected, a @ packet["row"], places=14)
        projected, diagnostics = m.bounded_mean_projection(packet["row"], packet["mu"], packet["nu"] @ packet["r"], packet["r"])
        self.assertLess(diagnostics["mean_residual"], 1e-12)
        self.assertTrue(np.all(projected >= packet["r"].min()))

    def test_SOFT_HARD_and_dependent_q_cost_status(self):
        soft = m.fit_arm(self.prep, "SOFT_RESIDUAL", 2., .01)
        self.assertEqual(soft.status, "CONVERGED")
        q = m.fit_arm(self.prep, "Q_BOUNDED_MEAN_ABLATION", 2., .01)
        self.assertEqual(q.counters.get("soft_solver_calls", 0), 0)
        self.assertEqual(q.counters["dependent_soft_solve_attributions"], 4)
        prediction = m.predict_arm(q, self.target)
        self.assertEqual(prediction["diagnostics"]["counters"]["soft_solver_calls"], 1)
        self.assertTrue(prediction["diagnostics"]["candidate_dependent_solver_cost_charged"])
        self.assertAlmostEqual(self.target.operator @ prediction["constant_q_mean_field"], self.target.operator @ prediction["row_field"], places=14)
        hard = m.fit_arm(self.prep, "HARD_RESIDUAL", 2., .01)
        self.assertEqual(hard.status, "CONVERGED")
        predicted = m.predict_arm(hard, self.target)
        self.assertIsNotNone(predicted["hard_field"])
        self.assertTrue(predicted["diagnostics"]["solver"]["converged"])

    def test_snapshot_is_deployment_only_and_shared(self):
        model = m.fit_arm(self.prep, "ROW_RESIDUAL", .5, .01)
        snapshot = m.model_snapshot(model)
        self.assertNotIn("fraction", snapshot)
        self.assertNotIn("embeddings", snapshot)
        self.assertFalse(any(isinstance(v, np.ndarray) and v.shape == (12, 768) for v in snapshot.values()))
        self.assertIs(model.mapping, self.prep.mapping)
        self.assertIs(model.bank, self.prep.deploy_bank)
        self.assertFalse(model.coef.flags.writeable)
        self.assertFalse(self.images["J"].embeddings.flags.writeable)

    def test_bank_failure_preserves_plain_context_and_ZERO(self):
        with patch.object(m, "image_bank", side_effect=ValueError("Injected fixed-atom failure")):
            prep = m.prepare_fold(self.images, self.truths)
        self.assertEqual(len(prep.bank_failures), 5)
        self.assertEqual(prep.counters["reference_preparation_attempts"], 5)
        self.assertIsNone(prep.deploy_bank)
        for arm in ("PLAIN_CONTEXT", "ZERO"):
            model = m.fit_arm(prep, arm, .5, .01)
            self.assertTrue(model.accepted)
            self.assertTrue(np.isfinite(m.predict_arm(model, self.target)["field"]).all())
            self.assertFalse(m.model_snapshot(model)["reference_bank_available"])
        for arm in ("ROW_RESIDUAL", "LEARNED_GLOBAL_BIAS"):
            model = m.fit_arm(prep, arm, .5, .01)
            self.assertFalse(model.accepted)
            self.assertEqual(model.diagnostics["failure_reason"], "REFERENCE_BANK_UNAVAILABLE")
            self.assertIsNone(m.predict_arm(model, self.target)["field"])

    def test_deployment_cache_shares_lambda_SOFT_Q_and_guards_same_ID(self):
        soft = m.fit_arm(self.prep, "SOFT_RESIDUAL", 2., .01)
        other_lambda = m.fit_arm(self.prep, "SOFT_RESIDUAL", 2., 1.)
        q = m.fit_arm(self.prep, "Q_BOUNDED_MEAN_ABLATION", 2., .01)
        first = m.predict_arm(soft, self.target)
        second = m.predict_arm(other_lambda, self.target)
        dependent = m.predict_arm(q, self.target)
        self.assertEqual(first["diagnostics"]["counters"]["soft_solver_calls"], 1)
        self.assertEqual(second["diagnostics"]["counters"].get("soft_solver_calls", 0), 0)
        self.assertEqual(second["diagnostics"]["counters"]["deployment_coupling_cache_hits"], 1)
        self.assertEqual(dependent["diagnostics"]["counters"].get("soft_solver_calls", 0), 0)
        self.assertEqual(dependent["diagnostics"]["counters"]["dependent_soft_solve_attributions"], 1)
        np.testing.assert_array_equal(first["soft_field"], dependent["soft_field"])
        changed_image = dummy_image("HELD", 5)
        changed = m.predict_arm(soft, changed_image)
        self.assertEqual(changed["diagnostics"]["counters"]["soft_solver_calls"], 1)
        self.assertFalse(np.array_equal(first["soft_field"], changed["soft_field"]))
        self.assertIs(soft.deployment_cache, other_lambda.deployment_cache)

    def test_bias_hard_counted_cap_stops_2001st_evaluation(self):
        def exceed(fun, x0, **kwargs):
            for _ in range(2001):
                fun(x0)
            raise AssertionError("Hard counted wrapper did not interrupt")
        finite = (1., np.zeros(77), np.zeros(77), {"objective": 1., "normal_gradient_residual": 0.})
        with patch.object(m, "bias_objective_gradient", return_value=finite) as objective:
            with patch.object(m, "minimize", side_effect=exceed):
                model = m.fit_arm(self.prep, "LEARNED_GLOBAL_BIAS", .5, .01)
        self.assertEqual(objective.call_count, 2000)
        self.assertEqual(model.counters["bias_optimizer_calls"], 2000)
        self.assertEqual(model.diagnostics["failure_reason"], "BIAS_CALL_CAP_EXHAUSTED")
        self.assertFalse(model.accepted)
        self.assertEqual(model.counters.get("bias_final_validation_calls", 0), 0)

    def test_honest_primitive_and_bias_failure_status(self):
        fail = {"converged": False, "status": "MAXITER_EXHAUSTED", "iterations": 1}
        with patch.object(m, "solve_soft_transport", return_value=fail):
            model = m.fit_arm(self.prep, "SOFT_RESIDUAL", .5, .01)
        self.assertEqual(model.status, "NUMERICAL_UNAVAILABLE")
        self.assertFalse(model.accepted)
        self.assertIsNone(m.predict_arm(model, self.target)["field"])
        def false_success(fun, x0, **kwargs):
            fun(np.full(77, 2.))
            return SimpleNamespace(x=np.full(77, 2.), success=True, message="Injected false flag")
        with patch.object(m, "minimize", side_effect=false_success):
            bias = m.fit_arm(self.prep, "LEARNED_GLOBAL_BIAS", .5, 1.)
        self.assertEqual(bias.status, "UNCERTAIN_OPTIMIZATION")
        self.assertIsNone(m.predict_arm(bias, self.target)["field"])
        self.assertEqual(bias.counters["bias_final_validation_calls"], 1)

    def test_direct_uses_image_operator_and_unavailable_is_retained(self):
        model = m.fit_arm(self.prep, "DIRECT_SEMANTIC_REPORT", .5, .01)
        prediction = m.predict_arm(model, self.target)
        self.assertIsNone(prediction["field"])
        self.assertTrue(np.isfinite(prediction["direct_fraction_report"]))
        unavailable = m.predict_arm(model, dummy_image("NO_ANCHOR_QUERY", 4, operator=False))
        self.assertIsNone(unavailable["direct_fraction_report"])
        self.assertEqual(unavailable["diagnostics"]["status"], "UNAVAILABLE_IMAGE_OPERATOR")

    def test_input_validity_cannot_change_fixed_query_support(self):
        image = self.images["J"]
        y = self.truths["J"].fraction.copy(); valid = self.truths["J"].valid_native.copy()
        valid[0] = False; y[0] = np.nan
        bad = dict(self.truths); bad["J"] = m.FitTruth("J", y, valid, image.operator, True)
        with self.assertRaises(ValueError):
            m.prepare_fold(self.images, bad)
        bad["J"] = m.FitTruth("J", y, valid, image.operator, False)
        prep = m.prepare_fold(self.images, bad)
        self.assertEqual(prep.images["J"].operator.shape, (12,))
        self.assertFalse(prep.truths["J"].primary_available)


def resource_fixture():
    """ONE manually invoked bounded whole-pipeline dummy; never run by unittest."""
    import psutil
    from threadpoolctl import threadpool_limits
    process = psutil.Process()
    start, cpu = time.perf_counter(), time.process_time()
    before = process.memory_info().rss
    with threadpool_limits(limits=1):
        images, truths = dummy_fold()
        prep = m.prepare_fold(images, truths)
        target = dummy_image("RESOURCE_HELD", 4)
        records = []
        for arm in m.ARMS:
            if time.perf_counter()-start > 60 or time.process_time()-cpu > 30 or process.memory_info().rss > 1024**3:
                raise RuntimeError("Dummy resource ceiling reached")
            model = m.fit_arm(prep, arm, 2., .01)
            prediction = m.predict_arm(model, target)
            records.append({"arm": arm, "status": model.status, "accepted": model.accepted,
                            "fit_counters": model.counters,
                            "prediction_counters": prediction["diagnostics"]["counters"]})
        after = process.memory_info()
        wall, used_cpu = time.perf_counter()-start, time.process_time()-cpu
        if wall > 60 or used_cpu > 30 or after.rss > 1024**3:
            raise RuntimeError("Final dummy resource ceiling exceeded")
    return {"fixture": "One deterministic4-fit-patient12-native-site whole pipeline; no scientific teacher",
            "scientific_fits": 0, "dummy_supervised_fits": sum(r["fit_counters"].get("supervised_fits", 0) for r in records),
            "wall_seconds": wall, "CPU_seconds": used_cpu, "threads": 1,
            "initial_RSS_bytes": before, "final_RSS_bytes": after.rss,
            "OS_peak_RSS_bytes": getattr(after, "peak_wset", None),
            "RSS_kind": "OS peak_wset when exposed; otherwise boundary samples only",
            "preparation_totals": prep.counters, "arms": records}


if __name__ == "__main__":
    unittest.main()
