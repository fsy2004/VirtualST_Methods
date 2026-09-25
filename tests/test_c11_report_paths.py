"""Deterministic C11A contracts only; these are not scientific outcomes."""

import dataclasses
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import c11_report_paths as c11


def native(patient="p", altered=False):
    y = np.array([
        [0., 1.], [1., 0.], [2., 1.], [3., 0.],
        [4., 1.], [5., 0.], [6., 1.], [7., 0.],
    ])
    if altered:
        y[2:4, 0] = [6., 7.]
    return c11.NativeField(
        patient, tuple(f"s{k}" for k in range(8)),
        [1, 2, 1, 1, 2, 1, 1, 2], y,
        {"P1": [1., 0.], "P2": [0., 1.]},
    )


def fixture_paths():
    a = c11.PathSpec("A", (
        c11.Increment("add", c11.Claim(c11.Question(
            "Qcontrast", "Ccontrast", "contrast", "P1", (4, 5), (0, 1),
            margin=2., references=(7,),
        ), 1.)),
        c11.Increment("add", c11.Claim(c11.Question(
            "Qinterval", "Cbroad", "interval", "P1", (2, 3),
            lower=1., upper=4.,
        ), 1.)),
        c11.Increment("refine", c11.Claim(c11.Question(
            "Qinterval", "Cnarrow", "interval", "P1", (2, 3),
            lower=2., upper=3.,
        ), 1.5)),
        c11.Increment("add", c11.Claim(c11.Question(
            "Qvariance", "Cvariance", "variance", "P1", (0, 1, 2, 3),
            margin=.5,
        ), 1.)),
    ))
    b = c11.PathSpec("B", (
        c11.Increment("add", c11.Claim(c11.Question(
            "Qcontrast2", "Ccontrast2", "contrast", "P2", (0, 2), (1, 3),
            margin=.5, references=(6,),
        ), 1.)),
        c11.Increment("add", c11.Claim(c11.Question(
            "Qinterval2", "Cbroad2", "interval", "P1", (5, 6),
            lower=4., upper=7.,
        ), 1.)),
        c11.Increment("add", c11.Claim(c11.Question(
            "Qvariance2", "Cvariance2", "variance", "P2", (4, 5, 6, 7),
            margin=.1,
        ), 1.)),
    ))
    return a, b


def role_partition(final_ids=("cal",)):
    return c11.RolePartition({
        "fitting": ("fit",),
        "tuning_inner_calibration": ("inner",),
        "tuning_evaluation": ("tune",),
        "final_calibration": tuple(final_ids),
        "evaluation": ("eval",),
    })


class NativeCompilerChecks(unittest.TestCase):
    def setUp(self):
        self.mean = native()
        self.specs = fixture_paths()
        self.a, self.b = c11.compile_family(self.specs, self.mean, 11.)

    def test_area_weighted_contrast_heterogeneity_and_endpoints(self):
        contrast = self.a.states[0].claims[0].question
        self.assertAlmostEqual(contrast.statistic(self.mean), 11 / 3)
        variance = self.a.states[3].claims[-1].question
        self.assertAlmostEqual(variance.statistic(self.mean), 1.04)
        self.assertNotAlmostEqual(variance.statistic(self.mean),
                                  np.var(self.mean.expression[:4, 0]))
        broad = self.a.states[1].claims[1].question
        self.assertEqual(broad.statistic(self.mean), 2.5)
        exact = dataclasses.replace(broad, claim_id="Cexact", lower=2., upper=2.5)
        self.assertTrue(exact.true_on(self.mean))  # l < z <= u
        self.assertFalse(dataclasses.replace(exact, claim_id="Cedge", lower=2.5,
                                             upper=3.).true_on(self.mean))
        self.assertEqual(len(self.mean.support_ids), 8)
        self.assertEqual(len(self.mean.programs), 2)
        contrast_interval = c11.Question(
            "QcontrastInterval", "CcontrastInterval", "interval", "P1",
            (4, 5), (0, 1), lower=3., upper=4.,
        )
        self.assertAlmostEqual(contrast_interval.statistic(self.mean), 11 / 3)
        self.assertTrue(contrast_interval.true_on(self.mean))

    def test_distinct_questions_refinement_and_physical_union(self):
        self.assertEqual([s.value for s in self.a.states], [1., 2., 2.5, 3.5])
        self.assertEqual(self.a.states[2].question_ids, ("Qcontrast", "Qinterval"))
        self.assertEqual(self.a.states[2].claim_ids, ("Ccontrast", "Cnarrow"))
        self.assertNotIn("Cbroad", self.a.states[2].claim_ids)
        self.assertEqual([s.cost for s in self.a.states], [8., 10., 10., 10.])
        self.assertEqual([s.cost for s in self.b.states], [6., 7., 11.])
        self.assertNotEqual(self.a.states[-1].support_mask, self.b.states[-1].support_mask)
        self.assertTrue(self.a.states[0].support_mask[7])  # reference is charged
        with self.assertRaisesRegex(ValueError, "including references"):
            c11.compile_family((self.specs[0],), self.mean, 9.)
        self.assertEqual(c11.compile_family((), self.mean, 11.), ())

    def test_truth_mean_witness_first_failure_and_censoring(self):
        self.assertEqual(c11.truth_states(self.a, self.mean), (True,) * 4)
        self.assertEqual(c11.first_failure(c11.truth_states(self.a, self.mean)), 5)
        target = native(altered=True)
        self.assertEqual(c11.truth_states(self.a, target),
                         (True, False, False, False))
        self.assertEqual(c11.first_failure(c11.truth_states(self.a, target)), 2)
        with self.assertRaisesRegex(ValueError, "states after first failure"):
            c11.first_failure((True, False, True))
        bad = dataclasses.replace(self.specs[0].increments[0].claim.question,
                                  claim_id="CtooHigh", margin=4.)
        with self.assertRaisesRegex(ValueError, "consistency witness"):
            c11.compile_family((c11.PathSpec("bad", (
                c11.Increment("add", c11.Claim(bad, 1.)),
            )),), self.mean, 11.)
        with self.assertRaisesRegex(ValueError, "compiled patient"):
            c11.truth_states(self.a, native(patient="other"))

    def test_invalid_path_alias_refinement_and_budget(self):
        first = self.specs[0].increments[0]
        alias = dataclasses.replace(first.claim.question,
                                    question_id="Qalias", claim_id="Calias")
        with self.assertRaisesRegex(ValueError, "operator alias"):
            c11.compile_family((c11.PathSpec("alias", (
                first, c11.Increment("add", c11.Claim(alias, 1.)),
            )),), self.mean, 11.)
        different_margin = dataclasses.replace(first.claim.question,
                                               claim_id="CotherMargin", margin=1.5)
        with self.assertRaisesRegex(ValueError, "duplicate question"):
            c11.compile_family((c11.PathSpec("duplicate", (
                first, c11.Increment("add", c11.Claim(different_margin, 1.)),
            )),), self.mean, 11.)
        broad = self.specs[0].increments[1]
        wider = dataclasses.replace(broad.claim.question, claim_id="Cwider",
                                    lower=0., upper=4.)
        with self.assertRaisesRegex(ValueError, "strictly nested"):
            c11.compile_family((c11.PathSpec("wider", (
                broad, c11.Increment("refine", c11.Claim(wider, 2.)),
            )),), self.mean, 11.)
        with self.assertRaisesRegex(ValueError, "nonempty"):
            c11.compile_family((c11.PathSpec("empty", ()),), self.mean, 11.)
        with self.assertRaisesRegex(ValueError, "positive and nonzero"):
            dataclasses.replace(first.claim.question, margin=0.).validate(self.mean)
        with self.assertRaisesRegex(ValueError, "physical support areas"):
            c11.NativeField("p", ("a",), [0.], [[1.]], {"P": [1.]})
        with self.assertRaisesRegex(ValueError, "proportional program weights"):
            c11.NativeField("p", ("a",), [1.], [[1.]],
                            {"P": [1.], "alias": [1.]})
        with self.assertRaisesRegex(ValueError, "proportional program weights"):
            c11.NativeField("p", ("a",), [1.], [[1., 2.]],
                            {"P": [1., 0.], "scaled": [2., 0.]})
        conflicting = c11.PathSpec("sameClaimOtherValue", (
            c11.Increment("add", c11.Claim(first.claim.question, 100.)),
        ))
        with self.assertRaisesRegex(ValueError, "inconsistent value"):
            c11.compile_family((self.specs[0], conflicting), self.mean, 11.)
        transitive = c11.PathSpec("transitive", tuple(
            c11.Increment("add", c11.Claim(c11.Question(
                f"Q{k}", f"C{k}", "contrast", "P1", (a,), (b,),
                direction=-1, margin=.1,
            ), 1.)) for k, (a, b) in enumerate(((0, 1), (1, 2), (0, 2)))
        ))
        with self.assertRaisesRegex(ValueError, "implied contrast"):
            c11.compile_family((transitive,), self.mean, 11.)
        bounded_contrast = c11.Question("Qbounded", "Cbounded", "interval", "P1",
                                        (4, 5), (0, 1), lower=3., upper=4.)
        redundant = c11.Question("Qredundant", "Credundant", "contrast", "P1",
                                 (4, 5), (0, 1), margin=2.5)
        with self.assertRaisesRegex(ValueError, "implied contrast"):
            c11.compile_family((c11.PathSpec("crossKind", (
                c11.Increment("add", c11.Claim(bounded_contrast, 1.)),
                c11.Increment("add", c11.Claim(redundant, 1.)),
            )),), self.mean, 11.)

    def test_finite_signature_cannot_identify_new_union(self):
        # C10 desk counterexample, embedded in an 8-support native grid.
        original = native()
        base = c11.NativeField("p", original.support_ids, np.ones(8),
                               original.expression, original.programs)
        y_minus = base.expression.copy()
        y_plus = base.expression.copy()
        y_minus[:4, 0] = [0., 1., 2., 2.8]
        y_plus[:4, 0] = [0., 1., 2., 3.2]
        def make(y):
            return c11.NativeField("p", base.support_ids, base.areas, y, base.programs)
        minus, plus = make(y_minus), make(y_plus)
        self.assertEqual(np.argsort(y_minus[:4, 0]).tolist(),
                         np.argsort(y_plus[:4, 0]).tolist())
        np.testing.assert_array_equal(np.round(y_minus[:4, 0]),
                                      np.round(y_plus[:4, 0]))
        self.assertGreater(np.var(y_minus[:4, 0]), 1.)
        self.assertGreater(np.var(y_plus[:4, 0]), 1.)
        query = c11.Question("QnewUnion", "CnewUnion", "contrast", "P1",
                             (0, 3), (1, 2), margin=.05)
        self.assertAlmostEqual(query.statistic(minus), -.1)
        self.assertAlmostEqual(query.statistic(plus), .1)
        path, = c11.compile_family((c11.PathSpec("union", (
            c11.Increment("add", c11.Claim(query, 1.)),
        )),), plus, 11.)
        self.assertEqual(c11.truth_states(path, minus), (False,))
        self.assertEqual(c11.truth_states(path, plus), (True,))
        # Finite supplied 50/50 law: exact compiler truth probability is 1/2.
        self.assertEqual(sum(c11.truth_states(path, y)[0] for y in (minus, plus)) / 2, .5)


class HazardAndPolicyChecks(unittest.TestCase):
    def setUp(self):
        self.field = native()
        self.a, self.b = c11.compile_family(fixture_paths(), self.field, 11.)

    def test_at_risk_rows_patient_path_balance_and_gradient(self):
        fit_mean = native("fit")
        fit_a, fit_b = c11.compile_family(fixture_paths(), fit_mean, 11.)
        fit_target = native("fit", altered=True)
        fit2_mean = native("fit2")
        fit2_a, = c11.compile_family((fixture_paths()[0],), fit2_mean, 11.)
        examples = [
            c11.HazardPathSample("fit", fit_a, fit_target,
                                 [[1., 0.], [1., 1.], [1., 2.], [1., 3.]], .5),
            c11.HazardPathSample("fit", fit_b, fit_target,
                                 [[1., -1.], [1., 0.], [1., 2.]], .5),
            c11.HazardPathSample("fit2", fit2_a, fit2_mean,
                                 [[1., 1.], [1., 2.], [1., 3.], [1., 4.]], 1.),
        ]
        rows = c11.build_hazard_rows(examples, {"fit": .5, "fit2": .5})
        self.assertEqual(rows.labels.tolist(), [0., 1., 0., 0., 0., 0., 0., 0., 0.])
        self.assertAlmostEqual(rows.weights.sum(), 3.25)
        self.assertAlmostEqual(c11.hazard_loss_gradient([0., 0.], rows, .1)[0],
                               3.25 * math.log(2))
        beta = np.array([.3, -.4])
        objective, gradient = c11.hazard_loss_gradient(beta, rows, .1)
        for k in range(2):
            delta = np.zeros(2)
            delta[k] = 1e-6
            numerical = (c11.hazard_loss_gradient(beta + delta, rows, .1)[0]
                         - c11.hazard_loss_gradient(beta - delta, rows, .1)[0]) / 2e-6
            self.assertAlmostEqual(gradient[k], numerical, delta=1e-7)
        self.assertTrue(math.isfinite(objective))
        with self.assertRaisesRegex(ValueError, "path weights"):
            c11.build_hazard_rows(
                [dataclasses.replace(examples[0], path_weight=.75), examples[1]],
                {"fit": 1.},
            )
        with self.assertRaisesRegex(ValueError, "equal path balance"):
            c11.build_hazard_rows([
                dataclasses.replace(examples[0], path_weight=.25),
                dataclasses.replace(examples[1], path_weight=.75), examples[2],
            ], {"fit": .5, "fit2": .5})
        with self.assertRaisesRegex(ValueError, "each fitted path"):
            c11.build_hazard_rows([
                dataclasses.replace(examples[0], native_field=native("other")),
                examples[1], examples[2],
            ], {"fit": .5, "fit2": .5})
        with self.assertRaisesRegex(ValueError, "roles overlap"):
            c11.RolePartition({**role_partition().ids, "evaluation": ("fit",)})
        with self.assertRaises(TypeError):
            role_partition().ids["evaluation"] = ("fit",)
        roles = c11.RolePartition({**role_partition().ids, "fitting": ("fit", "fit2")})
        fitted = c11.fit_shared_hazard(examples, {"fit": .5, "fit2": .5}, roles, .01)
        self.assertTrue(np.isfinite(fitted.beta).all())
        self.assertTrue(np.max(np.abs(fitted.beta)) <= 12.)

    def test_hazard_category_tail_identity_and_extreme_log_survival(self):
        hazards, scores = c11.hazard_scores([[1.], [1.], [1.]], [0.])
        np.testing.assert_allclose(hazards, [.5, .5, .5])
        np.testing.assert_allclose(scores, [.5, .25, .125])
        masses = c11.hazard_category_masses(hazards)
        np.testing.assert_allclose(masses, [.5, .25, .125, .125])
        np.testing.assert_allclose(c11.category_tail_scores(masses), scores)
        _, many = c11.hazard_scores(np.ones((1000, 1)), [12.])
        self.assertTrue(np.all(np.diff(many) <= 0))
        self.assertEqual(many[-1], 0.)
        rounded_h, tiny_score = c11.hazard_scores([[1.]], [48.])
        self.assertEqual(rounded_h[0], 1.)
        self.assertGreater(tiny_score[0], 0.)
        stable_masses = c11.logit_category_masses([48.])
        self.assertAlmostEqual(stable_masses[-1] / tiny_score[0], 1., delta=1e-14)
        self.assertAlmostEqual(c11.category_tail_scores(stable_masses)[0]
                               / tiny_score[0], 1., delta=1e-14)

    def test_route_proxy_fallback_strict_q_and_no_rerouting(self):
        routes = (
            c11.PathScores(self.a, [.99, .95, .80, .70]),
            c11.PathScores(self.b, [.98, .92, .91]),
        )
        chosen = c11.route_paths(routes, .90)
        self.assertEqual((chosen.selected.path.path_id, chosen.proxy_prefix), ("B", 3))
        report = c11.release_prefix(chosen, .94, self.field)
        self.assertEqual((report.path_id, report.prefix, report.question_ids),
                         ("B", 1, ("Qcontrast2",)))
        self.assertEqual(report.errors, ())
        self.assertEqual(report.union_cost, 6.)
        self.assertEqual(c11.release_prefix(chosen, .98).prefix, 0)  # strict tie
        self.assertEqual(c11.release_prefix(chosen, math.inf).prefix, 0)
        self.assertEqual(c11.release_prefix(chosen, -math.inf).prefix, 3)
        self.assertEqual(c11.route_paths((), .90), None)
        empty_report = c11.release_prefix(None, -math.inf)
        self.assertTrue(empty_report.abstained)
        self.assertEqual((empty_report.current_value, empty_report.union_cost,
                          empty_report.score), (0., 0., 1.))
        costly_tie = c11.route_paths((
            c11.PathScores(self.a, [.99, .8, .7, .6]),
            c11.PathScores(self.b, [.99, .8, .7]),
        ), .99)
        self.assertEqual(costly_tie.selected.path.path_id, "B")
        lexical_tie = c11.route_paths((
            c11.PathScores(dataclasses.replace(self.b, path_id="B2"), [.99, .8, .7]),
            c11.PathScores(dataclasses.replace(self.b, path_id="B1"), [.99, .8, .7]),
        ), .99)
        self.assertEqual(lexical_tie.selected.path.path_id, "B1")
        fallback = c11.route_paths((
            c11.PathScores(self.a, [.78, .70, .60, .50]),
            c11.PathScores(self.b, [.79, .70, .60]),
        ), .80)
        self.assertEqual((fallback.selected.path.path_id, fallback.proxy_prefix), ("B", 0))
        with self.assertRaisesRegex(ValueError, "nonincreasing"):
            c11.route_paths((c11.PathScores(self.b, [.8, .8 + 1e-13, .7]),), .80)
        self.assertEqual(c11.selected_max_bad(chosen, native(altered=True)), -math.inf)
        bad_a = c11.route_paths((routes[0],), .90)
        wrong = c11.release_prefix(bad_a, .90, native(altered=True))
        self.assertEqual(wrong.errors, ("Qinterval",))
        self.assertEqual(wrong.truth_by_question,
                         (("Qcontrast", True), ("Qinterval", False)))

    def test_calibration_first_bad_empty_family_and_infinities(self):
        # One patient has F=2, so max bad is that prefix's score, not s_1.
        route = c11.route_paths((c11.PathScores(self.a, [.99, .95, .8, .7]),), .90)
        self.assertEqual(c11.selected_max_bad(route, native(altered=True)), .95)
        self.assertEqual(c11.selected_max_bad(route, self.field), -math.inf)
        one_case = c11.CalibrationCase("cal", (), native("cal"))
        small = c11.calibrate_selected((one_case,), role_partition(), .05, .90)
        self.assertEqual((small.rank, small.q), (2, math.inf))
        ids = tuple(f"cal{i}" for i in range(19))
        cases = []
        for index, pid in enumerate(ids):
            mean = native(pid)
            path, = c11.compile_family((fixture_paths()[0],), mean, 11.)
            target = native(pid, altered=(index == 0))
            cases.append(c11.CalibrationCase(pid, (
                c11.PathScores(path, [.99, .95, .8, .7]),
            ), target))
        result = c11.calibrate_selected(cases, role_partition(ids), .05, .90)
        self.assertEqual(result.rank, 19)
        self.assertEqual(result.q, .95)
        self.assertEqual(len([x for _, x in result.scores_by_patient if x == -math.inf]), 18)
        self.assertEqual(c11.release_prefix(route, result.q).prefix, 1)
        empty = [dataclasses.replace(case, paths=()) for case in cases]
        self.assertEqual(c11.calibrate_selected(empty, role_partition(ids), .05, .90).q,
                         -math.inf)
        with self.assertRaisesRegex(ValueError, "exactly match"):
            c11.calibrate_selected(cases[:-1], role_partition(ids), .05, .90)

    def test_complete_tuning_grid_uses_correct_value_and_separate_roles(self):
        inner_ids = tuple(f"inner{i}" for i in range(19))
        roles = c11.RolePartition({
            "fitting": ("fit",),
            "tuning_inner_calibration": inner_ids,
            "tuning_evaluation": ("eval",),
            "final_calibration": ("final",),
            "evaluation": ("new",),
        })
        inner = tuple(c11.CalibrationCase(pid, (), native(pid)) for pid in inner_ids)
        eval_field = native("eval")
        eval_path, = c11.compile_family((fixture_paths()[0],), eval_field, 11.)
        informative = c11.CalibrationCase("eval", (
            c11.PathScores(eval_path, [.99, .98, .97, .96]),
        ), eval_field)
        empty = c11.CalibrationCase("eval", (), eval_field)
        settings = tuple(c11.TuningSetting(
            ridge, t, inner,
            (informative,) if (ridge, t) == (.001, .80) else (empty,),
        ) for ridge in c11.LAMBDA_GRID for t in c11.ROUTING_GRID)
        choice = c11.choose_tuning_setting(settings, roles, .05)
        self.assertEqual((choice.ridge, choice.t, choice.mean_correct_value),
                         (.001, .80, 3.5))
        tied = tuple(dataclasses.replace(setting, evaluation_cases=(empty,))
                     for setting in settings)
        tie_choice = c11.choose_tuning_setting(tied, roles, .05)
        self.assertEqual((tie_choice.ridge, tie_choice.t), (10., .99))
        with self.assertRaisesRegex(ValueError, "each frozen"):
            c11.choose_tuning_setting(settings[:-1], roles, .05)


if __name__ == "__main__":
    unittest.main()
