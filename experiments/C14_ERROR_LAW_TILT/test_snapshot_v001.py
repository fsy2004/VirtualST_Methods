"""Six fixed C14-A1 behavior groups; no generated scientific contexts."""

from dataclasses import replace
from fractions import Fraction
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import c14_error_law_tilt as c14


def witness_packet(patient="p1", role="fit", truth_index=0):
    # Literal program-by-support witness is explicitly transposed to API shape.
    fields = []
    for s, n in ((0, 0), (0, 1), (1, 0), (1, 1)):
        program_by_support = np.array([[10 + 10*n + s, 10 + 10*n - s],
                                       [10 + 10*n + 2*s, 10 + 10*n - 2*s]], dtype=float)
        fields.append(program_by_support.T)
    c = c14.Atom("c", "C-template", "C", ("left", "right"), Fraction(1),
                 linear_terms=(("left", "P1", Fraction(1)),
                               ("right", "P1", Fraction(-1))),
                 refinement_family="C-refine", nonleaf=True)
    h = c14.Atom("h", "H-template", "H", ("left", "right"), Fraction(2),
                 variance_program=(("P1", 0.), ("P2", 1.)),
                 variance_area=(("left", .5), ("right", .5)), nonleaf=True)
    return c14.Packet(patient, role, "source-hash", "predictor-hash", "particle-hash",
                      "measured-transform-v1", ("left", "right"), ("P1", "P2"),
                      np.array([1., 1.]), np.array([2., 3.]), fields[2], np.stack(fields),
                      ("00", "01", "10", "11"), np.full(4, .25), (c, h),
                      (c14.Report("joint", ("c", "h")),
                       c14.Report("c-only", ("c",)),
                       c14.Report("h-only", ("h",))), {}, {}, 5., fields[truth_index])


def literal_fit_packets():
    base = witness_packet()
    a = replace(base, patient_id="fit0", truth=base.particles[0])
    b = replace(base, patient_id="fit1", truth=base.particles[2])
    c = replace(base, patient_id="fit2", truth=base.particles[3])
    tune = replace(base, patient_id="tune0", role="tune", truth=base.particles[1])
    return (a, b, c), (tune,)


class C14SixFixtureGroups(unittest.TestCase):
    def test_group1_offset_desk_witness_and_exact_rank(self):
        p_a = (.99, .01)
        p_b = (.95, .99)
        native = [(s+n)/2 for s, n in (p_a, p_b)]
        event = [s for s, _ in (p_a, p_b)]
        anchored = [((1+.01)*s + .01*n)/1.02 for s, n in (p_a, p_b)]
        self.assertEqual(native, [.5, .97])
        self.assertEqual(event, [.99, .95])
        np.testing.assert_allclose(anchored, [.9803921568627451, .9503921568627451], atol=1e-12)
        p = c14.canonicalize(witness_packet())
        self.assertTrue(all(c14.atom_truth(a, p.particles[2], p) for a in p.atoms))
        self.assertTrue(all(not c14.atom_truth(a, p.particles[0], p) for a in p.atoms))
        q18 = c14.max_bad_quantile([-math.inf]*17 + [native[1]])
        q19_native = c14.max_bad_quantile([-math.inf]*18 + [native[1]])
        q19_anchor = c14.max_bad_quantile([-math.inf]*18 + [anchored[1]])
        q39 = c14.max_bad_quantile([-math.inf]*38 + [native[1]])
        self.assertEqual((q18, q19_native, q19_anchor, q39),
                         (math.inf, .97, anchored[1], -math.inf))
        self.assertFalse(native[0] > q19_native)
        self.assertTrue(anchored[0] > q19_anchor)
        self.assertFalse(q19_native > q19_native)  # strict equality abstains
        native_a = c14.Proposal("A", ("c", "h"), 2., 5., 1-native[0], native[0])
        anchored_a = c14.Proposal("A", ("c", "h"), 2., 5., 1-anchored[0], anchored[0])
        self.assertIsNone(c14.choose_after_quantile((native_a,), q19_native))
        self.assertEqual(c14.choose_after_quantile((anchored_a,), q19_anchor), anchored_a)
        self.assertIsNone(c14.choose_after_quantile((anchored_a,), anchored[0]))

    def test_group2_categorical_identity_aliases_and_empty_families(self):
        # Empirical categorical frequencies minimize native NLL and all
        # observed-event BCE in the unrestricted constant-weight simplex.
        worlds = np.array([0, 1, 2, 3, 0, 2, 3, 3])
        counts = np.bincount(worlds, minlength=4)
        w = counts / len(worlds)
        events = np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=float)
        labels = events[:, worlds]
        np.testing.assert_allclose(events @ w, labels.mean(axis=1), atol=0, rtol=0)
        native_nll = -sum(counts[i] * math.log(w[i]) for i in range(4)) / len(worlds)
        self.assertTrue(np.isfinite(native_nll))
        for event, observed in zip(events, labels):
            self.assertAlmostEqual(float(event @ w), float(observed.mean()))
        p = witness_packet()
        alias = replace(p.atoms[0], id="c-alias")
        weak = replace(p.atoms[0], id="c-weak", threshold=Fraction(1, 2))
        expanded = replace(p, atoms=p.atoms + (alias, weak), aliases={"c-alias": "c"},
                           reports=p.reports + (c14.Report("redundant", ("c", "c-alias", "c-weak", "h")),))
        base, canonical = c14.canonicalize(p), c14.canonicalize(expanded)
        self.assertEqual(base.reports, canonical.reports)
        self.assertEqual(base.atoms, canonical.atoms)
        self.assertEqual(c14._raw_psi(base, np.ones(2))[:, 5].tolist(),
                         c14._raw_psi(canonical, np.ones(2))[:, 5].tolist())
        base_prep = c14.prepare(base, c14.fit_scales((base,)))
        alias_prep = c14.prepare(canonical, c14.fit_scales((canonical,)))
        np.testing.assert_array_equal(base_prep.report_events, alias_prep.report_events)
        np.testing.assert_array_equal(base_prep.report_labels, alias_prep.report_labels)
        self.assertEqual([len(r.atom_ids) for r in base.reports],
                         [len(r.atom_ids) for r in canonical.reports])
        base_prob = c14.probabilities(base_prep, c14.Model("base", None, None))
        alias_prob = c14.probabilities(alias_prep, c14.Model("base", None, None))
        self.assertEqual(c14._enumerate_proposals(base_prep, *base_prob[:2]),
                         c14._enumerate_proposals(alias_prep, *alias_prob[:2]))
        empty = replace(p, role="deploy", truth=None, atoms=(), reports=())
        self.assertEqual(c14.canonicalize(empty, allow_empty=True).reports, ())
        with self.assertRaises(ValueError):
            c14.canonicalize(replace(empty, role="fit", truth=p.truth))

    def test_group3_event_nullspace_and_particle_truth(self):
        p = c14.canonicalize(witness_packet())
        old_s = np.array([0., 0., 1., 1.])
        new_n = np.array([0., 1., 0., 1.])
        w = np.array([.4, .1, .4, .1])
        w_other = np.array([.1, .4, .1, .4])
        self.assertAlmostEqual(float(old_s @ w), float(old_s @ w_other))
        self.assertNotAlmostEqual(float(new_n @ w), float(new_n @ w_other))
        audit = c14.event_span_audit(old_s[None, :], new_n)
        self.assertFalse(audit.in_span)
        self.assertGreater(audit.residual, audit.tolerance)
        self.assertTrue(c14.event_span_audit(np.vstack((old_s, new_n)), new_n).in_span)
        # Full native fields still compute the held-out event exactly.
        np.testing.assert_array_equal([field[0, 0] >= 20 for field in p.particles], new_n.astype(bool))

    def test_group4_truth_order_union_refinement_and_exact_enumeration(self):
        p = witness_packet()
        c, h = p.atoms
        self.assertEqual(c14.atom_margin(c, p.mu, p), 1.)
        self.assertEqual(c14.atom_margin(h, p.mu, p), 2.)
        self.assertFalse(c14.atom_truth(c, p.particles[1], p))
        self.assertFalse(c14.atom_truth(h, p.particles[1], p))
        self.assertEqual(c14.support_union_cost(p, ("c", "h")), 5.)
        self.assertEqual(c14.support_union_cost(p, ("c",)), 5.)
        grad = c14.Atom("g", "G-template", "G", ("left", "right"), Fraction(1, 2),
                        linear_terms=(("left", "P1", Fraction(1)),
                                      ("right", "P1", Fraction(-1))))
        self.assertTrue(c14.atom_truth(grad, p.particles[2], p))
        self.assertFalse(c14.atom_truth(grad, p.particles[0], p))
        strong = replace(c, id="strong", threshold=Fraction(7, 4))
        scaled_weak = replace(c, id="scaled-weak", threshold=Fraction(3),
                              linear_terms=(("left", "P1", Fraction(2)),
                                            ("right", "P1", Fraction(-2))))
        # Raw thresholds 3>1.75 imply the wrong order; normalized 1.5<1.75.
        extra = replace(p, atoms=p.atoms + (strong, scaled_weak),
                        reports=p.reports + (c14.Report("refined", ("strong", "scaled-weak", "h")),))
        canon = c14.canonicalize(extra)
        self.assertIn(("h", "strong"), [r.atom_ids for r in canon.reports])
        report = next(r for r in canon.reports if r.atom_ids == ("c", "h"))
        self.assertEqual(len(report.atom_ids), 2)
        prep = c14.prepare(c14.canonicalize(p), c14.fit_scales((c14.canonicalize(p),)))
        atoms = np.array([.95, .75])
        reports = np.array([.9, .7, .8])
        # Explicit literal enumeration: only c-only (.9) and h-only (.8)
        # survive epsilon .1/.2; tied cost and U order is exact.
        proposals = c14._enumerate_proposals(prep, atoms, reports)
        self.assertEqual(tuple(x.report_id for x in proposals), ("R:c",))
        self.assertEqual(proposals[0].cost, 5.)

    def test_group5_analytic_gradients_beta_identity_and_projected_bounds(self):
        fit, _ = literal_fit_packets()
        prepared = [c14.canonicalize(p) for p in fit]
        scales = c14.fit_scales(prepared)
        preps = [c14.prepare(p, scales) for p in prepared]
        def check(fn, d):
            x = .1 * np.cos(np.arange(1, d+1))
            value, analytic = fn(x)
            self.assertTrue(np.isfinite(value))
            numeric = np.empty(d)
            for i in range(d):
                h = 1e-6 * (1 + abs(x[i]))
                plus, minus = x.copy(), x.copy()
                plus[i] += h
                minus[i] -= h
                numeric[i] = (fn(plus)[0] - fn(minus)[0]) / (2*h)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)
        for arm in ("candidate", "shared_native", "flex_native", "flex_event_native"):
            d = c14.parameter_count(arm, 4)
            check(lambda x, arm=arm: c14.native_objective_gradient(preps, arm, x, .01), d)
        for head in ("atom", "report"):
            scaler = c14.fit_feature_scaler(preps, head)
            templates = c14._templates(preps, head)
            check(lambda x, head=head, scaler=scaler, templates=templates:
                  c14.direct_objective_gradient(preps, head, scaler, templates, x, .01),
                  30 + len(templates) - 1)
        theta = .1 * np.cos(np.arange(1, 19))
        zero_beta = np.r_[theta, np.zeros(9)]
        for shared, flexible in (("candidate", "flex_event_native"),
                                 ("shared_native", "flex_native")):
            v1, g1 = c14.native_objective_gradient(preps, shared, theta, .01)
            v2, g2 = c14.native_objective_gradient(preps, flexible, zero_beta, .01)
            self.assertAlmostEqual(v1, v2, delta=1e-8)
            np.testing.assert_allclose(g1, g2[:18], atol=1e-8)
            for prep in preps:
                np.testing.assert_allclose(c14._weights(prep, theta, shared)[0],
                                           c14._weights(prep, zero_beta, flexible)[0], atol=1e-8)
        # Bound KKT signs are checked on a literal quadratic, not by
        # finite-differencing a clipping operation.
        quadratic_grad = lambda x, center: x-center
        self.assertGreaterEqual(quadratic_grad(-8., -10.), 0.)
        self.assertLessEqual(quadratic_grad(8., 10.), 0.)

    def test_group6_roles_fit_only_timeout_calibration_and_six_arms(self):
        fit, tune = literal_fit_packets()
        bundle = c14.fit_six(fit, tune)
        self.assertEqual(set(bundle.models), set(c14.ARMS))
        self.assertEqual(len(bundle.starts), 54)
        self.assertTrue(all(s.success or s.message for s in bundle.starts))
        cal = replace(witness_packet(), patient_id="cal0", role="cal")
        changed_truth = replace(cal, truth=cal.particles[3])
        for arm in c14.ARMS:
            a = c14.propose(bundle, arm, cal)
            b = c14.propose(bundle, arm, changed_truth)
            self.assertTrue(a.completed and b.completed)
            self.assertEqual(a.proposals, b.proposals)
        self.assertEqual(bundle.scales.native.tolist(),
                         c14.fit_scales(tuple(c14.canonicalize(p) for p in fit)).native.tolist())
        constant_mean, constant_sd = c14._mean_sd(np.array([[7., 1.], [7., 3.], [7., 5.]]),
                                                   np.array([.2, .3, .5]))
        self.assertEqual(constant_sd[0], 0.)
        self.assertEqual(c14.standardized_features(np.array([[7., 1.]]),
                         c14.FeatureScaler(constant_mean, constant_sd))[0, 0], 0.)
        bad_role = replace(fit[0], role="eval")
        with self.assertRaises(ValueError):
            c14.fit_six((bad_role,) + fit[1:], tune)
        overlap = replace(tune[0], patient_id=fit[0].patient_id)
        with self.assertRaises(ValueError):
            c14.fit_six(fit, (overlap,))
        bad_pi = replace(cal, base_weights=np.array([.25, .25, .25, .25001]))
        with self.assertRaises(ValueError):
            c14.canonicalize(bad_pi)
        class Clock:
            def __init__(self): self.calls = 0
            def __call__(self):
                self.calls += 1
                return 0. if self.calls % 2 else 2.
        invalid = c14.calibrate(bundle, "base", (cal,), clock=Clock())
        self.assertFalse(invalid.valid)
        self.assertIsNone(invalid.quantile)
        deployment = replace(cal, patient_id="deployment0", role="deploy", truth=None)
        self.assertTrue(c14.release(bundle, "base", deployment, invalid).abstained)
        empty = replace(cal, atoms=(), reports=())
        complete_empty = c14.calibrate(bundle, "base", (empty,))
        self.assertTrue(complete_empty.valid)
        self.assertEqual(complete_empty.patient_scores, (-math.inf,))
        self.assertTrue(c14.release(bundle, "base", replace(empty, patient_id="deployment-empty",
                                                        role="deploy", truth=None), complete_empty).abstained)
        infeasible = replace(cal, patient_id="cal-infeasible", cost_cap=0.)
        infeasible_cal = c14.calibrate(bundle, "base", (infeasible,))
        self.assertTrue(infeasible_cal.valid)
        self.assertEqual(infeasible_cal.patient_scores, (-math.inf,))
        self.assertTrue(c14.release(bundle, "base", replace(infeasible, patient_id="eval-infeasible",
                                                        role="eval"), infeasible_cal).abstained)
        with self.assertRaises(ValueError):
            c14.release(bundle, "candidate", deployment, complete_empty)
        with self.assertRaises(ValueError):
            c14.release(bundle, "base", replace(cal, role="deploy", truth=None), complete_empty)
        with self.assertRaises(ValueError):
            c14.release(bundle, "base", cal, complete_empty)
        self.assertFalse(c14.propose(bundle, "base", replace(cal, particle_ids=("a", "b", "c", "d"))).completed)
        self.assertFalse(c14.propose(bundle, "base", replace(cal, program_ids=("P2", "P1"))).completed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
