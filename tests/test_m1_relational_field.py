"""Deterministic numerical/information fixtures; no real expression fitting."""
import inspect
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from src.m1_relational_field import (
    RoleMetadata, ImageSites, GraphSupport, ReportBank, FittedImageMap,
    NativeSupervision, antisymmetric_tensor_features, symmetric_context,
    integrate_relations, patient_equal_row_weights, prepare_slide,
    fit_weighted_multioutput_ridge, panel_program_metric, quadratic_objective,
    fit_native_field, predict_native_field, fit_report_residual,
    predict_report_residual, residual_field, fit_same_h_native,
    fit_contextual_program, predict_contextual_program, fit_coast_matched,
    predict_coast_matched, prospective_config_grid,
    observed_report_targets, training_availability,
    clear_ridge_cache, configure_ridge_cache, ridge_cache_info,
)


def fixture():
    roles = RoleMetadata(("fit1", "fit2"), ("tune",), ("eval",))
    slides, graphs, reports, truth = [], [], [], []
    for index, (group, n) in enumerate((("fit1", 5), ("fit2", 6), ("eval", 5))):
        r = np.arange(n, dtype=float)
        x = np.column_stack((np.sin(r + index), (r + 1) ** 2 / (n + 1), np.cos(r / 2 + index)))
        neighbor = (np.roll(x, 1, axis=0) + np.roll(x, -1, axis=0)) / 2
        slides.append(ImageSites(group, x, neighbor, np.column_stack((r, r % 2))))
        edges = np.column_stack((np.arange(n - 2), np.arange(1, n - 1)))
        graphs.append(GraphSupport(n, edges, np.linspace(.5, 1.5, len(edges))))
        gamma = np.zeros((2, len(edges)))
        gamma[0, 0] = 1
        gamma[1, -1] = 1
        reports.append(ReportBank(gamma, [1, 2]))
        # Literal fixture labels, not biomedical observations or a science run.
        truth.append(NativeSupervision(group, np.column_stack((.3 + x[:, 0] - .2 * x[:, 1], -.1 + .5 * x[:, 2]))))
    fmap = FittedImageMap.fit(slides[:2], graphs[:2], roles, n_components=3, n_contexts=8)
    prepared = [prepare_slide(s, g, q, fmap, .3) for s, g, q in zip(slides, graphs, reports)]
    return roles, slides, graphs, reports, truth, fmap, prepared


class TestRelationalField(unittest.TestCase):
    def test_zero_correction_preserves_baseline_and_isolated_node(self):
        _, _, _, _, truth, _, prepared = fixture()
        slide = prepared[0]
        baseline = truth[0].expression + .2
        zeros = np.zeros((slide.integrated.shape[1], 2))
        assert_array_equal(residual_field(baseline, slide.integrated, zeros), baseline)
        assert_array_equal(slide.integrated[-1], np.zeros(slide.integrated.shape[1]))
        nonzero = np.ones_like(zeros)
        assert_array_equal(residual_field(baseline, slide.integrated, nonzero)[-1], baseline[-1])

    def test_orientation_antisymmetry_and_field_invariance(self):
        _, slides, graphs, reports, _, fmap, prepared = fixture()
        reverse_graph = GraphSupport(graphs[0].n_nodes, graphs[0].edges[:, ::-1], graphs[0].edge_weights, False)
        reverse = prepare_slide(slides[0], reverse_graph, reports[0], fmap, .3)
        normal = prepared[0]
        assert_allclose(reverse.relations, -normal.relations, atol=1e-13)
        assert_allclose(reverse.integrated, normal.integrated, atol=1e-13)
        assert_allclose(reverse.operator, -normal.operator, atol=1e-13)
        assert_allclose(reverse.direct_report, -normal.direct_report, atol=1e-12)
        ctx = symmetric_context(normal.phi, normal.neighbor, slides[0].coordinates, graphs[0].edges)
        rctx = symmetric_context(normal.phi, normal.neighbor, slides[0].coordinates, graphs[0].edges[:, ::-1])
        assert_array_equal(ctx, rctx)

    def test_graph_query_independence_and_readonly_inputs(self):
        _, slides, graphs, _, _, fmap, prepared = fixture()
        gamma = np.full((3, len(graphs[0].edges)), 1 / len(graphs[0].edges))
        changed = prepare_slide(slides[0], graphs[0], ReportBank(gamma, [1, 1, 1]), fmap, .3)
        assert_array_equal(prepared[0].integrated, changed.integrated)
        assert_array_equal(prepared[0].relations, changed.relations)
        with self.assertRaises(ValueError):
            graphs[0].edges[0, 0] = 4
        with self.assertRaises(ValueError):
            slides[0].image_features[0, 0] = 999

    def test_gamma_induced_marginals(self):
        graph = GraphSupport(4, [[0, 2], [0, 3], [1, 2], [1, 3]], [1, 1, 1, 1])
        query = ReportBank([[.1, .2, .3, .4]], [1])
        positive, negative = query.marginals(graph)
        assert_allclose(positive, [[.3, .7, 0, 0]])
        assert_allclose(negative, [[0, 0, .4, .6]])
        assert_allclose(positive - negative, query.operator(graph))
        assert_allclose(positive.sum(axis=1), 1.)
        assert_allclose(negative.sum(axis=1), 1.)
        with self.assertRaises(ValueError):
            ReportBank([[.1, .2]], [1])

    def test_patient_equal_weights_with_unequal_report_counts(self):
        groups = ("a", "a", "a", "b")
        weights = patient_equal_row_weights(groups, [1, 2, 3, 99])
        assert_allclose(weights, [1 / 12, 1 / 6, 1 / 4, 1 / 2])
        duplicated = patient_equal_row_weights(("a", "a", "a", "a", "a", "a", "b"), [1, 2, 3, 1, 2, 3, 99])
        self.assertAlmostEqual(duplicated[:6].sum(), .5)
        self.assertAlmostEqual(duplicated[-1], .5)

    def test_fit_only_preprocessing_and_role_validation(self):
        roles, slides, graphs, _, _, fmap, _ = fixture()
        changed_eval = ImageSites("eval", 10000 * slides[2].image_features, slides[2].neighborhood_features, slides[2].coordinates)
        fmap.transform(changed_eval)  # permitted image-only deployment; no refit
        repeat = FittedImageMap.fit(slides[:2], graphs[:2], roles, 3, 8)
        for name in ("image_mean", "image_scale", "components", "pc_scale", "context_centers", "context_mean"):
            assert_array_equal(getattr(fmap, name), getattr(repeat, name))
        with self.assertRaises(ValueError):
            FittedImageMap.fit(slides, graphs, roles, 3, 8)
        with self.assertRaises(ValueError):
            RoleMetadata(("a",), ("a",), ("b",))
        with self.assertRaises(ValueError):
            RoleMetadata(("a", "a"), (), ())
        self.assertLessEqual(fmap.components.shape[0], 32)
        self.assertLessEqual(len(fmap.context_centers), 8)

    def test_no_target_rna_feature_api_and_supervision_role_refusal(self):
        roles, slides, _, _, truth, _, prepared = fixture()
        for fn in (ImageSites, FittedImageMap.fit, prepare_slide, symmetric_context):
            names = set(inspect.signature(fn).parameters)
            self.assertFalse(names & {"expression", "rna", "targets", "target_rna", "counts"})
        with self.assertRaises(TypeError):
            ImageSites("fit1", slides[0].image_features, slides[0].neighborhood_features,
                       slides[0].coordinates, expression=truth[0].expression)
        with self.assertRaises(ValueError):
            fit_native_field(prepared, truth, roles, .1)

    def test_complete_graph_cgl_and_constant_context_identity(self):
        n = 4
        edges = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
        graph = GraphSupport(n, edges, np.ones(len(edges)), False)
        error = np.array([[1., 2.], [2., -3.], [-2., 1.], [4., .5]])
        centered = error - error.mean(axis=0)
        self.assertAlmostEqual(float(np.sum((graph.incidence() @ error) ** 2)), n * float(np.sum(centered ** 2)))
        phi = np.array([[0., 1.], [1., 3.], [-1., 2.], [2., -1.]])
        v = antisymmetric_tensor_features(phi, edges, np.ones((len(edges), 1)))
        rho = .7
        assert_allclose(integrate_relations(graph, v, rho), n / (n + rho) * (phi - phi.mean(axis=0)), atol=1e-12)

    def test_multioutput_program_ordinary_ridge_equivalence(self):
        rng = np.random.default_rng(101)
        d, y = rng.normal(size=(13, 5)), rng.normal(size=(13, 3))
        alpha, w = np.linspace(.1, .9, 13), np.array([.2, .3, .5])
        multi = fit_weighted_multioutput_ridge(d, y, alpha, .2)
        scalar = fit_weighted_multioutput_ridge(d, (y @ w)[:, None], alpha, .2)
        assert_allclose(multi @ w, scalar.ravel(), atol=1e-13)

    def test_panel_program_normal_equations_and_kronecker(self):
        rng = np.random.default_rng(31)
        d, target = rng.normal(size=(11, 7)), rng.normal(size=(11, 2))
        alpha, w, ridge = np.linspace(.05, .3, 11), np.array([.4, .6]), .17
        c = panel_program_metric(w)
        coefficient = fit_weighted_multioutput_ridge(d, target, alpha, ridge, c)
        kron = fit_weighted_multioutput_ridge(d, target, alpha, ridge, c, "kronecker")
        assert_allclose(coefficient, kron, atol=2e-13)
        residual = d @ coefficient - target
        gradient = 2 * d.T @ (alpha[:, None] * residual) @ c + 2 * ridge * coefficient
        assert_allclose(gradient, 0., atol=2e-13)
        independent = float(np.sum(alpha * ((residual @ w) ** 2 + np.sum(residual ** 2, axis=1) / 2)) + ridge * np.sum(coefficient ** 2))
        self.assertAlmostEqual(quadratic_objective(d, target, coefficient, alpha, ridge, c), independent)
        perturbed = coefficient + .01 * rng.normal(size=coefficient.shape)
        self.assertGreater(quadratic_objective(d, target, perturbed, alpha, ridge, c), independent)

    def test_projection_reduces_edges_but_hurts_triangle_query(self):
        graph = GraphSupport(3, [[0, 1], [1, 2], [0, 2]], [1, 1, 1], False)
        raw = np.array([[1.], [1.], [0.]])
        projected = graph.incidence() @ integrate_relations(graph, raw, 1e-10)
        assert_allclose(projected.ravel(), [1 / 3, 1 / 3, 2 / 3], atol=1e-10)
        self.assertLess(np.sum(projected ** 2), np.sum(raw ** 2))
        self.assertGreater(projected[2, 0] ** 2, raw[2, 0] ** 2)

    def test_raw_report_coupling_inconsistency_equal_marginals(self):
        graph = GraphSupport(4, [[0, 2], [1, 3], [0, 3], [1, 2]], [1, 1, 1, 1], False)
        first = ReportBank([[.5, .5, 0, 0]], [1])
        second = ReportBank([[0, 0, .5, .5]], [1])
        assert_allclose(first.operator(graph), second.operator(graph))
        phi = np.array([[0.], [1.], [2.], [4.]])
        context = (phi[graph.edges[:, 0]] - phi[graph.edges[:, 1]]) ** 2
        v = antisymmetric_tensor_features(phi, graph.edges, context)
        self.assertGreater(abs(float((first.gamma @ v - second.gamma @ v)[0, 0])), 1.)
        field = np.arange(4.)[:, None]
        assert_array_equal(first.operator(graph) @ field, second.operator(graph) @ field)

    def test_native_cgl_and_report_controls_match_declared_objectives(self):
        roles, _, _, _, truth, _, prepared = fixture()
        fit, labels = prepared[:2], truth[:2]
        w = np.array([.5, .5])
        baseline_coef = fit_native_field(fit, labels, roles, .1, centered_weight=.5)
        baselines = [predict_native_field(s, baseline_coef) for s in fit]
        for family in ("A_REPORT_RELATIONAL", "B_RAW_REPORT", "REPORT_WEIGHTED_NODE",
                       "REPORT_WEIGHTED_CONTEXTUAL_NODE", "CONTEXTUAL_DIRECT_REPORT"):
            coefficient = fit_report_residual(fit, labels, baselines, roles, w, .1, family)
            for s, f0 in zip(fit, baselines):
                prediction = predict_report_residual(s, f0, coefficient, family)
                self.assertEqual(prediction.shape, (2, 2))
                self.assertTrue(np.isfinite(prediction).all())
            if family == "A_REPORT_RELATIONAL":
                field = residual_field(baselines[0], fit[0].integrated, coefficient)
                assert_allclose(fit[0].operator @ field, predict_report_residual(fit[0], baselines[0], coefficient, family))
        anchored = fit_report_residual(fit, labels, baselines, roles, w, .1,
                                       "REPORT_WEIGHTED_CONTEXTUAL_NODE", native_weight=.3, centered_weight=1.)
        self.assertTrue(np.isfinite(anchored).all())
        for centered in (0., 1.):
            coefficient = fit_same_h_native(fit, labels, baselines, roles, .1, centered)
            self.assertEqual(coefficient.shape, (fit[0].integrated.shape[1], 2))

    def test_contextual_program_capacity_and_coast_joint_normal_equations(self):
        roles, slides, graphs, reports, truth, fmap, prepared = fixture()
        fit, labels, w = prepared[:2], truth[:2], np.array([.5, .5])
        coefficient = fit_contextual_program(fit, labels, roles, w, .1)
        self.assertEqual(predict_contextual_program(prepared[2], coefficient).shape, (2,))
        small = prepare_slide(slides[0], graphs[0], reports[0], fmap, .3, "small")
        self.assertGreater(fit[0].node_contextual.shape[1], small.node_contextual.shape[1])
        self.assertLessEqual(fit[0].direct_report.shape[1], 4096)
        coast = fit_coast_matched(fit, labels, roles, w, .1, edge_weight=.5)
        predictions = predict_coast_matched(prepared[2], coast)
        self.assertEqual(predictions.shape, (2, 2))
        # Independent direct construction of the exact joint objective/gradient.
        nrows, erows, ntarget, etarget, ngroups, egroups, ewithin = [], [], [], [], [], [], []
        for s, y in zip(fit, labels):
            x, v, b = s.node_contextual, s.relations, s.graph.incidence()
            nrows.append(np.column_stack((x, np.zeros((len(x), v.shape[1])))))
            erows.append(np.column_stack((b @ x, v)))
            ntarget.append(y.expression)
            etarget.append(b @ y.expression)
            ngroups.extend([s.group_id] * len(x))
            egroups.extend([s.group_id] * len(v))
            ewithin.extend((s.graph.edge_weights / s.graph.edge_weights.sum()).tolist())
        alpha_n = patient_equal_row_weights(ngroups, np.concatenate([np.full(s.graph.n_nodes, 1 / s.graph.n_nodes) for s in fit]))
        alpha_e = patient_equal_row_weights(egroups, ewithin)
        d, t = np.vstack(nrows + erows), np.vstack(ntarget + etarget)
        alpha = np.concatenate((alpha_n, .5 * alpha_e))
        coefficient = np.vstack((coast.node_coefficients, coast.edge_coefficients))
        gradient = d.T @ (alpha[:, None] * (d @ coefficient - t)) @ panel_program_metric(w) + .1 * coefficient
        assert_allclose(gradient, 0, atol=2e-12)

    def test_prospective_grids_are_distinct_and_bounded(self):
        families = ("RIDGE", "CGL", "A_REPORT_RELATIONAL", "SAME_H_NATIVE", "SAME_H_CENTERED",
                    "B_RAW_REPORT", "REPORT_WEIGHTED_NODE", "REPORT_WEIGHTED_CONTEXTUAL_NODE",
                    "CONTEXTUAL_PROGRAM_NODE", "CONTEXTUAL_DIRECT_REPORT", "COAST_RAW_EDGE_NATIVE")
        for family in families:
            grid = prospective_config_grid(family)
            self.assertLessEqual(len(grid), 6)
            self.assertEqual(len(grid), len({tuple(sorted(config.items())) for config in grid}))

    def test_missing_native_sites_preserve_graph_and_do_not_impute_truth(self):
        roles, _, _, _, labels, _, prepared = fixture()
        expression = np.array(labels[0].expression)
        expression[-1] = np.nan  # isolated selected site lacking a count row
        missing = NativeSupervision("fit1", expression)
        target, available = observed_report_targets(prepared[0].operator, missing)
        self.assertTrue(available.all())
        assert_allclose(target, prepared[0].operator[:, :-1] @ expression[:-1])
        self.assertTrue(np.isnan(missing.expression[-1]).all())
        coefficient = fit_native_field(prepared[:2], [missing, labels[1]], roles, .1, centered_weight=1.)
        self.assertEqual(predict_native_field(prepared[0], coefficient).shape, expression.shape)
        # Independently fit exactly the observed-site native+centered objective.
        observed = [missing, labels[1]]
        drows = [s.node_basic[y.observed_mask] for s, y in zip(prepared, observed)]
        trows = [y.expression[y.observed_mask] for y in observed]
        d = np.vstack(drows + [x - x.mean(axis=0) for x in drows])
        t = np.vstack(trows + [x - x.mean(axis=0) for x in trows])
        alpha = patient_equal_row_weights(["fit1"] * 4 + ["fit2"] * 6, [.25] * 4 + [1 / 6] * 6)
        direct = fit_weighted_multioutput_ridge(d, t, np.tile(alpha, 2), .1)
        assert_allclose(coefficient, direct, atol=1e-13)
        expression[0] = np.nan  # first report now uses an absent site
        unavailable = NativeSupervision("fit1", expression)
        target, available = observed_report_targets(prepared[0].operator, unavailable)
        assert_array_equal(available, [False, True])
        self.assertTrue(np.isnan(target[0]).all())
        self.assertTrue(np.isfinite(target[1]).all())
        with self.assertRaises(ValueError):
            NativeSupervision("fit1", [[1., np.nan], [2., 3.]])

    def test_empty_reports_and_missing_coast_edge_supervision(self):
        roles, slides, graphs, _, labels, fmap, prepared = fixture()
        empty = ReportBank(np.empty((0, len(graphs[1].edges))), np.empty(0))
        no_report_slide = prepare_slide(slides[1], graphs[1], empty, fmap, .3)
        self.assertEqual(no_report_slide.direct_report.shape[0], 0)
        self.assertEqual(no_report_slide.operator.shape, (0, graphs[1].n_nodes))
        expression = np.array(labels[0].expression)
        expression[0] = np.nan
        missing = NativeSupervision("fit1", expression)
        fit = [prepared[0], no_report_slide]
        supervision = [missing, labels[1]]
        audit = training_availability(fit, supervision)
        self.assertEqual(audit[0]["available_reports"], 1)
        self.assertEqual(audit[0]["supervised_edges"], len(graphs[0].edges) - 1)
        self.assertEqual(audit[1]["available_reports"], 0)
        baseline = [np.zeros_like(y.expression) for y in supervision]
        coefficient = fit_report_residual(fit, supervision, baseline, roles, [.5, .5], .1)
        self.assertTrue(np.isfinite(coefficient).all())
        self.assertEqual(predict_report_residual(no_report_slide, baseline[1], coefficient).shape, (0, 2))
        coast = fit_coast_matched(fit, supervision, roles, [.5, .5], .1)
        self.assertTrue(np.isfinite(coast.node_coefficients).all())
        self.assertTrue(np.isfinite(coast.edge_coefficients).all())
        self.assertEqual(predict_coast_matched(no_report_slide, coast).shape, (0, 2))

    def test_exact_decomposition_cache_targets_metrics_and_role_clear(self):
        configure_ridge_cache(2, 256 * 1024 ** 2)
        rng = np.random.default_rng(920)
        d1, d2 = rng.normal(size=(18, 37)), rng.normal(size=(18, 37))
        alpha = rng.uniform(.1, 1., 18)
        first_target = rng.normal(size=(18, 2))
        second_target = rng.normal(size=(18, 2))
        try:
            for ridge in (.01, .1, 1.):
                for d, target, c in ((d1, first_target, np.eye(2)),
                                     (d2, second_target, panel_program_metric([.3, .7]))):
                    cached = fit_weighted_multioutput_ridge(d, target, alpha, ridge, c, use_cache=True)
                    uncached = fit_weighted_multioutput_ridge(d, target, alpha, ridge, c, use_cache=False)
                    assert_allclose(cached, uncached, atol=1e-13, rtol=1e-13)
            info = ridge_cache_info()
            self.assertEqual(info["entries"], 2)
            self.assertEqual(info["misses"], 2)
            self.assertEqual(info["hits"], 4)
            self.assertLessEqual(info["bytes"], info["max_bytes"])
            changed_target = first_target + 4
            cached = fit_weighted_multioutput_ridge(d1, changed_target, alpha, .2, panel_program_metric([.8, .2]))
            uncached = fit_weighted_multioutput_ridge(d1, changed_target, alpha, .2, panel_program_metric([.8, .2]), use_cache=False)
            assert_allclose(cached, uncached, atol=1e-13, rtol=1e-13)
            self.assertEqual(ridge_cache_info()["hits"], 5)
            fit_weighted_multioutput_ridge(d1, first_target, alpha * 2, .1)
            self.assertEqual(ridge_cache_info()["misses"], 3)
            self.assertEqual(ridge_cache_info()["evictions"], 1)
            clear_ridge_cache()
            self.assertEqual(ridge_cache_info()["entries"], 0)
            self.assertEqual(ridge_cache_info()["bytes"], 0)
            self.assertEqual(ridge_cache_info()["hits"], 0)
        finally:
            configure_ridge_cache()

    def test_cache_byte_ceiling_skips_oversize_decomposition_exactly(self):
        configure_ridge_cache(2, 1)
        try:
            d = np.arange(15.).reshape(5, 3)
            target, weights = np.arange(10.).reshape(5, 2), np.ones(5)
            cached = fit_weighted_multioutput_ridge(d, target, weights, .1)
            uncached = fit_weighted_multioutput_ridge(d, target, weights, .1, use_cache=False)
            assert_allclose(cached, uncached, atol=1e-14)
            self.assertEqual(ridge_cache_info()["entries"], 0)
            self.assertEqual(ridge_cache_info()["bytes"], 0)
        finally:
            configure_ridge_cache()


if __name__ == "__main__":
    unittest.main()
