"""Ten fixed C17-R4 literals; only the final fixture calls the optimizer."""

from pathlib import Path
from types import SimpleNamespace
import json
import unittest

import cvxpy as cp
import cvxpy.settings as cps
import numpy as np

from src.c15_nativefield_relation import (
    FIT_PATIENTS, LAMBDAS, Question, question_cost, question_scale,
    question_truth, questions_for_deployment,
)
from src.c17_split_energy_r4 import (
    NEW_ARMS, AnalyticSolveError, _blend_mean_gene_problem, _blend_nugget_gene_problem,
    _canonical_objective_data_r2, _fit_basis_standardizer,
    _joint_gene_problem, _section_features,
    _strict_backend, accept_gene_validation, apply_direct_standardizer,
    energy_congruence, fit_direct_standardizer, frobenius_energy_matrix,
    moment_matrix_from_upper, scalar_nugget_solution, select_inner_pairs, select_lambdas,
    solve_certified, split_coefficients, split_direct_features,
    split_readout, validate_objective_mapping_values, validate_original,
    validate_psd, validate_scalar_certificate, validate_tied, verify_reference_contract,
    validate_joint_original_coordinates, validate_blend_mean_original_coordinates,
)


_CASE = unittest.TestCase()
fixture_certificate_sink = None
fixture_terminal = False


def _question(family="H", n=4):
    weights = np.full(n, 1. / n)
    return Question(family, "literal", 1, np.ones(n, dtype=bool),
                    weights if family != "H" else None,
                    weights if family == "H" else None, None, 2., 8.)


def _geometry():
    region = np.repeat(np.arange(4), 2)
    return SimpleNamespace(
        role="evaluation", patient_id="P", section_id="S", gene_ids=("G",),
        target_sd_meanfit=(2.,), spot_ids=tuple(f"s{i}" for i in range(8)),
        region_index=region,
        xy_pixels=np.asarray([[0., 0.], [0., 1.], [2., 0.], [2., 1.],
                              [0., 3.], [0., 4.], [2., 3.], [2., 4.]]),
        mask_union_area_pixels2={k: float(k + 1) for k in range(1, 16)},
        mask_union_area_nominal_um2={k: float(4 * (k + 1)) for k in range(1, 16)},
    )


def _field():
    nu = np.array([1., -2., 4., 3.])
    Z = np.array([[0., 1., 0., 2.], [1., -1., 1., 0.],
                  [2., 0., -1., 1.], [3., 2., 1., -1.]])
    L = np.r_[1., Z.mean(axis=0)]
    V = Z - Z.mean(axis=0)
    alpha = np.array([.3, -.1, .2, .05, .4])
    b = np.array([.2, -.3, .1, .25])
    M = np.outer(b, b) + np.diag([.4, .7, .2, .3])
    return nu, L, V, alpha, b, M, 1.7, .15


def _rows():
    return [
        {"family": family, "xa": np.array([.1, -.2, .3, .05, .07]) * (i + 1),
         "xb": np.array([-.1, .2, .04, .08]) * (i + 1),
         "xm": np.linspace(-.2, .3, 16) * (i + 1),
         "xt": .2 * (i + 1), "y": .1 * (i - 1), "weight": 1 / 24}
        for i, family in enumerate(("C", "G", "H"))
    ]


def test_01_role_basis_scaler_exclusion_and_constant_deployment_span():
    pairs = [SimpleNamespace(deployment=SimpleNamespace(patient_id=p,
             section_id=f"s{i}")) for i, p in enumerate(FIT_PATIENTS)]
    train, held = select_inner_pairs(pairs, FIT_PATIENTS[0])
    assert {x.deployment.patient_id for x in train} == set(FIT_PATIENTS[1:])
    assert [x.deployment.patient_id for x in held] == [FIT_PATIENTS[0]]
    with _CASE.assertRaises(ValueError):
        select_inner_pairs(pairs, "evaluation_patient")
    x = np.array([[2., 1., 5., 0.], [2., 3., 5., 1.],
                  [2., 7., 5., 3.]])
    w = np.array([.25, .25, .5])
    standard = _fit_basis_standardizer(x, w)
    np.testing.assert_allclose(standard.mean, np.average(x, axis=0, weights=w))
    assert standard.constant_at_fit.tolist() == [True, False, True, False]
    np.testing.assert_allclose(standard.sd[[0, 2]], [1., 1.])
    deploy_raw = np.array([[[7., 11., 9., -2.]],
                           [[8., 12., 10., -1.]]])
    L, V, nu = _section_features(deploy_raw, np.array([[1.], [2.]]),
                                 (standard,))
    np.testing.assert_allclose(L[0, 1], 5.5)
    np.testing.assert_allclose(L[0, 3], 4.5)
    np.testing.assert_allclose(V.mean(axis=0), 0., atol=1e-12)
    assert nu.shape == (2, 1) and V.shape == (2, 1, 4)


def test_02_constant_annihilation_and_family_scale_contract():
    d = _geometry()
    q = {x.question_id: x for x in questions_for_deployment(d)}
    nu, L, V, *_ = _field()
    nu = np.tile(nu, 2)
    V = np.tile(V, (2, 1))
    for name in ("R1-R0", "GX"):
        base, xa, xb, xm, xt = split_coefficients(q[name], nu, L, V, 2.)
        np.testing.assert_allclose(xa, 0., atol=1e-12)
        np.testing.assert_allclose(xm, 0.)
        assert xt == 0. and np.isfinite(base) and np.isfinite(xb).all()
    assert question_scale(q["R0"], 2.) == 2.
    assert q["GX"].distance_pixels > 0
    np.testing.assert_allclose(question_scale(q["GX"], 2.),
                               2. / q["GX"].distance_pixels)
    _, _, gradient_shape, _, _ = split_coefficients(q["GX"], nu, L, V, 2.)
    expected = q["GX"].linear_weights @ V
    np.testing.assert_allclose(gradient_shape / question_scale(q["GX"], 2.),
                               expected * q["GX"].distance_pixels,
                               atol=1e-12)
    h_base, h_xa, _, _, _ = split_coefficients(q["WITHIN_R0"], nu, L, V, 2.)
    assert np.isfinite(h_base)
    np.testing.assert_allclose(h_xa, 0.)


def test_03_psd_covariance_identity_and_h_lower_bound():
    nu, L, V, alpha, b, M, s, tau = _field()
    q = _question()
    mean = nu + s * (L @ alpha + V @ b)
    omega = M - np.outer(b, b)
    covariance = s * s * (V @ omega @ V.T + tau * np.eye(len(nu)))
    second = np.outer(mean, mean) + covariance
    w = q.h_weights
    expected = float(w @ np.diag(second) - w @ second @ w)
    actual, parts = split_readout(q, nu, L, V, s, alpha, b, M, tau)
    np.testing.assert_allclose(actual, expected, atol=1e-12)
    np.testing.assert_allclose(sum(parts.values()), actual, atol=1e-12)
    assert parts["structured"] >= -1e-12 and parts["nugget"] >= 0
    assert actual + 1e-12 >= parts["h_mean"]
    validate_psd(b, M, tau)
    deterministic, _ = split_readout(q, nu, L, V, s, alpha, b,
                                      np.outer(b, b), 0.)
    np.testing.assert_allclose(deterministic, question_truth(q, mean)[0],
                               atol=1e-12)
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        validate_psd(b, np.zeros((4, 4)), tau)


def test_04_native_readout_and_union_identity():
    d = _geometry()
    q = {x.question_id: x for x in questions_for_deployment(d)}
    nu, L, V, alpha, b, M, s, tau = _field()
    nu = np.tile(nu, 2)
    V = np.tile(V, (2, 1))
    mean = nu + s * (L @ alpha + V @ b)
    for name in ("R0", "R1", "R1-R0", "GX"):
        predicted, _ = split_readout(q[name], nu, L, V, s, alpha, b, M, tau)
        np.testing.assert_allclose(predicted, question_truth(q[name], mean)[0],
                                   atol=1e-12)
    union_support = np.isin(d.region_index, (0, 1))
    union = Question("C", "R01", 3, union_support,
                     union_support.astype(float) / union_support.sum(), None,
                     None, d.mask_union_area_pixels2[3],
                     d.mask_union_area_nominal_um2[3])
    union_value = split_readout(union, nu, L, V, s, alpha, b, M, tau)[0]
    first = split_readout(q["R0"], nu, L, V, s, alpha, b, M, tau)[0]
    second = split_readout(q["R1"], nu, L, V, s, alpha, b, M, tau)[0]
    contrast = split_readout(q["R1-R0"], nu, L, V, s, alpha, b, M, tau)[0]
    np.testing.assert_allclose(union_value, (first + second) / 2, atol=1e-12)
    np.testing.assert_allclose(contrast, second - first, atol=1e-12)
    assert question_cost(union)["native_spot_count"] == 4


def test_05_tied_level_shape_span_and_constraint():
    nu, L, V, _, b, M, s, tau = _field()
    alpha = np.r_[.4, b]
    validate_tied(alpha, b)
    Z = V + L[None, 1:]
    mean = nu + s * (alpha[0] + Z @ b)
    for family in ("C", "H"):
        q = _question(family)
        value, _ = split_readout(q, nu, L, V, s, alpha, b,
                                 np.outer(b, b), 0.)
        np.testing.assert_allclose(value, question_truth(q, mean)[0],
                                   atol=1e-12)
    with _CASE.assertRaisesRegex(RuntimeError, "tied original equality"):
        validate_tied(alpha + np.array([0., 0., 1e-3, 0., 0.]), b)
    lam = cp.Parameter(nonneg=True, value=.1)
    problem, gamma, beta, _, _, _, _, _ = _joint_gene_problem(
        _rows(), energy_congruence(np.eye(5), np.eye(4)),
        lam, "TIED_LEVEL_SHAPE_TRACE")
    assert problem.is_dcp() and gamma.shape == (5,) and beta.shape == (4,)
    assert any(str(constraint).find("==") >= 0 for constraint in problem.constraints)


def test_06_native_energy_trace_and_frobenius_cross_terms():
    L1, L2 = np.array([1., .2, -.4, .1, 0.]), np.array([1., -.3, .2, .4, 0.])
    V1 = np.array([[1., .2, 0., 0.], [-1., -.2, 0., 0.]])
    V2 = np.array([[.3, 1., 0., 0.], [-.3, -1., 0., 0.]])
    weights = (.4, .6)
    R = sum(w * np.outer(L, L) for w, L in zip(weights, (L1, L2)))
    Q = sum(w * (V.T @ V) / len(V) for w, V in zip(weights, (V1, V2)))
    R_e = R + 1e-6 * np.eye(5)
    Q_e = Q + 1e-6 * np.eye(4)
    assert np.linalg.eigvalsh(R_e)[0] > 0 and np.linalg.eigvalsh(Q_e)[0] > 0
    np.testing.assert_allclose(Q_e[2, 2], 1e-6, atol=1e-12)
    alpha = np.array([.2, -.1, .3, .4, .5])
    b = np.array([.1, -.2, .4, .3])
    M = np.array([[1.2, .2, .1, 0.], [.2, 1.1, .3, .1],
                  [.1, .3, .9, .2], [0., .1, .2, .8]])
    expected_level = sum(w * (L @ alpha) ** 2
                         for w, L in zip(weights, (L1, L2))) + 1e-6 * alpha @ alpha
    expected_shape = sum(w * np.mean((V @ b) ** 2)
                         for w, V in zip(weights, (V1, V2))) + 1e-6 * b @ b
    np.testing.assert_allclose(alpha @ R_e @ alpha, expected_level, atol=1e-12)
    np.testing.assert_allclose(b @ Q_e @ b, expected_shape, atol=1e-12)
    np.testing.assert_allclose(np.trace(Q_e @ M),
                               sum(w * np.mean(np.einsum("ni,ij,nj->n", V, M, V))
                                   for w, V in zip(weights, (V1, V2))) +
                               1e-6 * np.trace(M), atol=1e-12)
    gram = frobenius_energy_matrix(Q_e)
    packed = M[np.triu_indices(4)]
    np.testing.assert_allclose(packed @ gram @ packed,
                               np.trace(Q_e @ M @ Q_e @ M), atol=1e-11)
    assert np.count_nonzero(np.triu(gram, 1)) > 0
    assert abs(packed @ gram @ packed - np.sum(np.diag(gram) * packed ** 2)) > 1e-4
    energy = energy_congruence(R_e, Q_e)
    for name in ("R", "Q"):
        evidence = energy.diagnostics[name]
        assert evidence["minimum_eigenvalue"] > 0
        assert evidence["maximum_eigenvalue"] >= evidence["minimum_eigenvalue"]
        assert evidence["root_reconstruction_relative_error"] <= 1e-7
        assert evidence["root_inverse_identity_error"] <= 1e-7
    np.testing.assert_allclose(energy.R_root @ energy.R_root, R_e, atol=1e-7)
    np.testing.assert_allclose(energy.Q_root @ energy.Q_root, Q_e, atol=1e-7)
    np.testing.assert_allclose(energy.R_root @ energy.R_inv_root, np.eye(5), atol=1e-7)
    np.testing.assert_allclose(energy.Q_root @ energy.Q_inv_root, np.eye(4), atol=1e-7)
    M_psd = np.outer(b, b) + np.diag([.5, .4, .3, .2])
    gamma, beta, W = energy.to_solver(alpha, b, M_psd)
    recovered = energy.to_original(gamma, beta, W)
    for actual, expected in zip(recovered, (alpha, b, M_psd)):
        np.testing.assert_allclose(actual, expected, atol=1e-7)
    K_original = np.block([[np.ones((1, 1)), b[None, :]],
                           [b[:, None], M_psd]])
    K_solver = np.block([[np.ones((1, 1)), beta[None, :]],
                         [beta[:, None], W]])
    np.testing.assert_allclose(K_solver,
                               np.block([[np.ones((1, 1)), np.zeros((1, 4))],
                                         [np.zeros((4, 1)), energy.Q_root]]) @
                               K_original @
                               np.block([[np.ones((1, 1)), np.zeros((1, 4))],
                                         [np.zeros((4, 1)), energy.Q_root]]),
                               atol=1e-7)
    assert np.linalg.eigvalsh(K_original)[0] >= -1e-10
    assert np.linalg.eigvalsh(K_solver)[0] >= -1e-10
    with _CASE.assertRaisesRegex(ValueError, "STOP_INVALID"):
        energy_congruence(R_e, np.diag([1., 1., 0., 1.]))


def test_07_canonical_original_mapping_and_old_penalty_rejection():
    rows = _rows()
    R_e = np.diag([1., 1.2, 1.4, 1.6, 1.8])
    Q_e = np.array([[1.4, .2, .1, 0.], [.2, 1.3, .1, 0.],
                    [.1, .1, 1.2, .1], [0., 0., .1, 1.1]])
    alpha_value = np.array([.2, -.1, .3, .05, .4])
    b_value = np.array([-.1, .2, .15, .3])
    M_value = np.outer(b_value, b_value) + np.eye(4)
    congruence = energy_congruence(R_e, Q_e)
    for arm in ("C17_SPLIT_ENERGY", "TIED_LEVEL_SHAPE_TRACE",
                "SPLIT_ENERGY_FROBENIUS"):
        lam = cp.Parameter(nonneg=True, value=.1)
        problem, gamma, beta, w, W, tau, epis, penalty = \
            _joint_gene_problem(rows, congruence, lam, arm)
        assert problem.is_dcp() and len(epis) == 1
        a = np.r_[alpha_value[0], b_value] if arm == "TIED_LEVEL_SHAPE_TRACE" else alpha_value
        gamma_value, beta_value, W_value = congruence.to_solver(a, b_value, M_value)
        t = epis[0][1]
        gamma.value = gamma_value
        beta.value = beta_value
        w.value = W_value[np.triu_indices(4)]
        tau.value = .2
        residual = np.array([row["xa"] @ a + row["xb"] @ b_value +
                             row["xm"] @ M_value.reshape(-1) + row["xt"] * .2 -
                             row["y"] for row in rows])
        t.value = np.abs(residual)
        np.testing.assert_allclose(W.value, W_value, atol=1e-12)
        original = congruence.to_original(gamma.value, beta.value, W.value)
        for actual, expected in zip(original, (a, b_value, M_value)):
            np.testing.assert_allclose(actual, expected, atol=1e-12)
        validate_psd(original[1], original[2], .2)
        if arm == "TIED_LEVEL_SHAPE_TRACE":
            validate_tied(original[0], original[1])
        data, _, inverse = problem.get_problem_data(cp.CLARABEL,
                                                    solver_opts={"max_threads": 1})
        assert cps.P in data
        record, P, c, offset = _canonical_objective_data_r2(
            data, inverse,
            context={"phase": "science", "arm": arm, "stage": "joint"},
            problem=problem)
        assert record["P_interpretation"] == "supplied_quadratic"
        program = data[cps.PARAM_PROB]
        by_id = {gamma.id: gamma_value, beta.id: beta_value, w.id: w.value,
                 tau.id: np.array([.2]), t.id: t.value}
        assert set(program.var_id_to_col) == set(by_id)
        x = np.zeros(program.x.size)
        for variable in program.variables:
            start = program.var_id_to_col[variable.id]
            x[start:start + variable.size] = np.asarray(
                by_id[variable.id]).reshape(-1, order="F")
        canonical = float(.5 * x @ P @ x + c @ x + offset)
        if arm == "SPLIT_ENERGY_FROBENIUS":
            matrix_energy = float(np.trace(Q_e @ M_value @ Q_e @ M_value))
            upper_r, upper_c = np.triu_indices(4)
            upper_weights = np.where(upper_r == upper_c, 1., 2.)
            np.testing.assert_allclose(np.dot(upper_weights, w.value ** 2),
                                       np.sum(W_value * W_value), atol=1e-12)
            np.testing.assert_allclose(np.sum(W_value * W_value),
                                       matrix_energy, atol=1e-12)
            original_energy = (a @ R_e @ a + b_value @ Q_e @ b_value +
                               matrix_energy + .2 ** 2)
        else:
            original_energy = a @ R_e @ a + np.trace(Q_e @ M_value) + .2
        manual = float(8 * sum(row["weight"] * abs(value)
                               for row, value in zip(rows, residual)) +
                       .1 * original_energy)
        np.testing.assert_allclose(canonical, manual, atol=1e-10)
        np.testing.assert_allclose(problem.objective.value, manual, atol=1e-10)
        np.testing.assert_allclose(penalty.value, .1 * original_energy,
                                   atol=1e-10)
        np.testing.assert_allclose(epis[0][1].value, np.abs(residual),
                                   atol=1e-12)
        original_check = validate_joint_original_coordinates(
            rows, congruence, arm, .1, gamma.value, beta.value, W.value,
            .2, float(problem.objective.value), canonical, epis)
        np.testing.assert_allclose(original_check["original_backend_objective"],
                                    manual, atol=1e-10)
        np.testing.assert_allclose(original_check["original_unit_gene_objective"],
                                    manual / 8, atol=1e-10)
        assert np.max(np.abs(residual)) > 1e-4
        t_value = epis[0][1].value.copy()
        epis[0][1].value = np.zeros_like(t_value)
        with _CASE.assertRaisesRegex(RuntimeError,
                                     "STOP_INVALID_OBJECTIVE_MAPPING: original epigraph"):
            validate_joint_original_coordinates(
                rows, congruence, arm, .1, gamma.value, beta.value, W.value,
                .2, float(problem.objective.value), canonical, epis)
        epis[0][1].value = t_value
        mapping = {"raw_primal": canonical - offset, "raw_dual": canonical - offset,
                   "canonical_without_offset": canonical - offset,
                   "canonical_plus_offset": canonical,
                   "chain_inverted_objective": canonical,
                   "reconstructed_expression_objective": manual,
                   "original_unit_scale": 8,
                   "mapped_original_unit_objective": canonical / 8}
        validate_objective_mapping_values(mapping)
        missing_matrix = (.1 * float(np.trace(Q_e @ M_value @ Q_e @ M_value))
                          if arm == "SPLIT_ENERGY_FROBENIUS" else
                          .1 * float(np.trace(Q_e @ M_value)))
        old_mapped = canonical - missing_matrix
        altered = {"raw_primal": old_mapped - offset,
                   "raw_dual": old_mapped - offset,
                   "canonical_without_offset": old_mapped - offset,
                   "canonical_plus_offset": old_mapped,
                   "chain_inverted_objective": old_mapped,
                   "reconstructed_expression_objective": manual,
                   "original_unit_scale": 8,
                   "mapped_original_unit_objective": old_mapped / 8}
        with _CASE.assertRaisesRegex(RuntimeError, "STOP_INVALID_OBJECTIVE_MAPPING"):
            validate_objective_mapping_values(altered)
        with _CASE.assertRaisesRegex(RuntimeError, "STOP_INVALID_OBJECTIVE_MAPPING"):
            validate_joint_original_coordinates(
                rows, congruence, arm, .1, gamma.value, beta.value, W.value,
                .2, float(problem.objective.value), old_mapped, epis)
    # Production blend nugget is affine: CVXPY intentionally omits P, while
    # Clarabel uses a zero sparse P. Canonicalization here does not solve.
    lam = cp.Parameter(nonneg=True, value=.1)
    lp, nugget, target, epis, penalty = _blend_nugget_gene_problem(rows, lam)
    weights = np.array([24 * rows[2]["weight"]])
    h = np.array([rows[2]["xt"]])
    y = np.array([rows[2]["y"]])
    scalar = scalar_nugget_solution(weights, h, y, .1)
    assert scalar["method"] == "lower_weighted_median"
    assert scalar["status_label"] == "closed_form" and not scalar["backend_called"]
    np.testing.assert_allclose(scalar["tau"], y[0] / h[0], atol=1e-12)
    np.testing.assert_allclose(scalar["original_unit_stage_objective"],
                               scalar["primal_objective"] / 8, atol=1e-12)
    assert scalar["relative_primal_dual_gap"] <= 1e-7
    target.value = y
    nugget.value = scalar["tau"]
    epigraph = epis[0][1]
    epigraph.value = np.asarray(scalar["t"])
    assert lp.objective.expr.is_affine()
    data, _, inverse = lp.get_problem_data(cp.CLARABEL,
                                           solver_opts={"max_threads": 1})
    assert cps.P not in data
    context = {"phase": "science", "arm": "SPLIT_FIELD_BLEND_NUGGET",
               "stage": "nugget"}
    record, P, c, offset = _canonical_objective_data_r2(
        data, inverse, context=context, problem=lp)
    assert record["P_interpretation"] == "implicit_zero_for_affine_blend_nugget"
    assert record["P_shape"] == [c.size, c.size]
    assert record["P_row"] == record["P_col"] == record["P_data"] == []
    assert P.shape == (c.size, c.size) and P.nnz == 0
    np.testing.assert_allclose(record["c"], c, atol=0.)
    np.testing.assert_allclose(record["OFFSET"], offset, atol=0.)
    program = data[cps.PARAM_PROB]
    by_id = {nugget.id: np.array([scalar["tau"]]), epigraph.id: epigraph.value}
    assert set(program.var_id_to_col) == set(by_id)
    x = np.zeros(program.x.size)
    for variable in program.variables:
        start = program.var_id_to_col[variable.id]
        x[start:start + variable.size] = np.asarray(
            by_id[variable.id]).reshape(-1, order="F")
    canonical = float(.5 * x @ P @ x + c @ x + offset)
    manual = scalar["primal_objective"]
    np.testing.assert_allclose(canonical, manual, atol=1e-12)
    np.testing.assert_allclose(lp.objective.value, manual, atol=1e-12)
    mapping = {"raw_primal": canonical - offset,
               "raw_dual": canonical - offset,
               "canonical_without_offset": canonical - offset,
               "canonical_plus_offset": canonical,
               "chain_inverted_objective": canonical,
               "reconstructed_expression_objective": manual,
               "original_unit_scale": 8,
               "mapped_original_unit_objective": manual / 8}
    validate_objective_mapping_values(mapping)
    with _CASE.assertRaisesRegex(RuntimeError, "STOP_INVALID_OBJECTIVE_MAPPING"):
        _canonical_objective_data_r2(data, inverse,
                                     context={**context, "stage": "mean"},
                                     problem=lp)
    nonaffine = cp.Problem(cp.Minimize(cp.square(cp.Variable())))
    with _CASE.assertRaisesRegex(RuntimeError, "STOP_INVALID_OBJECTIVE_MAPPING"):
        _canonical_objective_data_r2(data, inverse, context=context,
                                     problem=nonaffine)


def test_08_truth_reference_and_evaluation_role_boundary():
    d = _geometry()
    y = np.arange(8, dtype=float)[:, None]
    y[0, 0] = np.nan
    pair = SimpleNamespace(deployment=d, truth=SimpleNamespace(y=y))
    arms = ("A", "B")
    rows = []
    for q in questions_for_deployment(d):
        truth = question_truth(q, y)[0]
        scale = question_scale(q, 2.)
        available = bool(np.isfinite(truth))
        for arm in arms:
            error = abs(1. - truth) if available else None
            rows.append({"role": d.role, "patient_id": d.patient_id,
                         "section_id": d.section_id, "gene_id": "G",
                         "family": q.family, "question_id": q.question_id,
                         "arm": arm, "truth_available": available,
                         "truth_native": float(truth) if available else None,
                         "prediction_native": 1.,
                         "absolute_error_native": float(error) if available else None,
                         "normalized_absolute_error": float(error / scale)
                         if available else None, "error_scale": scale,
                         **question_cost(q)})
    receipt = verify_reference_contract(rows, [pair], arms)
    assert receipt["verified_rows"] == 26
    assert receipt["verified_question_gene_keys"] == 13
    wrong = [dict(row) for row in rows]
    wrong[0]["truth_available"] = not wrong[0]["truth_available"]
    with _CASE.assertRaisesRegex(ValueError, "STOP_INVALID"):
        verify_reference_contract(wrong, [pair], arms)
    wrong = [dict(row) for row in rows]
    wrong[0]["union_area_pixels2"] += 1.
    with _CASE.assertRaisesRegex(ValueError, "STOP_INVALID"):
        verify_reference_contract(wrong, [pair], arms)


def test_09_control_tuning_and_backend_status_contracts():
    scores = {arm: {lam: [{"equal_family": .2 +
                              (0. if lam == 1. else 5e-11 if lam == .1 else .1)}]
                    for lam in LAMBDAS} for arm in NEW_ARMS}
    selected = select_lambdas(scores)
    assert selected == {arm: 1. for arm in NEW_ARMS}
    near = SimpleNamespace(status="AlmostSolved", r_prim=2e-8, r_dual=3e-8,
                           obj_val=1., obj_val_dual=1. - 4e-8, iterations=1,
                           solve_time=0., x=[0.], z=[0.], s=[0.])
    assert _strict_backend(near, SimpleNamespace(status="optimal_inaccurate"))[
        "status_label"] == "approximate-status"
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        _strict_backend(near, SimpleNamespace(status="optimal"))
    near.status = "MaxIterations"
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        _strict_backend(near, SimpleNamespace(status="optimal_inaccurate"))
    near.status, near.r_prim = "AlmostSolved", 1e-5
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        _strict_backend(near, SimpleNamespace(status="optimal_inaccurate"))
    rows = _rows()
    lam = cp.Parameter(nonneg=True, value=.1)
    R_e = np.diag([1., 1.2, 1.4, 1.6, 1.8])
    Q_e = np.array([[1.4, .2, .1, 0.], [.2, 1.3, .1, 0.],
                    [.1, .1, 1.2, .1], [0., 0., .1, 1.1]])
    energy = energy_congruence(R_e, Q_e)
    mean, gamma, beta, mean_epis, mean_penalty = _blend_mean_gene_problem(
        rows, energy, lam)
    nugget, tau, target, h_epis, h_penalty = _blend_nugget_gene_problem(rows, lam)
    alpha_value = np.array([.2, -.1, .3, .05, .4])
    b_value = np.array([-.1, .2, .15, .3])
    gamma.value = energy.R_root @ alpha_value
    beta.value = energy.Q_root @ b_value
    tau.value = .2
    target.value = np.array([0.])
    mean_residual = np.array([row["xa"] @ alpha_value + row["xb"] @ b_value -
                              row["y"] for row in rows if row["family"] in ("C", "G")])
    mean_epis[0][1].value = np.abs(mean_residual)
    h_epis[0][1].value = np.ones(1)
    mean_manual = float(12 * sum(row["weight"] * abs(value)
                                 for row, value in zip(rows[:2], mean_residual)) +
                        .1 * (alpha_value @ R_e @ alpha_value +
                              b_value @ Q_e @ b_value))
    np.testing.assert_allclose(mean.objective.value, mean_manual, atol=1e-12)
    np.testing.assert_allclose(nugget.objective.value, 1.02, atol=1e-12)
    np.testing.assert_allclose(mean_penalty.value,
                               .1 * (alpha_value @ R_e @ alpha_value +
                                     b_value @ Q_e @ b_value), atol=1e-12)
    np.testing.assert_allclose(h_penalty.value, .02, atol=1e-12)
    data, _, inverse = mean.get_problem_data(cp.CLARABEL,
                                             solver_opts={"max_threads": 1})
    record, P, c, offset = _canonical_objective_data_r2(
        data, inverse,
        context={"phase": "science", "arm": "SPLIT_FIELD_BLEND_NUGGET",
                 "stage": "mean"}, problem=mean)
    assert record["P_interpretation"] == "supplied_quadratic"
    epigraph = mean_epis[0][1]
    by_id = {gamma.id: gamma.value, beta.id: beta.value,
             epigraph.id: epigraph.value}
    program = data[cps.PARAM_PROB]
    assert set(program.var_id_to_col) == set(by_id)
    x = np.zeros(program.x.size)
    for variable in program.variables:
        start = program.var_id_to_col[variable.id]
        x[start:start + variable.size] = np.asarray(
            by_id[variable.id]).reshape(-1, order="F")
    canonical = float(.5 * x @ P @ x + c @ x + offset)
    np.testing.assert_allclose(canonical, mean_manual, atol=1e-12)
    np.testing.assert_allclose(mean_epis[0][1].value,
                               np.abs(mean_residual), atol=1e-12)
    mean_check = validate_blend_mean_original_coordinates(
        rows, energy, .1, gamma.value, beta.value,
        float(mean.objective.value), canonical, mean_epis)
    np.testing.assert_allclose(mean_check["original_backend_objective"],
                               mean_manual, atol=1e-12)
    np.testing.assert_allclose(mean_check["original_unit_gene_stage_objective"],
                                mean_manual / 8, atol=1e-12)
    # The scalar control is checked without a fixture-stage backend call.
    flat = scalar_nugget_solution([1.], [1.], [2.], 1.)
    assert flat["tau"] == flat["lower_weighted_median"] == 0.
    np.testing.assert_allclose(flat["weighted_mass_total"], 2., atol=0.)
    np.testing.assert_allclose(flat["primal_objective"], 2., atol=1e-12)
    np.testing.assert_allclose(abs(1. - 2.) + 1., flat["primal_objective"],
                               atol=1e-12)
    assert flat["tie_rule"] == "smallest_nonnegative_minimizer"
    boundary_weights = np.array([2., 1., .5, 0.])
    boundary_h = np.array([0., 1., 0., 3.])
    boundary_y = np.array([-3., -1., 2., 4.])
    boundary = scalar_nugget_solution(boundary_weights, boundary_h, boundary_y, .5)
    assert boundary["tau"] == 0. and boundary["h_zero_rows"] == 2
    assert boundary["zero_weight_rows"] == 1
    assert boundary["lower_weighted_median"] < 0.
    np.testing.assert_allclose(boundary["primal_objective"], 8., atol=1e-12)
    np.testing.assert_allclose(boundary["dual_objective"], 8., atol=1e-12)
    np.testing.assert_allclose(boundary["t"], [3., 1., 2., 4.], atol=1e-12)
    assert boundary["relative_primal_dual_gap"] <= 1e-7
    validated = validate_scalar_certificate(boundary_weights, boundary_h,
                                            boundary_y, .5, boundary)
    np.testing.assert_allclose(validated["original_unit_stage_objective"],
                               1., atol=1e-12)
    all_zero_h = scalar_nugget_solution([1., 2.], [0., 0.], [3., -1.], .1)
    assert all_zero_h["tau"] == 0. and all_zero_h["h_zero_rows"] == 2
    np.testing.assert_allclose(all_zero_h["primal_objective"], 5., atol=1e-12)
    with _CASE.assertRaisesRegex(AnalyticSolveError, "STOP_INVALID") as bad_h:
        scalar_nugget_solution([1.], [-1.], [2.], .1)
    assert bad_h.exception.certificate["backend_called"] is False
    with _CASE.assertRaisesRegex(AnalyticSolveError, "STOP_INVALID"):
        scalar_nugget_solution([1.], [np.nan], [2.], .1)
    with _CASE.assertRaisesRegex(AnalyticSolveError, "UNCERTAIN_COMPUTATION") as bad_dual:
        validate_scalar_certificate(boundary_weights, boundary_h, boundary_y,
                                    .5, {**boundary, "u": [10., 1., -.5, 0.]})
    assert bad_dual.exception.certificate["max_dual_bound_violation"] > 0
    with _CASE.assertRaisesRegex(AnalyticSolveError, "UNCERTAIN_COMPUTATION") as bad_t:
        validate_scalar_certificate(boundary_weights, boundary_h, boundary_y,
                                    .5, {**boundary, "t": [0., 0., 0., 0.]})
    assert bad_t.exception.certificate["max_epigraph_violation"] > 0
    nonoptimal = {**boundary, "tau": 1., "t": [3., 2., 2., 1.],
                  "residual": [3., 2., -2., -1.],
                  "primal_objective": 9.5,
                  "original_unit_stage_objective": 9.5 / 8}
    with _CASE.assertRaisesRegex(AnalyticSolveError, "UNCERTAIN_COMPUTATION") as bad_primal:
        validate_scalar_certificate(boundary_weights, boundary_h, boundary_y,
                                    .5, nonoptimal)
    assert bad_primal.exception.certificate["max_epigraph_violation"] == 0.
    assert bad_primal.exception.certificate["absolute_primal_dual_gap"] > 1.
    assert bad_primal.exception.certificate["complementarity"] > 1.
    nu, L, V, *_ = _field()
    assert len(split_direct_features(_question("C"), nu, L, V, 2.)) == 11
    assert len(split_direct_features(_question("H"), nu, L, V, 2.)) == 17
    direct = fit_direct_standardizer(np.array([[1., 2., 5.], [1., 4., 5.]]),
                                     np.array([.5, .5]))
    assert not direct.constant_at_fit[0] and direct.sd[0] == 1.
    assert direct.constant_at_fit[2] and direct.sd[2] == 1.
    np.testing.assert_allclose(apply_direct_standardizer([[1., 6., 7.]], direct)[0, 2],
                               2.)
    config = json.loads((Path(__file__).resolve().parents[1] / "experiments" /
                         "C17_SPLIT_ENERGY_R4" / "execution_config.json").read_text(
                             encoding="utf-8"))
    assert config["objective_mapping"]["backend_scale_by_arm"] == {
        **{arm: 8 for arm in NEW_ARMS}, "TINY_PSD": 1}
    assert config["objective_mapping"]["blend_stage_backend_scale"] == {
        "mean": 8, "nugget": 8}


def test_10_one_tiny_known_optimum_psd_backend_solve():
    alpha = cp.Variable()
    b = cp.Variable(2)
    _, M, _ = moment_matrix_from_upper(2)
    tau = cp.Variable(nonneg=True)
    K = cp.bmat([[np.ones((1, 1)), cp.reshape(b, (1, 2), order="C")],
                 [cp.reshape(b, (2, 1), order="C"), M]])
    objective = cp.abs(b[0]) + cp.abs(b[1]) + cp.square(alpha) + cp.trace(M) + tau
    problem = cp.Problem(cp.Minimize(objective), [K >> 0, M - np.eye(2) >> 0])
    certificate = solve_certified(
        problem, {"max_iter": 200, "tol_gap_abs": 1e-8, "tol_gap_rel": 1e-8,
                  "tol_feas": 1e-8, "max_threads": 1},
        {"phase": "fixture", "role": "literal", "arm": "TINY_PSD",
         "lambda": None, "gene_index": None, "gene_id": None,
         "stage": "backend"})
    assert fixture_certificate_sink is not None
    fixture_certificate_sink(certificate)
    assert certificate["status_label"] in ("full-status", "approximate-status")
    assert certificate["r_prim"] <= 1e-7 and certificate["r_dual"] <= 1e-7
    assert certificate["scaled_primal_dual_gap"] <= 1e-7
    assert len(certificate["raw_x"]) and len(certificate["raw_z"]) and len(certificate["raw_s"])
    validate_original(problem, (), objective,
                      certificate["objective_mapping"]["canonical_plus_offset"])
    validate_psd(b.value, M.value, float(tau.value))
    assert np.linalg.eigvalsh(M.value - np.eye(2))[0] >= -1e-7
    np.testing.assert_allclose(b.value, np.zeros(2), atol=1e-6)
    np.testing.assert_allclose(alpha.value, 0., atol=1e-6)
    np.testing.assert_allclose(M.value, np.eye(2), atol=1e-6)
    np.testing.assert_allclose(tau.value, 0., atol=1e-6)
    np.testing.assert_allclose(problem.value, 2., atol=1e-6)
    accept_gene_validation(certificate)
    global fixture_terminal
    fixture_terminal = True
