"""Ten fixed C16-R4 literals; one tiny backend call, no work on import."""

import math
from types import SimpleNamespace
import unittest

import cvxpy as cp
import cvxpy.settings as cps
import numpy as np

from src.c15_nativefield_relation import (
    FIT_PATIENTS, Question, fit_bandwidth, fit_standardizer,
    apply_standardizer, question_cost, question_scale, question_truth,
    questions_for_deployment,
)
from src.c16_common_moments_r4 import (
    _moment_gene_problem, _strict_backend, accept_gene_validation,
    apply_direct_standardizer, direct_features,
    fit_direct_standardizer, moment_coefficients, moment_readout,
    moment_matrix_from_upper, reassemble_gene_order, scale_separable_gene_objective,
    select_inner_pairs, solve_certified, validate_original, validate_psd,
    validate_objective_mapping_values, verify_reference_contract,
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


def test_01_native_mean_second_moment_readout_matches_independent_algebra():
    mu = np.array([1., -2., 4., 3.])
    B = np.array([[1., -1.], [1., 2.], [1., 0.], [1., 3.]])
    b = np.array([.2, -.3])
    M = np.outer(b, b) + np.diag([.4, .7])
    s, tau = 1.7, .15
    mean = mu + s * B @ b
    second = (np.outer(mu, mu) + s * np.outer(mu, B @ b) +
              s * np.outer(B @ b, mu) + s * s * B @ M @ B.T +
              s * s * tau * np.eye(len(mu)))
    w = np.full(4, .25)
    h_expected = float(w @ np.diag(second) - w @ second @ w)
    h, components = moment_readout(_question(), mu, B, s, b, M, tau)
    np.testing.assert_allclose(h, h_expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sum(components.values()), h, rtol=0, atol=1e-12)
    c, _ = moment_readout(_question("C"), mu, B, s, b, M, tau)
    np.testing.assert_allclose(c, w @ mean, rtol=0, atol=1e-12)


def test_02_one_tiny_actual_psd_backend_solve_and_rejection_branches():
    b = cp.Variable(2)
    v, M, weights = moment_matrix_from_upper(2)
    tau = cp.Variable(nonneg=True)
    K = cp.bmat([[np.ones((1, 1)), cp.reshape(b, (1, 2), order="C")],
                 [cp.reshape(b, (2, 1), order="C"), M]])
    # ||M-I||_F^2 written in the same free v coordinates as production.
    penalty = (cp.sum_squares(b) + cp.quad_form(v, np.diag(weights)) -
               2 * cp.trace(M) + 2 + cp.square(tau - 1))
    problem = cp.Problem(cp.Minimize(penalty), [K >> 0])
    certificate = solve_certified(problem, {"max_iter": 200, "tol_gap_abs": 1e-8,
                                            "tol_gap_rel": 1e-8, "tol_feas": 1e-8,
                                            "max_threads": 1},
                                  {"phase": "fixture", "role": "literal",
                                   "arm": "TINY_PSD", "lambda": None,
                                   "gene_index": None, "gene_id": None,
                                   "stage": "backend"})
    assert fixture_certificate_sink is not None
    fixture_certificate_sink(certificate)
    allowed = {("Solved", "optimal"): "full-status",
               ("AlmostSolved", "optimal_inaccurate"): "approximate-status"}
    assert certificate["status_label"] == allowed[(
        certificate["backend_status"], certificate["cvxpy_status"])]
    assert certificate["r_prim"] <= 1e-7 and certificate["r_dual"] <= 1e-7
    assert len(certificate["raw_x"]) and len(certificate["raw_z"]) and len(certificate["raw_s"])
    validate_original(problem, (), penalty,
                      certificate["objective_mapping"]["canonical_plus_offset"])
    validate_psd(b.value, M.value, float(tau.value))
    np.testing.assert_allclose(b.value, np.zeros(2), rtol=0, atol=1e-6)
    np.testing.assert_allclose(M.value, np.eye(2), rtol=0, atol=1e-6)
    np.testing.assert_allclose(tau.value, 1., rtol=0, atol=1e-6)
    assert problem.value < 1e-6
    covariance = M.value - np.outer(b.value, b.value)
    np.testing.assert_allclose(K.value[1:, 1:] - np.outer(K.value[1:, 0], K.value[0, 1:]),
                               covariance, rtol=0, atol=1e-12)
    near = SimpleNamespace(status="AlmostSolved", r_prim=2e-8, r_dual=3e-8,
                           obj_val=1., obj_val_dual=1. - 4e-8, iterations=1,
                           solve_time=0., x=[0.], z=[0.], s=[0.])
    near_certificate = _strict_backend(
        near, SimpleNamespace(status="optimal_inaccurate"))
    assert near_certificate["status_label"] == "approximate-status"
    assert near_certificate["scaled_primal_dual_gap"] <= 1e-7
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        _strict_backend(near, SimpleNamespace(status="optimal"))
    near.status = "MaxIterations"
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        _strict_backend(near, SimpleNamespace(status="optimal_inaccurate"))
    near.status = "AlmostSolved"
    near.r_prim = 1e-5
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        _strict_backend(near, SimpleNamespace(status="optimal_inaccurate"))
    near.r_prim = 0.
    near.obj_val_dual = 1. - 1e-5
    with _CASE.assertRaisesRegex(RuntimeError, "UNCERTAIN_COMPUTATION"):
        _strict_backend(near, SimpleNamespace(status="optimal_inaccurate"))
    accept_gene_validation(certificate)
    global fixture_terminal
    fixture_terminal = True


def test_03_zero_covariance_limit_is_deterministic_common_field():
    mu = np.array([1., 2., 7., 8.])
    B = np.array([[1., -1.], [1., 0.], [1., 2.], [1., 3.]])
    b = np.array([.3, .4])
    s = 2.
    field = mu + s * B @ b
    for family in ("C", "H"):
        q = _question(family)
        predicted, _ = moment_readout(q, mu, B, s, b, np.outer(b, b), 0.)
        np.testing.assert_allclose(predicted, question_truth(q, field)[0], atol=1e-12)


def test_04_equal_support_union_identity_for_one_common_object():
    d = _geometry()
    mu = np.arange(8, dtype=float)
    B = np.column_stack((np.ones(8), np.arange(8, dtype=float) / 3))
    b = np.array([.25, -.2])
    M = np.outer(b, b) + .1 * np.eye(2)
    q = {x.question_id: x for x in questions_for_deployment(d)}
    r0 = moment_readout(q["R0"], mu, B, 2., b, M, .3)[0]
    r1 = moment_readout(q["R1"], mu, B, 2., b, M, .3)[0]
    contrast = moment_readout(q["R1-R0"], mu, B, 2., b, M, .3)[0]
    union_support = np.isin(d.region_index, (0, 1))
    union = Question("C", "R01", 3, union_support,
                     union_support.astype(float) / union_support.sum(), None,
                     None, d.mask_union_area_pixels2[3],
                     d.mask_union_area_nominal_um2[3])
    union_value = moment_readout(union, mu, B, 2., b, M, .3)[0]
    np.testing.assert_allclose(union_value, (r0 + r1) / 2, atol=1e-12)
    np.testing.assert_allclose(contrast, r1 - r0, atol=1e-12)
    assert question_cost(union)["native_spot_count"] == 4
    assert question_cost(union)["union_area_pixels2"] == 4.


def test_05_frozen_c_g_scale_and_gradient_distance_cancellation():
    d = _geometry()
    q = {x.question_id: x for x in questions_for_deployment(d)}
    mu = np.arange(8, dtype=float)
    B = np.column_stack((np.ones(8), np.arange(8, dtype=float)))
    gc = q["GX"]
    distance = gc.distance_pixels
    assert distance > 0
    np.testing.assert_allclose(question_scale(q["R0"], 2.), 2.)
    np.testing.assert_allclose(question_scale(gc, 2.), 2. / distance)
    _, g_b, _, _ = moment_coefficients(gc, mu, B, 2.)
    positive = np.isin(d.region_index, (1, 3))
    negative = np.isin(d.region_index, (0, 2))
    raw = B[positive].mean(axis=0) - B[negative].mean(axis=0)
    np.testing.assert_allclose(g_b / question_scale(gc, 2.), raw, atol=1e-12)


def test_06_symmetric_offdiagonal_factor_two_in_readout_and_frobenius():
    mu = np.array([0., 1., 3., 4.])
    B = np.array([[1., 0., 0., 0., 0.], [1., 1., 1., 0., 0.],
                  [1., 2., 0., 0., 0.], [1., 3., 2., 0., 0.]])
    q = _question()
    base, _, xm, _ = moment_coefficients(q, mu, B, 2.)
    M = np.zeros((5, 5)); M[1, 1] = .4; M[1, 2] = M[2, 1] = .3; M[2, 2] = .8
    assert abs(xm[1, 2]) > .01
    predicted, _ = moment_readout(q, mu, B, 2., np.zeros(5), M, 0.)
    expected = base + xm[1, 1] * M[1, 1] + 2 * xm[1, 2] * M[1, 2] + xm[2, 2] * M[2, 2]
    np.testing.assert_allclose(predicted, expected, atol=1e-12)
    np.testing.assert_allclose(cp.sum_squares(cp.Constant(M)).value,
                               M[1, 1] ** 2 + 2 * M[1, 2] ** 2 + M[2, 2] ** 2)
    features = direct_features(q, mu, B, 2.)
    np.testing.assert_allclose(features[13], 2 * xm[1, 2] / 4., atol=1e-12)


def test_07_constant_field_has_zero_h_and_exact_nugget_trace():
    n = 5
    mu = np.full(n, 3.)
    B = np.ones((n, 1))
    q = _question("H", n)
    pred, detail = moment_readout(q, mu, B, 2., np.array([.5]),
                                  np.array([[1.]]), .7)
    np.testing.assert_allclose(detail["h_mean"], 0., atol=1e-12)
    np.testing.assert_allclose(detail["structured"], 0., atol=1e-12)
    np.testing.assert_allclose(pred, 4 * .7 * (1 - 1 / n), atol=1e-12)


def test_08_inner_role_and_global_standardizers_keep_direct_deployment_span():
    # A positive common factor preserves each independent gene minimizer.
    np.testing.assert_allclose(scale_separable_gene_objective(.25, .05),
                               8 * .25 + 8 * .05)
    ordered = reassemble_gene_order({1: {"gene_index": 1, "gene_id": "G1"},
                                     0: {"gene_index": 0, "gene_id": "G0"}},
                                    ("G0", "G1"))
    assert [item["gene_id"] for item in ordered] == ["G0", "G1"]
    with _CASE.assertRaisesRegex(ValueError, "gene-block"):
        reassemble_gene_order({0: {"gene_index": 0, "gene_id": "G0"}},
                              ("G0", "G1"))
    pairs = [SimpleNamespace(deployment=SimpleNamespace(patient_id=p,
             section_id=f"s{i}")) for i, p in enumerate(FIT_PATIENTS)]
    train, held = select_inner_pairs(pairs, FIT_PATIENTS[0])
    assert {x.deployment.patient_id for x in train} == set(FIT_PATIENTS[1:])
    assert [x.deployment.patient_id for x in held] == [FIT_PATIENTS[0]]
    with _CASE.assertRaises(ValueError):
        select_inner_pairs(pairs, "evaluation_patient")
    x = np.array([[1., 1., 5.], [1., 3., 5.], [1., 7., 5.]])
    native = fit_standardizer(x, np.full(3, 1 / 3))
    np.testing.assert_allclose(native.mean[1], 11 / 3, atol=1e-12)
    assert native.constant[2]
    np.testing.assert_allclose(apply_standardizer([[1., 11., 9.]], native)[0, 2], 0.)
    direct = fit_direct_standardizer(x, np.full(3, 1 / 3))
    assert direct.constant_at_fit[2] and direct.sd[2] == 1.
    np.testing.assert_allclose(apply_direct_standardizer([[1., 11., 9.]], direct)[0, 2], 4.)
    # Fit-only bandwidth ignores an unpassed held-out section by construction.
    emb = np.zeros((2, 768)); emb[0, 0] = 1.; emb[1, 1] = 1.
    legal = [SimpleNamespace(role="residual", patient_id=p,
             section_id=f"s{i}", spot_ids=("a", "b"), image_embeddings=emb,
             graph_edges=((0, 1),)) for i, p in enumerate(FIT_PATIENTS[1:])]
    h0, ledger = fit_bandwidth(legal)
    assert math.isfinite(h0) and ledger["eligible_patients"] == 3
    assert FIT_PATIENTS[0] not in [x["patient_id"] for x in ledger["weighting"]]


def test_09_reference_identity_truth_availability_and_physical_cost_contract():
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
            pred = 1.
            error = abs(pred - truth) if available else None
            rows.append({"role": d.role, "patient_id": d.patient_id,
                         "section_id": d.section_id, "gene_id": "G",
                         "family": q.family, "question_id": q.question_id,
                         "arm": arm, "truth_available": available,
                         "truth_native": float(truth) if available else None,
                         "prediction_native": pred,
                         "absolute_error_native": float(error) if available else None,
                         "normalized_absolute_error": float(error / scale) if available else None,
                         "error_scale": scale, **question_cost(q)})
    receipt = verify_reference_contract(rows, [pair], arms)
    assert receipt["verified_rows"] == 26
    assert receipt["verified_question_gene_keys"] == 13
    changed = [dict(row) for row in rows]
    changed[0]["union_area_pixels2"] += 1.
    with _CASE.assertRaisesRegex(ValueError, "STOP_INVALID"):
        verify_reference_contract(changed, [pair], arms)
    changed = [dict(row) for row in rows]
    changed[0]["truth_available"] = not changed[0]["truth_available"]
    with _CASE.assertRaisesRegex(ValueError, "STOP_INVALID"):
        verify_reference_contract(changed, [pair], arms)


def test_10_production_moment_quadratic_mapping_and_missing_penalty_rejection():
    """No solve: the production builder must retain every Frobenius term."""
    for width in (2, 5):
        rows = [{"xb": np.linspace(.1, .2, width),
                 "xm": np.linspace(-.1, .2, width * width),
                 "xt": .2, "y": .1, "weight": 1 / 24},
                {"xb": np.linspace(-.2, .1, width),
                 "xm": np.linspace(.2, -.1, width * width),
                 "xt": -.1, "y": -.2, "weight": 1 / 24},
                {"xb": np.zeros(width), "xm": np.ones(width * width) / width,
                 "xt": .3, "y": .15, "weight": 1 / 24}]
        lam = cp.Parameter(nonneg=True)
        problem, b, v, M, tau, epigraphs, _ = _moment_gene_problem(rows, lam)
        t = epigraphs[0][1]
        for value in (.01, .1):
            lam.value = value
            data, _, inverse_data = problem.get_problem_data(cp.CLARABEL,
                                                              solver_opts={"max_threads": 1})
            P = data[cps.P]
            c = np.asarray(data[cps.C], dtype=np.float64).reshape(-1)
            offset = float(inverse_data[-1][cps.OFFSET])
            program = data[cps.PARAM_PROB]
            assert P is not None and abs(offset) < 1e-12
            assert set(program.var_id_to_col) == {b.id, v.id, tau.id, t.id}
            v_start = program.var_id_to_col[v.id]
            np.testing.assert_allclose(P[v_start, v_start], 2 * value,
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(P[v_start + 1, v_start + 1], 4 * value,
                                       rtol=0, atol=1e-12)
            for nonzero in (False, True):
                matrix = np.eye(width) * 1.5 if nonzero else np.zeros((width, width))
                if nonzero:
                    matrix[0, 1] = matrix[1, 0] = .25
                beta = np.zeros(width)
                nugget = .1 if nonzero else 0.
                epigraph = np.full(3, 10.)
                b.value = beta
                v.value = matrix[np.triu_indices(width)]
                tau.value = nugget
                t.value = epigraph
                np.testing.assert_allclose(M.value, matrix, rtol=0, atol=1e-12)
                by_id = {b.id: beta, v.id: v.value,
                         tau.id: np.array([nugget]), t.id: epigraph}
                x = np.zeros(program.x.size)
                for variable in program.variables:
                    start = program.var_id_to_col[variable.id]
                    coordinates = np.asarray(by_id[variable.id]).reshape(-1, order="F")
                    x[start:start + variable.size] = coordinates
                canonical = float(.5 * x @ P @ x + c @ x + offset)
                manual = float(8 * sum(item["weight"] * 10 for item in rows) +
                               value * (np.sum(beta ** 2) + np.sum(matrix ** 2) +
                                        nugget ** 2))
                np.testing.assert_allclose(canonical, manual, rtol=0, atol=1e-10)
                np.testing.assert_allclose(float(problem.objective.value), manual,
                                           rtol=0, atol=1e-10)
                if nonzero:
                    old_missing_penalty = value * float(np.sum(matrix ** 2))
                    old_mapped = canonical - old_missing_penalty
                    inconsistent = {
                        "raw_primal": old_mapped - offset,
                        "raw_dual": old_mapped - offset,
                        "canonical_without_offset": old_mapped - offset,
                        "canonical_plus_offset": old_mapped,
                        "chain_inverted_objective": old_mapped,
                        "reconstructed_expression_objective": manual,
                        "original_unit_scale": 8,
                        "mapped_original_unit_objective": old_mapped / 8,
                    }
                    with _CASE.assertRaisesRegex(RuntimeError,
                                                 "STOP_INVALID_OBJECTIVE_MAPPING"):
                        validate_objective_mapping_values(inconsistent)
