"""Literal C15-R1 relation contracts; no real outcomes or stochastic draws."""

import math
from types import SimpleNamespace
import unittest

import numpy as np

_CASE = unittest.TestCase()

from src.c15_nativefield_relation import (
    apply_standardizer, build_section_basis, choose_lambda, direct_linear_features,
    direct_quadratic_features, fit_bandwidth, fit_standardizer,
    native_patient_spot_weights, question_cost, question_scale, question_truth,
    questions_for_deployment, ridge_from_gram, strict_split_quantile,
    weighted_ridge,
)


def test_fit_weighted_population_standardizer_and_frozen_validation_transform() -> None:
    fit_x = np.array([[1., 2., 4.], [1., 4., 4.]])
    fit_w = np.array([1., 3.])
    frozen = fit_standardizer(fit_x, fit_w)
    np.testing.assert_allclose(frozen.mean, [0., 3.5, 4.])
    np.testing.assert_allclose(frozen.sd, [1., math.sqrt(.75), 1.])
    np.testing.assert_allclose(frozen.raw_sd, [1., math.sqrt(.75), 0.])
    np.testing.assert_array_equal(frozen.constant, [False, False, True])
    np.testing.assert_allclose(apply_standardizer(fit_x, frozen)[:, 0], 1.)

    # A held-out extreme changes neither fitted moments nor the zero column.
    held_out = np.array([[1., 100., -800.]])
    transformed = apply_standardizer(held_out, frozen)
    np.testing.assert_allclose(transformed, [[1., 96.5 / math.sqrt(.75), 0.]])
    np.testing.assert_allclose(frozen.mean, [0., 3.5, 4.])
    with _CASE.assertRaises(ValueError):
        apply_standardizer(np.ones((1, 4)), frozen)


def test_weighted_ridge_matches_independent_gram_identity_and_penalizes_intercept() -> None:
    x = np.array([[1., -1., 0.], [1., 0., 1.],
                  [1., 1., 0.], [1., 2., -1.]])
    y = np.array([[2., -1.], [0., 2.], [3., 0.], [5., 4.]])
    w = np.array([.05, .15, .30, .50])
    ridge = .3
    gram = sum(w[i] * np.outer(x[i], x[i]) for i in range(len(x)))
    rhs = sum(w[i] * np.outer(x[i], y[i]) for i in range(len(x)))
    expected = np.linalg.solve(gram + ridge * np.eye(3), rhs)
    np.testing.assert_allclose(weighted_ridge(x, y, w, ridge), expected)
    np.testing.assert_allclose(ridge_from_gram(gram, rhs, ridge), expected)

    # A one-column fit rules out the common mistake of exempting the intercept.
    np.testing.assert_allclose(
        weighted_ridge(np.ones((2, 1)), np.array([2., 2.]),
                       np.array([.25, .75]), 1.)[0, 0], 1.,
    )


def _unit_pair(distance_squared: float, *, patient: str, section: str):
    cosine = 1. - distance_squared / 2.
    vectors = np.zeros((2, 768), dtype=np.float64)
    vectors[0, 0] = 1.
    vectors[1, 0] = cosine
    vectors[1, 1] = math.sqrt(1. - cosine * cosine)
    return SimpleNamespace(
        patient_id=patient, section_id=section, role="residual",
        spot_ids=("a", "b"), image_embeddings=vectors, graph_edges=((0, 1),),
    )


def test_inner_bandwidth_uses_only_supplied_fit_patients_and_lower_weighted_median() -> None:
    a = _unit_pair(.5, patient="BC24223", section="a")
    b = _unit_pair(1.5, patient="BC24223", section="b")
    c = _unit_pair(2., patient="BC24044", section="c")
    h0, ledger = fit_bandwidth((a, b, c))
    # The first patient's two sections have total mass 1/2; cumulative mass
    # first reaches 1/2 at distance 1.5. Refit without that patient gives 2.
    np.testing.assert_allclose(h0, 1.5)
    assert ledger["positive_edge_count"] == 3
    assert ledger["eligible_patients"] == 2
    np.testing.assert_allclose(fit_bandwidth((c,))[0], 2.)
    np.testing.assert_allclose(fit_bandwidth((a, b))[0], .5)

    # Sections with no positive H&E distance are excluded from h0 mass, but
    # are still legal model supports and cannot be silently dropped elsewhere.
    zero = _unit_pair(0., patient="BC23508", section="zero")
    np.testing.assert_allclose(fit_bandwidth((a, b, c, zero))[0], 1.5)
    assert fit_bandwidth((zero,))[0] == 1.
    evaluation_view = _unit_pair(3., patient="BC24223", section="held-out")
    evaluation_view.role = "evaluation"
    with _CASE.assertRaisesRegex(ValueError, "residual"):
        fit_bandwidth((a, b, c, evaluation_view))


def test_image_conductance_follows_graph_edge_order_despite_nonlexicographic_ids() -> None:
    embedding = np.zeros((5, 768))
    embedding[0, 0] = 1.
    embedding[1, 0] = 1.
    embedding[2, 1] = 1.
    embedding[3, 0] = -1.
    embedding[4, 2] = 1.
    deployment = SimpleNamespace(
        spot_ids=("z", "a", "y", "b", "x"),
        image_embeddings=embedding,
        graph_edges=((0, 1), (0, 2), (1, 3), (2, 4)),
        mu=np.array([[0.], [10.], [100.], [20.], [50.]]),
        target_sd_meanfit=(2.,),
    )
    basis = build_section_basis(deployment, 1.)
    weight_02 = math.exp(-2.)
    expected_0 = (10. + weight_02 * 100.) / (2. + weight_02)
    np.testing.assert_allclose(basis.p_he_mu[0, 0], expected_0)
    assert not np.isclose(basis.p_he_mu[0, 0], basis.p_sp_mu[0, 0])


def _direct_literal():
    mu = np.array([1., 3., 5., 7.])
    basis = np.array([[1., 0., 2., 1.], [1., 1., 0., 4.],
                      [1., 2., 0., 0.], [1., 4., 1., 3.]])
    beta = np.array([.3, -.2, .5, .7])
    return mu, basis, beta


def test_direct_linear_six_columns_span_the_corrected_field_function() -> None:
    mu, basis, beta = _direct_literal()
    contrast = np.array([-.5, -.5, .5, .5])
    design = direct_linear_features(mu, basis, contrast, 2.)
    np.testing.assert_allclose(design, [1., 2., 0., 1.25, -.25, -.5])
    # The direct model has a free coefficient for F(mu) and all four B fields.
    # Choosing beta reproduces this candidate prediction without refitting.
    direct_coefficients = np.r_[0., 0., beta]
    target_delta = contrast @ (mu + basis @ beta - mu) / 2.
    np.testing.assert_allclose(design @ direct_coefficients, target_delta)


def test_direct_h_fifteen_columns_include_off_diagonal_quadratic_products() -> None:
    mu, basis, beta = _direct_literal()
    equal_spot_weights = np.full(4, .25)
    scale = 4.  # This argument is s_g squared for H.
    design = direct_quadratic_features(mu, basis, equal_spot_weights, scale)
    assert design.shape == (15,)
    assert design[0] == 1.
    # Pair (j,k)=(1,2) is the sixth quadratic term in lexicographic j<=k
    # order, and has the required factor two.
    centered_1 = basis[:, 1] - basis[:, 1].mean()
    centered_2 = basis[:, 2] - basis[:, 2].mean()
    np.testing.assert_allclose(design[10],
                               2. * np.mean(centered_1 * centered_2) / scale)
    quadratic_coefficients = [beta[j] * beta[k]
                              for j in range(4) for k in range(j, 4)]
    direct_coefficients = np.r_[0., beta, quadratic_coefficients]
    corrected_field = mu + basis @ beta
    expected_delta = (np.var(corrected_field) - np.var(mu)) / scale
    np.testing.assert_allclose(design @ direct_coefficients, expected_delta)
    # H is the population variance of the complete native field. Substituting
    # the residual/correction variance removes the linear cross term.
    assert not np.isclose(np.var(corrected_field), np.var(basis @ beta))


def test_zero_final_calibration_has_infinite_strict_threshold_and_no_release() -> None:
    q = strict_split_quantile((), .05)
    assert q == math.inf
    assert not any(score > q for score in (-math.inf, -1., 0., 1., math.inf))
    assert strict_split_quantile(tuple([0.] * 18), .05) == math.inf
    assert strict_split_quantile(tuple(range(19)), .05) == 18.
    assert strict_split_quantile(tuple([-math.inf] * 19), .05) == -math.inf


def test_patient_section_spot_weights_and_canonical_ridge_tie() -> None:
    def section(patient: str, section_id: str, n: int):
        deployment = SimpleNamespace(patient_id=patient, section_id=section_id,
                                     spot_ids=tuple(str(i) for i in range(n)))
        return SimpleNamespace(deployment=deployment)

    weights = native_patient_spot_weights((
        section("p1", "s1", 2), section("p1", "s2", 4), section("p2", "s3", 3),
    ))
    np.testing.assert_allclose(weights["s1"], [.125, .125])
    np.testing.assert_allclose(weights["s2"], [.0625] * 4)
    np.testing.assert_allclose(weights["s3"], [1. / 6.] * 3)
    assert choose_lambda({.01: 1., .1: 1. + 5e-11, 1.: 1. + 2e-10}) == .1
    assert choose_lambda({.01: 1., .1: 1., 1.: 1.}) == 1.


def _question_deployment():
    xy = np.array([[0., 0.], [1., 1.], [4., 0.], [5., 1.],
                   [0., 4.], [1., 5.], [4., 4.], [5., 5.]])
    area_px = tuple(10. * mask.bit_count() for mask in range(16))
    area_nominal = tuple(2. * mask.bit_count() for mask in range(16))
    return SimpleNamespace(
        spot_ids=tuple(f"spot{i}" for i in range(8)), xy_pixels=xy,
        region_index=np.repeat(np.arange(4), 2),
        mask_union_area_pixels2=area_px,
        mask_union_area_nominal_um2=area_nominal,
    )


def test_native_questions_use_full_field_population_h_and_exact_union_cost() -> None:
    deployment = _question_deployment()
    questions = questions_for_deployment(deployment)
    assert [q.family for q in questions] == ["C"] * 7 + ["G"] * 2 + ["H"] * 4
    by_name = {q.question_id: q for q in questions}
    y = np.array([0., 2., 3., 3., 4., 8., 1., 5.])
    residual = np.array([0., 1., 2., 2., 0., 0., 4., 4.])

    np.testing.assert_allclose(question_truth(by_name["R0"], y), [1.])
    np.testing.assert_allclose(question_truth(by_name["R1-R0"], y), [2.])
    np.testing.assert_allclose(question_truth(by_name["GX"], y), [-.125])
    np.testing.assert_allclose(question_truth(by_name["GY"], y), [.625])
    np.testing.assert_allclose(
        [question_truth(by_name[f"WITHIN_R{k}"], y)[0] for k in range(4)],
        [1., 0., 4., 4.],
    )
    assert question_truth(by_name["WITHIN_R0"], y)[0] != question_truth(
        by_name["WITHIN_R0"], y - residual)[0]

    assert question_cost(by_name["R1-R0"]) == {
        "support_mask": 3, "native_spot_count": 4,
        "union_area_pixels2": 20., "union_area_nominal_um2": 4.,
        "distance_pixels": None,
    }
    assert question_cost(by_name["GX"])["support_mask"] == 15
    assert question_cost(by_name["GX"])["union_area_pixels2"] == 40.
    assert question_cost(by_name["WITHIN_R2"])["union_area_pixels2"] == 10.
    assert question_scale(by_name["R0"], 2.) == 2.
    assert question_scale(by_name["GX"], 2.) == .5
    assert question_scale(by_name["WITHIN_R2"], 2.) == 4.


def test_missing_native_member_and_invalid_geometry_do_not_create_truth_or_free_cost() -> None:
    deployment = _question_deployment()
    by_name = {q.question_id: q for q in questions_for_deployment(deployment)}
    y = np.array([0., 2., 3., 3., 4., 8., 1., 5.])
    y[0] = np.nan
    assert np.isnan(question_truth(by_name["R0"], y)[0])
    assert np.isnan(question_truth(by_name["R1-R0"], y)[0])
    assert np.isnan(question_truth(by_name["GX"], y)[0])
    assert np.isnan(question_truth(by_name["WITHIN_R0"], y)[0])
    np.testing.assert_allclose(question_truth(by_name["R1"], y), [3.])

    bad_area = SimpleNamespace(**vars(deployment))
    areas = list(deployment.mask_union_area_pixels2)
    areas[3] = 0.
    bad_area.mask_union_area_pixels2 = tuple(areas)
    with _CASE.assertRaisesRegex(ValueError, "physical union cost"):
        questions_for_deployment(bad_area)

    no_x_distance = SimpleNamespace(**vars(deployment))
    no_x_distance.xy_pixels = deployment.xy_pixels.copy()
    no_x_distance.xy_pixels[:, 0] = 0.
    with _CASE.assertRaisesRegex(ValueError, "gradient distance"):
        questions_for_deployment(no_x_distance)

    empty_region = SimpleNamespace(**vars(deployment))
    empty_region.region_index = deployment.region_index.copy()
    empty_region.region_index[empty_region.region_index == 3] = 2
    with _CASE.assertRaisesRegex(ValueError, "four-region"):
        questions_for_deployment(empty_region)
