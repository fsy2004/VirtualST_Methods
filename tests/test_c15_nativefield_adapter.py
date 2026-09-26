"""Literal C15A contracts; authored without invocation or real-array access."""

from dataclasses import fields
import unittest

import numpy as np

_CASE = unittest.TestCase()

from src.c15_nativefield_adapter import (
    DeploymentSection, between_region_variance, bind_native_support,
    centroid_distances_pixels, deployment_has_no_truth, directed_four_neighbors,
    four_regions, linear_region_contrasts, native_region_means,
    normalize_native_counts, region_centroids, require_role,
    symmetric_four_neighbor_edges, within_region_variance,
)


def test_exact_patient_role_no_alias_or_duplicate() -> None:
    roles = {"mean_fit": ["m"], "tuning": ["t"], "residual": ["r"],
             "evaluation": ["e"]}
    require_role(roles, "r", "residual")
    require_role(roles, "e", "evaluation")
    for patient, role in (("r", "evaluation"), ("m", "residual"),
                          ("e", "eval"), ("unknown", "evaluation")):
        with _CASE.assertRaises(ValueError):
            require_role(roles, patient, role)
    roles["evaluation"].append("r")
    with _CASE.assertRaises(ValueError):
        require_role(roles, "r", "residual")


def test_exact_spot_panel_patient_binding() -> None:
    count = {"section": "S", "patient": "P", "retained_spot_ids": ["a", "b"],
             "gene_ids": ["g1", "other", "g2"], "shape": [2, 3]}
    qc = {"section": "S", "patient": "P", "retained_spot_ids": ["a", "b"],
          "retained_spot_count": 2}
    image = {"section_id": "S", "patient_id": "P", "spot_ids": ["a", "b"]}
    assert bind_native_support(section_id="S", patient_id="P", panel=("g2", "g1"),
                               count_meta=count, qc_section=qc, image=image) == ("a", "b")
    with _CASE.assertRaisesRegex(ValueError, "spot order"):
        bind_native_support(section_id="S", patient_id="P", panel=("g2",),
                            count_meta=count, qc_section=qc,
                            image={**image, "spot_ids": ["b", "a"]})
    with _CASE.assertRaisesRegex(ValueError, "panel"):
        bind_native_support(section_id="S", patient_id="P", panel=("absent",),
                            count_meta=count, qc_section=qc, image=image)
    with _CASE.assertRaisesRegex(ValueError, "patient"):
        bind_native_support(section_id="S", patient_id="wrong", panel=("g1",),
                            count_meta=count, qc_section=qc, image=image)


def test_normalization_uses_all_assayed_ids_and_keeps_zero_total_unknown() -> None:
    counts = np.array([[2, 6, 2], [0, 0, 0], [0, 1, 3]], dtype=np.uint32)
    y, valid = normalize_native_counts(counts, ("g1", "other", "g2"), ("g2", "g1"))
    np.testing.assert_array_equal(valid, [True, False, True])
    np.testing.assert_allclose(y[0], np.log1p([2000, 2000]))
    np.testing.assert_allclose(y[2], np.log1p([7500, 0]))
    assert np.isnan(y[1]).all()
    with _CASE.assertRaisesRegex(ValueError, "panel"):
        normalize_native_counts(counts, ("g1", "other", "g2"), ("absent",))


def test_coordinate_regions_and_native_mean_order() -> None:
    # Two spots in each bounding-midpoint quadrant, with native order mixed.
    xy = np.array([[3, 3], [0, 0], [3, 0], [0, 3],
                   [4, 4], [1, 1], [4, 1], [1, 4]], dtype=float)
    region = four_regions(xy, min_spots=2)
    np.testing.assert_array_equal(region, [3, 0, 1, 2, 3, 0, 1, 2])
    y = np.array([[8], [1], [3], [5], [10], [1], [3], [5]], dtype=float)
    np.testing.assert_allclose(native_region_means(y, region)[:, 0], [1, 3, 5, 9])
    np.testing.assert_allclose(
        linear_region_contrasts(native_region_means(y, region), [[-1, 1, 0, 0],
                                                                 [-1, 0, 1, 0]]),
        [[2], [4]],
    )
    centers = region_centroids(xy, region)
    distances = centroid_distances_pixels(centers, [(0, 1), (0, 2)])
    assert np.all(distances > 0)
    np.testing.assert_allclose(
        linear_region_contrasts(native_region_means(y, region),
                                [[-1, 1, 0, 0], [-1, 0, 1, 0]],
                                denominators_pixels=distances)[:, 0],
        [2 / distances[0], 4 / distances[1]],
    )


def test_nonlinear_native_variance_is_not_variance_of_residuals() -> None:
    region = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int8)
    y = np.array([[0], [2], [3], [3], [4], [8], [1], [5]], dtype=float)
    mu = np.array([[0], [1], [2], [2], [0], [0], [4], [4]], dtype=float)
    np.testing.assert_allclose(within_region_variance(y, region)[:, 0], [1, 0, 4, 4])
    assert not np.array_equal(within_region_variance(y, region),
                              within_region_variance(y - mu, region))
    means = native_region_means(y, region)
    expected_between = np.var(means[:, 0], ddof=0)
    np.testing.assert_allclose(between_region_variance(means, np.ones(4)), [expected_between])
    assert expected_between != np.mean(within_region_variance(y, region))
    y[0, 0] = np.nan
    assert np.isnan(within_region_variance(y, region)[0, 0])
    assert np.isnan(native_region_means(y, region)[0, 0])


def test_symmetric_graph_and_exact_id_ties() -> None:
    xy = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, 0]], dtype=float)
    ids = ("center", "b", "a", "d", "c", "e")
    directed = directed_four_neighbors(xy, ids)
    assert directed[0] == (2, 1, 4, 3)  # four unit-distance ties by source ID
    edges = symmetric_four_neighbor_edges(xy, ids)
    assert all(a < b for a, b in edges)
    assert len(edges) == len(set(edges))
    assert all((min(i, j), max(i, j)) in edges
               for i, row in enumerate(directed) for j in row)


def test_deployment_schema_contains_no_measured_y_or_library_total() -> None:
    assert deployment_has_no_truth()
    names = {field.name for field in fields(DeploymentSection)}
    assert {"mu", "image_embeddings", "xy_pixels", "graph_edges"}.issubset(names)
    assert {"y", "counts", "available", "library_totals", "region_observed_mean"}.isdisjoint(names)
