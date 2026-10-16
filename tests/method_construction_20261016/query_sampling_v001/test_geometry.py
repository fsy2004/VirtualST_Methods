"""Constructed exact-enumeration checks; no real numeric intake or fitting."""

from collections import defaultdict
from dataclasses import FrozenInstanceError
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import (
    CompiledDesign, FiniteObservationDesign, UnavailableDesignError,
    compile_finite_design, compile_geometry,
)


def temporary_directory():
    root = (Path(__file__).resolve().parents[3] / "work" / "method_construction_20261016"
            / "query_sampling_v001" / "geometry")
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def design(points=((0, 0), (1, 0), (0, 1), (1, 1)), **kwargs):
    grid = np.array(points, dtype=np.int64).reshape(-1, 2)
    defaults = dict(query_id="constructed-query", source_group="constructed-source",
                    geometry_input_id="constructed-native-catalogue")
    defaults.update(kwargs)
    return compile_geometry(tuple(f"{x}x{y}" for x, y in points), grid, **defaults)


def independent_fraction_reference(points):
    """Independent labelled-graph exhaustive reference, without compiled weights."""
    ids = tuple(f"{x}x{y}" for x, y in points)
    labelled_edges = set()
    for i in range(len(points)):
        for j in range(i):
            delta = tuple(points[i][k] - points[j][k] for k in (0, 1))
            if delta in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                labelled_edges.add(tuple(sorted((ids[i], ids[j]))))
    edges = sorted(labelled_edges)
    m = min(2, len(edges))
    histories = list(combinations(range(len(edges)), m)) if m else []
    unions = [tuple(sorted(set().union(*(set(edges[e]) for e in f)))) for f in histories]
    groups = defaultdict(list)
    for i, s in enumerate(unions):
        groups[s].append(i)
    ordinary = [[Fraction(int(e in f), m) for e in range(len(edges))] for f in histories]
    rb = [[sum((ordinary[j][e] for j in groups[unions[i]]), Fraction())
           / len(groups[unions[i]]) for e in range(len(edges))] for i in range(len(histories))]
    u = [Fraction(1, len(edges)) for _ in edges]
    covariance = {}
    for name, weights in (("srs", ordinary), ("rb", rb)):
        covariance[name] = [[sum(((row[i] - u[i]) * (row[j] - u[j]) for row in weights), Fraction())
                             / len(weights) for j in range(len(edges))] for i in range(len(edges))]
    return edges, histories, unions, groups, ordinary, rb, u, covariance


class GeometryChecks(unittest.TestCase):
    def test_four_cycle_matches_independent_fraction_enumeration(self):
        points = ((0, 0), (1, 0), (0, 1), (1, 1))
        compiled = design(points)
        edges, histories, unions, groups, ordinary, rb, u, covariance = independent_fraction_reference(points)
        self.assertEqual(compiled.edge_ids, tuple(edges))
        self.assertEqual((compiled.n_edges, compiled.m, compiled.n_designs), (4, 2, 6))
        self.assertEqual(compiled.endpoint_sets, tuple(unions))
        self.assertEqual(dict(compiled.endpoint_groups), {key: tuple(value) for key, value in groups.items()})
        np.testing.assert_array_equal(compiled.draws, histories)
        for actual, expected in ((compiled.srs_weights, ordinary), (compiled.rb_weights, rb),
                                 (compiled.uniform_weights, u)):
            np.testing.assert_array_equal(actual, np.asarray(expected, dtype=float))
        for mode, weights in (("srs", ordinary), ("rb", rb)):
            for e in range(compiled.n_edges):
                self.assertEqual(sum((row[e] for row in weights), Fraction()) / len(weights), u[e])
            self.assertTrue(all(sum(row) == 1 for row in weights))
            np.testing.assert_allclose(compiled.covariance(mode), np.array(covariance[mode], dtype=float),
                                       atol=1e-16, rtol=0)
        four = tuple(sorted(compiled.support_ids))
        self.assertEqual(len(compiled.endpoint_groups[four]), 2)
        self.assertEqual(compiled.group_probabilities[four], float(Fraction(2, 6)))
        np.testing.assert_array_equal(compiled.weights_for_endpoints(reversed(four)), np.full(4, .25))

    def test_exact_mean_variance_decomposition_and_strict_improvement(self):
        compiled = design()
        t = np.array([1., 3., 7., 11.])
        b = np.array([4., -2., 1., 8.])
        residual = t - b
        ordinary = b.mean() + compiled.srs_weights @ residual
        rb = b.mean() + compiled.rb_weights @ residual
        self.assertAlmostEqual(ordinary.mean(), t.mean(), places=14)
        self.assertAlmostEqual(rb.mean(), t.mean(), places=14)
        ordinary_risk = np.mean((ordinary - t.mean()) ** 2)
        rb_risk = np.mean((rb - t.mean()) ** 2)
        within = sum(np.sum((ordinary[list(group)] - ordinary[list(group)].mean()) ** 2)
                     for group in compiled.endpoint_groups.values()) / compiled.n_designs
        self.assertGreater(ordinary_risk, rb_risk)
        self.assertAlmostEqual(ordinary_risk, rb_risk + within, places=13)
        self.assertAlmostEqual(rb_risk, residual @ compiled.covariance() @ residual, places=13)
        for mode in ("srs", "rb"):
            weights = getattr(compiled, mode + "_weights")
            shifted = (b + 17).mean() + weights @ (t - b - 17)
            np.testing.assert_allclose(shifted, b.mean() + weights @ residual, atol=1e-14, rtol=0)
            np.testing.assert_allclose(compiled.contrast_rows(mode) @ np.ones(4), 0, atol=1e-16)

    def test_risk_covariances_are_psd_and_srs_formula_is_exact(self):
        for points in (((0, 0), (1, 0), (0, 1), (1, 1)),
                       tuple((x, y) for y in range(4) for x in range(4))):
            compiled = design(points)
            n, m = compiled.n_edges, compiled.m
            expected = (1 - m / n) / (m * (n - 1)) * (np.eye(n) - np.ones((n, n)) / n)
            cd, crb = compiled.covariance("srs"), compiled.covariance("rb")
            np.testing.assert_allclose(cd, expected, atol=2e-15, rtol=0)
            for matrix in (cd, crb, cd - crb):
                self.assertGreaterEqual(np.linalg.eigvalsh(matrix).min(), -1e-15)
                np.testing.assert_allclose(matrix @ np.ones(n), 0, atol=2e-15)
            np.testing.assert_allclose(compiled.rb_weights.mean(axis=0), compiled.uniform_weights, atol=2e-15)

    def test_disjoint_and_path_histories_have_no_rb_ambiguity(self):
        for points in (((0, 0), (1, 0), (2, 0), (3, 0)),
                       ((0, 0), (1, 0), (2, 0), (2, 3), (3, 3))):
            compiled = design(points)
            self.assertEqual((compiled.n_edges, compiled.m, compiled.n_designs), (3, 2, 3))
            self.assertTrue(all(len(group) == 1 for group in compiled.endpoint_groups.values()))
            np.testing.assert_array_equal(compiled.rb_weights, compiled.srs_weights)
            np.testing.assert_array_equal(compiled.covariance(), compiled.covariance("srs"))

    def test_zero_edges_unavailable_and_one_or_two_edge_census_exact(self):
        for points in ((), ((0, 0),), ((0, 0), (1, 1))):
            compiled = design(points)
            self.assertFalse(compiled.available)
            self.assertEqual((compiled.n_edges, compiled.m, compiled.n_designs), (0, 0, 0))
            self.assertEqual(compiled.draws.shape, (0, 0))
            self.assertEqual(compiled.rb_weights.shape, (0, 0))
            self.assertEqual(compiled.covariance().shape, (0, 0))
            self.assertEqual(compiled.endpoint_sets, ())
            for operation in (lambda: compiled.draw_index(0), lambda: compiled.endpoints_for_draw(0),
                              lambda: compiled.weights_for_endpoints(())):
                with self.assertRaises(UnavailableDesignError):
                    operation()
        for points in (((0, 0), (1, 0)), ((0, 0), (1, 0), (2, 0))):
            compiled = design(points)
            self.assertTrue(compiled.available)
            self.assertEqual(compiled.n_designs, 1)
            self.assertEqual(compiled.m, compiled.n_edges)
            np.testing.assert_array_equal(compiled.rb_weights[0], compiled.uniform_weights)
            np.testing.assert_array_equal(compiled.srs_weights, compiled.rb_weights)
            np.testing.assert_array_equal(compiled.contrast_rows(), np.zeros((1, compiled.n_edges)))
            np.testing.assert_array_equal(compiled.covariance(), np.zeros((compiled.n_edges,) * 2))

    def test_full_native_tile_bound_and_only_observed_endpoint_edges(self):
        compiled = design(tuple((x, y) for y in range(4) for x in range(4)))
        self.assertEqual((compiled.n_supports, compiled.n_edges, compiled.m, compiled.n_designs), (16, 24, 2, 276))
        self.assertEqual(compiled.draws.shape, (276, 2))
        self.assertEqual(compiled.rb_weights.shape, (276, 24))
        np.testing.assert_array_equal(compiled.support_costs, [len(s) for s in compiled.endpoint_sets])
        for i, endpoints in enumerate(compiled.endpoint_sets):
            self.assertTrue(3 <= len(endpoints) <= 4)
            for e in np.flatnonzero(compiled.rb_weights[i]):
                self.assertTrue(set(compiled.edge_ids[e]).issubset(endpoints))
        self.assertAlmostEqual(sum(compiled.group_probabilities.values()), 1, places=14)
        self.assertAlmostEqual(compiled.probabilities.sum(), 1, places=14)

    def test_geometry_identity_order_rng_and_deep_immutability(self):
        grid = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)
        supports = ["0x0", "1x0", "0x1", "1x1"]
        compiled = compile_geometry(supports, grid, query_id="q", source_group="s", geometry_input_id="g")
        fingerprint = compiled.fingerprint
        grid[0] = [3, 3]
        supports[0] = "changed"
        self.assertEqual(compiled.support_ids[0], "0x0")
        np.testing.assert_array_equal(compiled.native_grid_xy[0], [0, 0])
        self.assertEqual(compiled.fingerprint, fingerprint)
        for array in (compiled.native_grid_xy, compiled.edges, compiled.draws, compiled.srs_weights,
                      compiled.rb_weights, compiled.uniform_weights, compiled.probabilities,
                      compiled.support_costs, compiled.contrast_rows(), compiled.covariance(),
                      compiled.weights_for_endpoints(compiled.endpoint_sets[0])):
            with self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            compiled.query_id = "other"
        with self.assertRaises(TypeError):
            compiled.endpoint_groups[()] = ()
        reordered = compile_geometry(compiled.support_ids[::-1], compiled.native_grid_xy[::-1],
                                     query_id="q", source_group="s", geometry_input_id="g")
        self.assertEqual(reordered.edge_ids, compiled.edge_ids)
        self.assertNotEqual(reordered.fingerprint, compiled.fingerprint)
        for i, (a, b) in enumerate(reordered.edges):
            self.assertEqual((reordered.support_ids[a], reordered.support_ids[b]), reordered.edge_ids[i])
        for changed in ({"query_id": "other"}, {"source_group": "other"}, {"geometry_input_id": "other"}):
            fields = dict(query_id="q", source_group="s", geometry_input_id="g")
            fields.update(changed)
            self.assertNotEqual(compile_geometry(compiled.support_ids, compiled.native_grid_xy, **fields).fingerprint,
                                compiled.fingerprint)
        np.random.seed(913)
        expected = np.random.random(4)
        np.random.seed(913)
        self.assertEqual(compiled.draw_index(43), compiled.draw_index(43))
        np.testing.assert_array_equal(np.random.random(4), expected)
        self.assertEqual(compiled.endpoints_for_draw(0), compiled.endpoint_sets[0])

    def test_native_contract_rejects_coordinates_ids_tiles_and_union_repair(self):
        fields = dict(query_id="q", source_group="s", geometry_input_id="g")
        bad = [(('0x0',), np.array([[0., 0.]])), (("0x0",), np.array([[False, False]])),
               (("0x0",), np.array([[0, 0, 0]])), (("0x0", "0x0"), np.array([[0, 0], [1, 0]])),
               (("0x0", "1x0"), np.array([[0, 0], [0, 0]])), (("00x0",), np.array([[0, 0]])),
               ((1,), np.array([[0, 0]])), (("3x0", "4x0"), np.array([[3, 0], [4, 0]])),
               (("0x0",), np.array([[2**63, 0]], dtype=np.uint64))]
        for supports, grid in bad:
            with self.subTest(supports=supports), self.assertRaises(ValueError):
                compile_geometry(supports, grid, **fields)
        for origin in ((1, 0), (0., 0), (False, 0), (0,), None):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                design(tile_origin=origin)
        negative = design(((-4, -1), (-3, -1)))
        self.assertEqual(negative.tile_key, (-1, -1))
        compiled = design()
        for endpoints in ((), ("0x0",), compiled.support_ids + ("3x3",),
                          ("0x0", "0x0"), "0x0"):
            with self.assertRaises(ValueError):
                compiled.weights_for_endpoints(endpoints)
        for index in (-1, compiled.n_designs, 0., True):
            with self.assertRaises(ValueError):
                compiled.endpoints_for_draw(index)
        for seed in (-1, 1.0, True):
            with self.assertRaises(ValueError):
                compiled.draw_index(seed)
        with self.assertRaises(ValueError):
            compiled.contrast_rows("unknown")

    def test_numeric_only_roundtrip_and_identity_tamper_rejected(self):
        for points in ((), ((0, 0), (1, 0)), ((0, 0), (1, 0), (0, 1), (1, 1))):
            compiled = design(points)
            with temporary_directory() as tmp:
                path = Path(tmp) / "geometry"
                json_path, npz_path = compiled.save(path)
                reloaded = CompiledDesign.load(json_path)
                self.assertEqual(reloaded.fingerprint, compiled.fingerprint)
                self.assertEqual(reloaded.endpoint_sets, compiled.endpoint_sets)
                for name in ("native_grid_xy", "edges", "draws", "srs_weights", "rb_weights",
                             "uniform_weights", "probabilities", "support_costs"):
                    np.testing.assert_array_equal(getattr(reloaded, name), getattr(compiled, name))
                    with self.assertRaises(ValueError):
                        getattr(reloaded, name).setflags(write=True)
                with np.load(npz_path, allow_pickle=False) as arrays:
                    self.assertTrue(all(arrays[name].dtype.kind in "ifu" for name in arrays.files))
                payload = json.loads(json_path.read_text(encoding="utf-8"))
                payload["query_id"] = "altered-query"
                json_path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "identity/fingerprint"):
                    CompiledDesign.load(path)

    def test_roundtrip_recomputes_arrays_even_after_saved_hash_is_changed(self):
        compiled = design()
        with temporary_directory() as tmp:
            json_path, npz_path = compiled.save(Path(tmp) / "geometry.npz")
            original_json = json_path.read_text(encoding="utf-8")
            with np.load(npz_path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in archive.files}
            arrays["rb_weights"][0, 0] += 0.01
            np.savez(npz_path, **arrays)
            with self.assertRaisesRegex(ValueError, "byte hash"):
                CompiledDesign.load(json_path)
            payload = json.loads(original_json)
            payload["npz_sha256"] = sha256(npz_path.read_bytes()).hexdigest()
            json_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "array mismatch: rb_weights"):
                CompiledDesign.load(json_path)
            compiled.save(json_path)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            payload["native_grid_xy"][0][0] = 0.0
            json_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exact integer dtype"):
                CompiledDesign.load(json_path)


class FiniteGeometryChecks(unittest.TestCase):
    def finite(self):
        # Different state sizes and unequal histories within the four-endpoint S.
        states = ((0, 3), (1, 2), (0,), (1,), (2,), (3,))
        probabilities = (Fraction(1, 5), Fraction(1, 10), Fraction(3, 20),
                         Fraction(1, 5), Fraction(1, 5), Fraction(3, 20))
        compiled = compile_finite_design(design(), states, np.array(probabilities, dtype=float),
                                         rule="constructed-nonuniform-unbiased-edge-averages")
        return compiled, states, probabilities

    def test_nonuniform_conditioning_matches_independent_fractions(self):
        compiled, states, probabilities = self.finite()
        ordinary = [[Fraction(int(e in state), len(state)) for e in range(4)] for state in states]
        unions = [tuple(sorted({name for e in state for name in compiled.edge_ids[e]})) for state in states]
        expected_rb = []
        for union in unions:
            compatible = [j for j, other in enumerate(unions) if other == union]
            group_p = sum(probabilities[j] for j in compatible)
            expected_rb.append([sum(probabilities[j] * ordinary[j][e] for j in compatible) / group_p
                                for e in range(4)])
        self.assertEqual(compiled.draws, states)
        self.assertIsNone(compiled.m)
        self.assertEqual(compiled.source_group, compiled.base_geometry.source_group)
        self.assertEqual(compiled.query_id, compiled.base_geometry.query_id)
        np.testing.assert_array_equal(compiled.ordinary_weights, np.asarray(ordinary, dtype=float))
        np.testing.assert_allclose(compiled.rb_weights, np.asarray(expected_rb, dtype=float), atol=1e-16, rtol=0)
        np.testing.assert_array_equal(compiled.contrast_rows("ordinary"), compiled.contrast_rows("srs"))
        self.assertIs(compiled.srs_weights, compiled.ordinary_weights)
        for weights in (ordinary, expected_rb):
            for e in range(4):
                self.assertEqual(sum(p * row[e] for p, row in zip(probabilities, weights)), Fraction(1, 4))
        for mode, weights in (("ordinary", ordinary), ("rb", expected_rb)):
            covariance = [[sum(p * (row[i] - Fraction(1, 4)) * (row[j] - Fraction(1, 4))
                               for p, row in zip(probabilities, weights)) for j in range(4)] for i in range(4)]
            np.testing.assert_allclose(compiled.covariance(mode), np.asarray(covariance, dtype=float), atol=1e-16, rtol=0)
        self.assertGreaterEqual(np.linalg.eigvalsh(compiled.covariance("ordinary") - compiled.covariance()).min(), -1e-15)
        self.assertNotEqual(compiled.fingerprint, compiled.base_geometry.fingerprint)
        self.assertEqual(compiled.draw_index(541), compiled.draw_index(541))

    def test_probability_weighted_risk_and_constant_cancellation(self):
        compiled, _, _ = self.finite()
        residual = np.array([1., 4., 7., 19.])
        mean = residual.mean()
        for mode, weights in (("ordinary", compiled.ordinary_weights), ("rb", compiled.rb_weights)):
            error = weights @ residual - mean
            risk = compiled.probabilities @ error**2
            self.assertAlmostEqual(risk, residual @ compiled.covariance(mode) @ residual, places=13)
            np.testing.assert_allclose(compiled.contrast_rows(mode) @ np.ones(4), 0, atol=1e-16)
        # The former equal-probability risk is detectably a different quantity.
        rows = compiled.contrast_rows()
        self.assertGreater(np.max(np.abs(compiled.covariance() - rows.T @ rows / compiled.n_designs)), 1e-3)

    def test_smallest_positive_probability_does_not_erase_conditional_weights(self):
        compiled = compile_finite_design(design(), ((0,), (1,), (2,), (3,), (0, 1)),
                                         (.25, .25, .25, .25, np.nextafter(0., 1.)),
                                         rule="constructed-subnormal-probability")
        np.testing.assert_array_equal(compiled.rb_weights[-1], [.5, .5, 0, 0])
        np.testing.assert_array_equal(compiled.rb_weights.sum(axis=1), np.ones(5))
        np.testing.assert_array_equal(compiled.contrast_rows() @ np.ones(4), np.zeros(5))

    def test_explicit_extra_endpoint_acquisition_is_charged_and_can_condition(self):
        base = design()
        states = tuple((e,) for e in range(4))
        all_endpoints = [base.support_ids] * 4
        compiled = compile_finite_design(base, states, [.25] * 4, rule="constructed-observe-all",
                                         observed_endpoint_sets=all_endpoints)
        np.testing.assert_array_equal(compiled.support_costs, np.full(4, 4))
        np.testing.assert_array_equal(compiled.rb_weights, np.full((4, 4), .25))
        np.testing.assert_array_equal(compiled.covariance(), np.zeros((4, 4)))
        self.assertEqual(len(compiled.endpoint_groups), 1)
        self.assertEqual(compiled.endpoints_for_draw(0), tuple(sorted(base.support_ids)))
        for e in np.flatnonzero(compiled.weights_for_endpoints(base.support_ids)):
            self.assertTrue(set(compiled.edge_ids[e]).issubset(base.support_ids))

    def test_invalid_probability_law_bias_and_observability_are_rejected(self):
        base = design()
        states = [(e,) for e in range(4)]
        for probabilities in ([.2] * 4, [.5, .5, 0, 0], [.5, .5, -.25, .25],
                              [np.nan, .25, .25, .25], [.25, .25], [.4, .3, .2, .1]):
            with self.subTest(probabilities=probabilities), self.assertRaises(ValueError):
                compile_finite_design(base, states, probabilities, rule="invalid")
        for invalid in (((),), ((0, 0),), ((-1,),), ((4,),), ((0.,),), ((True,),)):
            with self.subTest(states=invalid), self.assertRaises(ValueError):
                compile_finite_design(base, invalid, [1], rule="invalid")
        for endpoints in ([()] * 4, [base.support_ids + ("3x3",)] * 4,
                          [base.support_ids + ("0x0",)] * 4, [base.support_ids]):
            with self.assertRaises(ValueError):
                compile_finite_design(base, states, [.25] * 4, rule="invalid",
                                       observed_endpoint_sets=endpoints)

    def test_finite_unavailable_uniform_equivalence_persistence_and_tamper(self):
        unavailable = compile_finite_design(design(()), (), (), rule="empty-fixed-query")
        self.assertFalse(unavailable.available)
        self.assertEqual(unavailable.draws, ())
        self.assertEqual(unavailable.rb_weights.shape, (0, 0))
        with self.assertRaises(UnavailableDesignError):
            unavailable.draw_index(0)
        base = design()
        same = compile_finite_design(base, base.draws, base.probabilities, rule="declared-srs-clone")
        np.testing.assert_allclose(same.rb_weights, base.rb_weights, atol=1e-16, rtol=0)
        np.testing.assert_allclose(same.covariance(), base.covariance(), atol=1e-16, rtol=0)
        compiled, _, _ = self.finite()
        for original in (unavailable, same, compiled):
            with temporary_directory() as tmp:
                json_path, npz_path = original.save(Path(tmp) / "finite")
                reloaded = FiniteObservationDesign.load(json_path)
                self.assertEqual(reloaded.fingerprint, original.fingerprint)
                self.assertEqual(reloaded.draws, original.draws)
                self.assertEqual(reloaded.endpoint_sets, original.endpoint_sets)
                np.testing.assert_array_equal(reloaded.rb_weights, original.rb_weights)
                for array in (reloaded.rb_weights, reloaded.ordinary_weights, reloaded.probabilities,
                              reloaded.support_costs, reloaded.covariance()):
                    with self.assertRaises(ValueError):
                        array.setflags(write=True)
                with np.load(npz_path, allow_pickle=False) as archive:
                    self.assertTrue(all(archive[name].dtype.kind in "ifu" for name in archive.files))
        with temporary_directory() as tmp:
            json_path, npz_path = compiled.save(Path(tmp) / "finite")
            with np.load(npz_path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in archive.files}
            arrays["rb_weights"][0, 0] += .01
            np.savez(npz_path, **arrays)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            payload["npz_sha256"] = sha256(npz_path.read_bytes()).hexdigest()
            json_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "array mismatch: rb_weights"):
                FiniteObservationDesign.load(json_path)


if __name__ == "__main__":
    unittest.main()
