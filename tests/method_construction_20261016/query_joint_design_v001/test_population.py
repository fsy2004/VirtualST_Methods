"""Invented native-geometry checks; no real payload, learner or efficacy test."""

from collections import defaultdict
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import combinations, product
from math import comb
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_joint_design_v001 import (
    JointPopulation, compile_joint_population,
)
from virtualst.method_construction_20261016.query_sampling_v001.geometry import (
    UnavailableDesignError, compile_finite_design, compile_geometry,
)
from virtualst.method_construction_20261016.query_sampling_v001.packet import (
    compile_packet_design, compile_padded_srs_design,
)


FULL_TILE = tuple((x, y) for y in range(4) for x in range(4))
PATH_FIVE = ((0, 0), (1, 0), (2, 0), (2, 1), (3, 1))


def base_geometry(points=PATH_FIVE, **kwargs):
    defaults = dict(query_id="invented-query", source_group="invented-source",
                    geometry_input_id="invented-native-catalogue")
    defaults.update(kwargs)
    return compile_geometry(tuple(f"{x}x{y}" for x, y in points),
                            np.asarray(points, dtype=np.int64).reshape(-1, 2), **defaults)


def fraction_reference(population, design, packet):
    """Independent exact q: sum weighted ordinary rows by FINAL observed S.

    Probabilities are reconstructed from the declared original law and its
    number of padding completions, without consulting floating RB rows.
    """
    active = {name for edge in design.edge_ids for name in edge}
    masses = defaultdict(Fraction)
    for draw, observed in zip(design.draws, design.endpoint_sets):
        natural = {name for e in draw for name in design.edge_ids[e]}
        multiplicity = comb(len(active) - len(natural),
                            population.endpoint_budget - len(natural))
        original_p = Fraction(len(draw), design.n_edges) if packet else Fraction(1, design.base_geometry.n_designs)
        for e in draw:
            masses[(observed, e)] += original_p / multiplicity / len(draw)
    return np.asarray([float(masses[(population.endpoint_sets[s], int(e))])
                       for s, e in zip(population.state_indices, population.edge_indices)])


class JointPopulationChecks(unittest.TestCase):
    def test_full_tile_exact_counts_order_and_original_edges(self):
        base = base_geometry(FULL_TILE)
        domain = compile_joint_population(base)
        self.assertIsInstance(domain, JointPopulation)
        self.assertEqual((domain.endpoint_budget, domain.n_states, domain.n_variables, domain.n_edges),
                         (4, 1415, 2184, 24))
        self.assertEqual(sum(len(edges) ** 2 for edges in domain.edge_lists), 3984)
        self.assertEqual(domain.endpoint_sets, tuple(sorted(domain.endpoint_sets)))
        self.assertEqual(domain.edge_ids, base.edge_ids)
        expected = []
        for endpoints in combinations(sorted(base.support_ids), 4):
            edges = tuple(e for e, edge in enumerate(base.edge_ids) if set(edge) <= set(endpoints))
            if edges:
                expected.append((endpoints, edges))
        self.assertEqual(tuple(zip(domain.endpoint_sets, domain.edge_lists)), tuple(expected))
        self.assertEqual(domain.offsets.shape, (domain.n_states + 1,))
        self.assertEqual((domain.offsets[0], domain.offsets[-1]), (0, domain.n_variables))
        for s, edges in enumerate(domain.edge_lists):
            interval = slice(domain.offsets[s], domain.offsets[s + 1])
            np.testing.assert_array_equal(domain.edge_indices[interval], edges)
            np.testing.assert_array_equal(domain.state_indices[interval], s)
        for array in (domain.offsets, domain.state_indices, domain.edge_indices):
            self.assertEqual(array.dtype, np.int64)

    def test_full_support_reference_has_exact_combinatorial_normalization(self):
        domain = compile_joint_population(base_geometry(FULL_TILE))
        q0_exact = Fraction(1, 24 * comb(14, 2))
        self.assertEqual(q0_exact * domain.n_variables, 1)
        np.testing.assert_array_equal(domain.reference_q, np.full(2184, float(q0_exact)))
        self.assertTrue(np.all(domain.reference_q > 0))
        for e in range(domain.n_edges):
            count = int(np.count_nonzero(domain.edge_indices == e))
            self.assertEqual(count, 91)
            self.assertEqual(count * q0_exact, Fraction(1, 24))
        np.testing.assert_allclose(domain.edge_masses(domain.reference_q), domain.edge_mass,
                                   atol=1e-16, rtol=0)
        np.testing.assert_allclose(domain.reference_p,
                                   np.asarray([len(edges) for edges in domain.edge_lists]) / 2184,
                                   atol=1e-18, rtol=0)
        self.assertAlmostEqual(float(domain.reference_p.sum()), 1, places=14)
        self.assertIsNone(domain.validate_mass(domain.reference_q))

    def test_incomplete_graph_and_isolated_catalogue_rows_remain_distinct(self):
        points = PATH_FIVE + ((0, 3),)
        base = base_geometry(points)
        domain = compile_joint_population(base)
        self.assertIs(domain.base_geometry, base)
        self.assertEqual(domain.support_ids, base.support_ids)
        np.testing.assert_array_equal(domain.native_grid_xy, base.native_grid_xy)
        self.assertEqual((domain.endpoint_budget, domain.n_states, domain.n_edges), (4, 5, 4))
        self.assertFalse(any("0x3" in endpoints for endpoints in domain.endpoint_sets))
        for endpoints, edges in zip(domain.endpoint_sets, domain.edge_lists):
            expected = tuple(e for e, edge in enumerate(base.edge_ids) if set(edge) <= set(endpoints))
            self.assertEqual(edges, expected)
            self.assertTrue(edges)
        np.testing.assert_allclose(domain.edge_masses(domain.reference_q), np.full(4, .25),
                                   atol=1e-16, rtol=0)

    def test_edge_empty_fixed_query_is_explicitly_unavailable(self):
        for points in ((), ((0, 0),), ((0, 0), (1, 1)), ((0, 0), (3, 3))):
            with self.subTest(points=points), self.assertRaises(UnavailableDesignError):
                compile_joint_population(base_geometry(points))
        with self.assertRaisesRegex(ValueError, "CompiledDesign"):
            compile_joint_population(object())

    def test_whole_active_census_has_one_state_uniform_row_and_zero_contrast(self):
        for points in (((0, 0), (1, 0)), ((0, 0), (1, 0), (2, 0)),
                       ((0, 0), (1, 0), (0, 1), (1, 1))):
            domain = compile_joint_population(base_geometry(points))
            self.assertEqual(domain.n_states, 1)
            self.assertEqual(domain.n_variables, domain.n_edges)
            np.testing.assert_array_equal(domain.reference_q, domain.edge_mass)
            np.testing.assert_array_equal(domain.reference_p, [1])
            weights = domain.reference_q / domain.reference_p[0]
            contrast = weights - domain.edge_mass
            np.testing.assert_array_equal(contrast, np.zeros(domain.n_edges))
            residual = np.arange(domain.n_edges, dtype=float) + 2
            self.assertEqual(float((contrast @ residual) ** 2), 0)

    def test_state_and_edge_sums_use_the_flat_variable_order(self):
        domain = compile_joint_population(base_geometry())
        vector = np.arange(1, domain.n_variables + 1, dtype=float)
        np.testing.assert_array_equal(domain.state_probabilities(vector),
                                      [sum(vector[i] for i, s0 in enumerate(domain.state_indices) if s0 == s)
                                       for s in range(domain.n_states)])
        np.testing.assert_array_equal(domain.edge_masses(vector),
                                      [sum(vector[i] for i, e0 in enumerate(domain.edge_indices) if e0 == e)
                                       for e in range(domain.n_edges)])

    def test_mass_validation_rejects_shape_nonfinite_negative_and_wrong_marginal(self):
        domain = compile_joint_population(base_geometry())
        bad_vectors = [domain.reference_q[:-1], domain.reference_q[:, None],
                       domain.reference_q.astype(complex) + 1j,
                       domain.reference_q * 2]
        for value in (np.nan, np.inf, -1e-30):
            q = domain.reference_q.copy()
            q[0] = value
            bad_vectors.append(q)
        q = domain.reference_q.copy()
        q[0] += .001
        different_edge = int(np.flatnonzero(domain.edge_indices != domain.edge_indices[0])[0])
        q[different_edge] -= .001
        bad_vectors.append(q)
        for q in bad_vectors:
            with self.subTest(q=q), self.assertRaises(ValueError):
                domain.validate_mass(q)
        for atol in (-1, np.nan, np.inf, True):
            with self.subTest(atol=atol), self.assertRaises(ValueError):
                domain.validate_mass(domain.reference_q, atol=atol)

    def test_lift_reference_is_feasible_and_obeys_each_coordinate_floor(self):
        domain = compile_joint_population(base_geometry())
        extreme = domain.linear_minimizer(np.arange(domain.n_variables, dtype=float), 0)
        for eta in (0, .05, .7, 1):
            lifted = domain.lift_reference(extreme, eta)
            domain.validate_mass(lifted)
            np.testing.assert_array_equal(lifted, (1 - eta) * extreme + eta * domain.reference_q)
            self.assertTrue(np.all(lifted >= eta * domain.reference_q))
            self.assertAlmostEqual(float(domain.state_probabilities(lifted).sum()), 1, places=14)
        for eta in (-.01, 1.01, np.nan, np.inf, True, ".05", .05 + 1j):
            for call in (lambda: domain.lift_reference(extreme, eta),
                         lambda: domain.linear_minimizer(extreme, eta)):
                with self.subTest(eta=eta), self.assertRaises(ValueError):
                    call()
        with self.assertRaises(ValueError):
            domain.lift_reference(np.zeros(domain.n_variables), .05)

    def test_lmo_matches_independent_product_extrema_on_a_tiny_graph(self):
        domain = compile_joint_population(base_geometry())
        gradient = np.random.default_rng(17).normal(size=domain.n_variables)
        choices = [tuple(i for i, edge in enumerate(domain.edge_indices) if edge == e)
                   for e in range(domain.n_edges)]
        self.assertEqual(int(np.prod([len(indices) for indices in choices])), 81)
        for eta in (0, .05, 1):
            actual = domain.linear_minimizer(gradient, eta)
            domain.validate_mass(actual)
            objectives = []
            for selected in product(*choices):
                q = eta * domain.reference_q.copy()
                for e, i in enumerate(selected):
                    q[i] += (1 - eta) / domain.n_edges
                objectives.append(float(gradient @ q))
            self.assertAlmostEqual(float(gradient @ actual), min(objectives), places=14)
            self.assertTrue(np.all(actual >= eta * domain.reference_q))

    def test_lmo_ties_choose_first_lexicographic_state_for_each_edge(self):
        domain = compile_joint_population(base_geometry())
        actual = domain.linear_minimizer(np.zeros(domain.n_variables), 0)
        expected = np.zeros(domain.n_variables)
        for e in range(domain.n_edges):
            expected[next(i for i, edge in enumerate(domain.edge_indices) if edge == e)] = 1 / domain.n_edges
        np.testing.assert_array_equal(actual, expected)
        for gradient in (np.zeros(domain.n_variables - 1),
                         np.full(domain.n_variables, np.nan),
                         np.ones(domain.n_variables, dtype=complex) + 1j):
            with self.assertRaises(ValueError):
                domain.linear_minimizer(gradient, .05)

    def test_packet_and_padded_srs_map_probability_weighted_final_states(self):
        for points in (FULL_TILE, PATH_FIVE + ((0, 3),)):
            base = base_geometry(points)
            domain = compile_joint_population(base)
            for packet, compiler in ((True, compile_packet_design), (False, compile_padded_srs_design)):
                old = compiler(base)
                mapped = domain.reference_from_design(old)
                expected = fraction_reference(domain, old, packet)
                np.testing.assert_allclose(mapped, expected, atol=2e-16, rtol=0)
                domain.validate_mass(mapped)
                p = domain.state_probabilities(mapped)
                for s, endpoints in enumerate(domain.endpoint_sets):
                    probability = sum(float(old.probabilities[h]) for h, value in enumerate(old.endpoint_sets)
                                      if value == endpoints)
                    self.assertAlmostEqual(float(p[s]), probability, places=14)
                self.assertGreater(len(set(old.probabilities)), 1)
                if not packet:
                    self.assertLess(len(old.unique_endpoint_sets), old.n_designs)
                wrong_uniform = np.zeros(domain.n_variables)
                lookup = {endpoints: s for s, endpoints in enumerate(domain.endpoint_sets)}
                for endpoints, row in zip(old.endpoint_sets, old.rb_weights):
                    s = lookup[endpoints]
                    wrong_uniform[domain.offsets[s]:domain.offsets[s + 1]] += row[list(domain.edge_lists[s])] / old.n_designs
                self.assertGreater(float(np.max(np.abs(wrong_uniform - mapped))), 1e-4)

    def test_weighted_duplicate_histories_map_without_history_shortcuts(self):
        base = base_geometry()
        domain = compile_joint_population(base)
        observed = []
        for e in range(base.n_edges):
            legal = [s for s in domain.endpoint_sets if set(base.edge_ids[e]) <= set(s)]
            observed.append(legal[0])
        e0_other = next(s for s in domain.endpoint_sets
                        if s != observed[0] and set(base.edge_ids[0]) <= set(s))
        states = ((0,), (0,)) + tuple((e,) for e in range(1, base.n_edges))
        probabilities = np.asarray([1 / 16, 3 / 16] + [1 / 4] * 3)
        final = (observed[0], e0_other) + tuple(observed[1:])
        old = compile_finite_design(base, states, probabilities, rule="invented-weighted-duplicates",
                                    observed_endpoint_sets=final)
        q = domain.reference_from_design(old)
        expected = np.zeros(domain.n_variables)
        for state, p, endpoints in zip(states, probabilities, final):
            s = domain.endpoint_sets.index(endpoints)
            variable = domain.offsets[s] + domain.edge_lists[s].index(state[0])
            expected[variable] += p
        np.testing.assert_array_equal(q, expected)
        self.assertEqual(float(q.sum()), 1)

    def test_mapping_requires_same_base_and_explicit_exact_B_observations(self):
        base = base_geometry()
        domain = compile_joint_population(base)
        with self.assertRaisesRegex(ValueError, "exact-B"):
            domain.reference_from_design(base)
        other = base_geometry(geometry_input_id="other-invented-native-input")
        with self.assertRaisesRegex(ValueError, "same base geometry"):
            domain.reference_from_design(compile_packet_design(other))
        with self.assertRaisesRegex(ValueError, "finite design"):
            domain.reference_from_design(object())
        census = base_geometry(((0, 0), (1, 0)))
        census_domain = compile_joint_population(census)
        np.testing.assert_array_equal(census_domain.reference_from_design(census), [1])

    def test_fingerprint_and_ancestry_are_deterministic_and_input_order_specific(self):
        first = compile_joint_population(base_geometry())
        second = compile_joint_population(base_geometry())
        reordered = compile_joint_population(base_geometry(tuple(reversed(PATH_FIVE))))
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.base_fingerprint, first.base_geometry.fingerprint)
        self.assertEqual(first.query_id, "invented-query")
        self.assertEqual(first.source_group, "invented-source")
        self.assertEqual(first.endpoint_sets, reordered.endpoint_sets)
        self.assertEqual(first.edge_ids, reordered.edge_ids)
        self.assertNotEqual(first.fingerprint, reordered.fingerprint)

    def test_all_arrays_are_deeply_immutable_and_fields_are_frozen(self):
        domain = compile_joint_population(base_geometry())
        old = compile_padded_srs_design(domain.base_geometry)
        arrays = [domain.native_grid_xy, domain.state_indices, domain.edge_indices, domain.offsets,
                  domain.reference_q, domain.reference_p, domain.edge_mass,
                  domain.state_probabilities(domain.reference_q), domain.edge_masses(domain.reference_q),
                  domain.lift_reference(domain.reference_q, .05),
                  domain.linear_minimizer(np.zeros(domain.n_variables), .05),
                  domain.reference_from_design(old)]
        for array in arrays:
            with self.subTest(shape=array.shape), self.assertRaises(ValueError):
                array.setflags(write=True)
        with self.assertRaises(FrozenInstanceError):
            domain.query_id = "altered"
        with self.assertRaises(TypeError):
            domain.edge_lists[0][0] = 2

    def test_compilation_and_reference_mapping_reject_derived_array_tampering(self):
        base = base_geometry()
        altered = base.edges.copy()
        altered[0] = altered[1]
        object.__setattr__(base, "edges", altered)
        with self.assertRaisesRegex(ValueError, "array mismatch: edges"):
            compile_joint_population(base)
        base = base_geometry()
        object.__setattr__(base, "fingerprint", "f" * 64)
        with self.assertRaisesRegex(ValueError, "mismatch: fingerprint"):
            compile_joint_population(base)
        base = base_geometry()
        domain = compile_joint_population(base)
        old = compile_padded_srs_design(base)
        altered = old.rb_weights.copy()
        altered[0, 0] += .001
        object.__setattr__(old, "rb_weights", altered)
        with self.assertRaisesRegex(ValueError, "array mismatch: rb_weights"):
            domain.reference_from_design(old)


if __name__ == "__main__":
    unittest.main()
