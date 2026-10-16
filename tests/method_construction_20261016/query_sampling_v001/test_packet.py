"""Exact constructed acquisition laws; no real counts, image data, or fitting."""

from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path
import tempfile
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import (
    FiniteObservationDesign, compile_geometry,
)
from virtualst.method_construction_20261016.query_sampling_v001.packet import (
    PACKET_RULE, PADDED_SRS_RULE, acquisition_metadata, active_support_ids,
    compile_packet_design, compile_padded_srs_design, packet_partition,
)


def geometry(points):
    return compile_geometry(tuple(f"{x}x{y}" for x, y in points),
                            np.asarray(points, dtype=np.int64).reshape(-1, 2),
                            query_id="constructed-query", source_group="constructed-source",
                            geometry_input_id="constructed-catalogue")


def temporary_directory():
    root = (Path(__file__).resolve().parents[3] / "work" / "method_construction_20261016"
            / "query_sampling_v001" / "geometry")
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


class PacketChecks(unittest.TestCase):
    def assert_exact_design_law(self, compiled):
        metadata = acquisition_metadata(compiled)
        probabilities = tuple(Fraction(value) for value in metadata["probability_fractions"])
        if not compiled.available:
            self.assertEqual(probabilities, ())
            return
        self.assertEqual(sum(probabilities), 1)
        for e in range(compiled.n_edges):
            mean = sum(p * Fraction(int(e in state), len(state))
                       for p, state in zip(probabilities, compiled.draws))
            self.assertEqual(mean, Fraction(1, compiled.n_edges))
        np.testing.assert_array_equal(compiled.probabilities, np.asarray(probabilities, dtype=float))
        np.testing.assert_array_equal(compiled.support_costs, np.full(compiled.n_designs, metadata["support_budget"]))
        active = set(metadata["active_support_ids"])
        for i, endpoints in enumerate(compiled.endpoint_sets):
            self.assertTrue(set(endpoints).issubset(active))
            for e in np.flatnonzero(compiled.rb_weights[i]):
                self.assertTrue(set(compiled.edge_ids[e]).issubset(endpoints))
        np.testing.assert_allclose(compiled.probabilities @ compiled.rb_weights,
                                   compiled.uniform_weights, atol=1e-14, rtol=0)
        self.assertGreaterEqual(np.linalg.eigvalsh(compiled.covariance("ordinary") - compiled.covariance()).min(), -1e-14)

    def test_full_native_tile_exact_seven_packet_partition(self):
        base = geometry(tuple((x, y) for y in range(4) for x in range(4)))
        partition = packet_partition(base)
        self.assertEqual(tuple(map(len, partition)), (4, 4, 4, 4, 4, 2, 2))
        expected_cycles = []
        for x, y in ((0, 0), (0, 2), (1, 1), (2, 0), (2, 2)):
            vertices = {(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)}
            ids = {f"{a}x{b}" for a, b in vertices}
            expected_cycles.append(tuple(e for e, edge in enumerate(base.edge_ids) if set(edge).issubset(ids)))
        self.assertEqual(partition[:5], tuple(expected_cycles))
        remaining = tuple(e for e in range(24) if e not in {j for cycle in expected_cycles for j in cycle})
        self.assertEqual(partition[5:], (remaining[:2], remaining[2:]))
        self.assertEqual(sorted(e for packet in partition for e in packet), list(range(24)))
        compiled = compile_packet_design(base)
        self.assertEqual(compiled.rule, PACKET_RULE)
        self.assertEqual(compiled.n_designs, 7)
        self.assertEqual(len(compiled.endpoint_groups), 7)
        self.assert_exact_design_law(compiled)
        metadata = acquisition_metadata(compiled)
        self.assertEqual(metadata["packets_edge_indices"], partition)
        self.assertEqual(metadata["active_local_slots"], tuple(range(16)))
        self.assertEqual(metadata["support_cost_probability_fractions"], ((4, "1"),))
        self.assertEqual(metadata["probability_fractions"], ("1/6",) * 5 + ("1/12",) * 2)
        self.assertTrue(metadata["edge_partition_verified"])
        self.assertAlmostEqual(np.trace(compiled.covariance()), .25, places=14)
        with self.assertRaises(TypeError):
            metadata["support_budget"] = 3

    def test_full_native_padded_srs_has_900_histories_and_correct_final_risk(self):
        base = geometry(tuple((x, y) for y in range(4) for x in range(4)))
        compiled = compile_padded_srs_design(base)
        self.assertEqual(compiled.rule, PADDED_SRS_RULE)
        self.assertEqual(compiled.n_designs, 900)
        self.assert_exact_design_law(compiled)
        # Independent history count: all native edge pairs, each active padding.
        expected_histories = 0
        for f in combinations(base.edge_ids, 2):
            observed = set(f[0]).union(f[1])
            expected_histories += comb(16 - len(observed), 4 - len(observed))
        self.assertEqual(expected_histories, 900)
        self.assertAlmostEqual(np.trace(compiled.covariance()), .4161092531, delta=5e-11)
        self.assertAlmostEqual(np.trace(compiled.covariance("ordinary")), 11 / 24, places=13)
        self.assertAlmostEqual(np.trace(base.covariance()), .4420289855, delta=5e-11)
        self.assertGreater(np.max(np.abs(compiled.rb_weights - compiled.ordinary_weights)), .1)
        # These two different acquisition operators have no universal risk order.
        difference = compile_packet_design(base).covariance() - compiled.covariance()
        eigenvalues = np.linalg.eigvalsh(difference)
        self.assertLess(eigenvalues.min(), -1e-3)
        self.assertGreater(eigenvalues.max(), 1e-3)

    def test_incomplete_greedy_tie_uses_original_rowmajor_slots(self):
        points = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))
        base = geometry(points)
        partition = packet_partition(base)
        first_ids = {"0x0", "1x0", "0x1", "1x1"}
        expected_first = tuple(e for e, edge in enumerate(base.edge_ids) if set(edge).issubset(first_ids))
        self.assertEqual(partition[0], expected_first)
        self.assertEqual(tuple(map(len, partition)), (4, 3))
        self.assertEqual(partition[1], tuple(e for e in range(7) if e not in expected_first))
        reversed_base = geometry(points[::-1])
        self.assertEqual(packet_partition(reversed_base), partition)
        shifted_base = geometry(tuple((x - 4, y + 8) for x, y in points))
        # Greedy geometry ties use the fixed local slots even on negative tiles.
        first_edges = [tuple(sorted(shifted_base.support_ids[int(i)] for i in edge))
                       for edge in shifted_base.edges[list(packet_partition(shifted_base)[0])]]
        shifted_first = {f"{x - 4}x{y + 8}" for x, y in ((0, 0), (1, 0), (0, 1), (1, 1))}
        self.assertTrue(all(set(edge).issubset(shifted_first) for edge in first_edges))
        for compile_design in (compile_packet_design, compile_padded_srs_design):
            self.assert_exact_design_law(compile_design(base))

    def test_uniform_active_padding_excludes_isolated_catalogue_vertices(self):
        points = ((0, 0), (1, 0), (2, 0), (0, 3), (1, 3), (2, 3), (3, 1))
        base = geometry(points)
        self.assertEqual(base.n_edges, 4)
        self.assertEqual(active_support_ids(base), ("0x0", "1x0", "2x0", "0x3", "1x3", "2x3"))
        packet = compile_packet_design(base)
        srs = compile_padded_srs_design(base)
        self.assertEqual(packet.n_designs, 6)
        self.assertEqual(srs.n_designs, 10)
        self.assertEqual(acquisition_metadata(packet)["probability_fractions"], ("1/6",) * 6)
        self.assertEqual(sorted(CounterFraction(acquisition_metadata(srs)["probability_fractions"]).items()),
                         [("1/18", 6), ("1/6", 4)])
        for compiled in (packet, srs):
            self.assert_exact_design_law(compiled)
            self.assertTrue(all("3x1" not in endpoints for endpoints in compiled.endpoint_sets))
            self.assertEqual(acquisition_metadata(compiled)["support_cost_probability_fractions"], ((4, "1"),))

    def test_no_edges_and_small_active_census(self):
        for points in ((), ((0, 0), (1, 1))):
            base = geometry(points)
            self.assertEqual(packet_partition(base), ())
            for compile_design in (compile_packet_design, compile_padded_srs_design):
                compiled = compile_design(base)
                self.assertFalse(compiled.available)
                self.assert_exact_design_law(compiled)
                self.assertEqual(acquisition_metadata(compiled)["support_budget"], 0)
        for points in (((0, 0), (1, 0)), ((0, 0), (1, 0), (2, 0)),
                       ((0, 0), (1, 0), (2, 0), (3, 0)), ((0, 0), (1, 0), (0, 1), (1, 1))):
            for compile_design in (compile_packet_design, compile_padded_srs_design):
                compiled = compile_design(geometry(points))
                self.assert_exact_design_law(compiled)
                self.assertEqual(acquisition_metadata(compiled)["support_budget"], len(points))
                np.testing.assert_allclose(compiled.rb_weights,
                                           np.tile(compiled.uniform_weights, (compiled.n_designs, 1)), atol=1e-16)
                np.testing.assert_allclose(compiled.covariance(), 0, atol=1e-30)

    def test_packet_and_padded_srs_persist_exact_final_S_law(self):
        base = geometry(((0, 0), (1, 0), (2, 0), (0, 3), (1, 3), (2, 3)))
        for compile_design in (compile_packet_design, compile_padded_srs_design):
            original = compile_design(base)
            with temporary_directory() as tmp:
                path = Path(tmp) / "acquisition"
                original.save(path)
                reloaded = FiniteObservationDesign.load(path)
                self.assertEqual(reloaded.fingerprint, original.fingerprint)
                self.assertEqual(dict(acquisition_metadata(reloaded)), dict(acquisition_metadata(original)))
                np.testing.assert_array_equal(reloaded.rb_weights, original.rb_weights)
                np.testing.assert_array_equal(reloaded.covariance(), original.covariance())


def CounterFraction(values):
    return {value: values.count(value) for value in set(values)}


if __name__ == "__main__":
    unittest.main()
