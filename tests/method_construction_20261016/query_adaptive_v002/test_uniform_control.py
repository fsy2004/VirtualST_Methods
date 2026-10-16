"""The uniform two-round control is the frozen padded-SRS final-S law."""
import unittest

import numpy as np

from virtualst.method_construction_20261016.query_sampling_v001.geometry import compile_geometry
from virtualst.method_construction_20261016.query_sampling_v001.packet import compile_padded_srs_design
from virtualst.method_construction_20261016.query_sampling_v001.inference import HOnlyQueryContext, SIX_GENE_IDS
from virtualst.method_construction_20261016.query_adaptive_v002.contract import PreparedContext, AdaptiveCounts
from virtualst.method_construction_20261016.query_adaptive_v002.inference import final_endpoint_sets, reconstruct_final


class ExistingControlIdentity(unittest.TestCase):
    def test_uniform_pilot_and_second_reproduce_padded_SRS_probabilities_and_RB(self):
        graphs = [
            [(0, 0), (1, 0)],
            [(0, 0), (1, 0), (2, 0)],
            [(0, 0), (0, 1), (0, 3), (1, 3), (3, 0), (3, 1)],
            [(x, y) for y in range(2) for x in range(3)],
            [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (3, 3)],
            [(x, y) for y in range(4) for x in range(4)],
        ]
        for graph_index, points in enumerate(graphs):
            with self.subTest(graph=graph_index):
                xy = np.asarray(points, dtype=np.int64)
                ids = tuple(f"{x}x{y}" for x, y in points)
                design = compile_geometry(ids, xy, query_id="invented-control",
                    source_group="invented-held", geometry_input_id="invented-catalogue")
                old = compile_padded_srs_design(design)
                context = HOnlyQueryContext(design.fingerprint, ids, np.zeros((len(ids), 8)),
                                           "invented-PCA8", "invented-H")
                prepared = PreparedContext(design, context)
                counts = {ident: np.asarray([(j+k+1) % 5 for k in range(6)], float)
                          for j, ident in enumerate(ids)}
                edge_t = np.asarray([(counts[a][:2].sum()*counts[b][2:].sum()
                                     + counts[b][:2].sum()*counts[a][2:].sum())/2
                                     for a, b in design.edge_ids])
                final_sets = final_endpoint_sets(prepared)
                old_sets = {frozenset(s): s for s in old.unique_endpoint_sets}
                self.assertEqual(len(final_sets), len(old_sets))
                self.assertTrue({frozenset(s) for s in final_sets} == set(old_sets),
                                "The two uniform laws must support the same endpoint sets")
                def uniform(i, pilot):
                    values = np.ones(design.n_edges)
                    values[i] = 0.
                    return values
                for final_ids in final_sets:
                    observed = AdaptiveCounts(design.fingerprint, final_ids, SIX_GENE_IDS,
                        np.stack([counts[x] for x in final_ids]), prepared.identity,
                        "invented-final", "final")
                    prediction = reconstruct_final(prepared, observed, uniform)
                    old_ids = old_sets[frozenset(final_ids)]
                    old_index = old.endpoint_groups[old_ids][0]
                    np.testing.assert_allclose(prediction.coefficients,
                        old.rb_weights[old_index], rtol=2e-13, atol=2e-14)
                    self.assertAlmostEqual(prediction.probability,
                                           old.group_probabilities[old_ids], places=13)
                    self.assertAlmostEqual(prediction.value,
                        float(old.rb_weights[old_index] @ edge_t), places=11)


if __name__ == "__main__":
    unittest.main()
