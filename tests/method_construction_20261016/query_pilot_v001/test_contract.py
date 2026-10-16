"""Synthetic-only metadata, geometry, label and population contracts."""

import unittest

import numpy as np

from virtualst.method_construction_20261016.query_pilot_v001.contract import (
    A_GENES, B_GENES, SIX_GENE_IDS, CountCoverage, PilotImageCase, SixGeneCounts,
    build_cardinal_queries, build_tile_queries, evaluate_count_queries,
    metadata_query_eligibility,
)


SUPPORTS = ("0x0", "1x0", "-1x0", "1x1")
GRID = np.array([[0, 0], [1, 0], [-1, 0], [1, 1]], dtype=np.int64)


def image(case_id="B1", supports=SUPPORTS, grid=GRID, embeddings=None, **kwargs):
    if embeddings is None:
        embeddings = np.arange(len(supports) * 3, dtype=float).reshape(len(supports), 3)
    return PilotImageCase(case_id=case_id, source_group="source-" + case_id,
                          support_ids=supports, native_grid_xy=grid,
                          embeddings=embeddings, input_identity="toy-H-" + case_id,
                          image_producer_identity="toy-RNA-blind-producer", **kwargs)


def counts(case_id="B1", supports=SUPPORTS, genes=SIX_GENE_IDS,
           values=None, observed=None):
    if values is None:
        values = np.zeros((len(supports), len(genes)), dtype=float)
    if observed is None:
        observed = np.ones(np.shape(values), dtype=bool)
    return SixGeneCounts(case_id=case_id, source_group="source-" + case_id,
                         support_ids=supports, gene_ids=genes, counts=values,
                         observed=observed, input_identity="toy-counts-" + case_id)


class PilotContractChecks(unittest.TestCase):
    def test_cardinal_query_does_not_inherit_radius_one_point_five_diagonals(self):
        diagonal=image(supports=('0x0','1x1'),grid=np.array([[0,0],[1,1]],dtype=int))
        plan=build_tile_queries(diagonal,tile_origin=(0,0))
        self.assertLess(np.linalg.norm(diagonal.native_grid_xy[0]-diagonal.native_grid_xy[1]),1.5)
        self.assertEqual(len(plan.queries[0].directed_edges),0)
        declared=metadata_query_eligibility(plan,counts(supports=diagonal.support_ids).coverage)
        self.assertFalse(declared.available[0])
        self.assertEqual(declared.reasons[0],'no_internal_cardinal_edges')
    def test_primary_tile_keeps_both_directions_and_excludes_cross_tile_edges(self):
        supports = ("0x0", "1x0", "3x0", "4x0", "8x8")
        grid = np.array([[0, 0], [1, 0], [3, 0], [4, 0], [8, 8]], dtype=int)
        plan = build_tile_queries(image(supports=supports, grid=grid), tile_origin=(0, 0))
        self.assertEqual(tuple(unit.tile_key for unit in plan.queries), ((0, 0), (1, 0), (2, 2)))
        np.testing.assert_array_equal(plan.queries[0].directed_edges, [[0, 1], [1, 0]])
        self.assertEqual(len(plan.queries[1].directed_edges), 0)
        self.assertEqual(len(plan.queries[2].directed_edges), 0)
        # Site3x0 has a neighbor4x0, but that edge crosses the fixed tile boundary.
        # Isolated3x0 within tile0 is not an active coefficient and needs no RNA.
        values = np.zeros((2, 6))
        values[0, 0], values[0, 2] = 2, 7
        values[1, 0], values[1, 2] = 5, 3
        labels = evaluate_count_queries(plan, counts(supports=("0x0", "1x0"), values=values))
        self.assertTrue(labels.available[0])
        self.assertEqual(labels.values[0], (2 * 3 + 5 * 7) / 2)
        self.assertFalse(labels.available[1])
        self.assertEqual(labels.reasons[1], "no_internal_cardinal_edges")
        self.assertTrue(np.isnan(labels.values[1]))

    def test_tile_origin_is_required_explicit_and_changes_the_computational_rule(self):
        case = image(supports=("3x0", "4x0"), grid=np.array([[3, 0], [4, 0]], dtype=int))
        with self.assertRaises(TypeError):
            build_tile_queries(case)
        with self.assertRaises(ValueError):
            build_tile_queries(case, tile_origin=(0., 0))
        original = build_tile_queries(case, tile_origin=(0, 0))
        shifted = build_tile_queries(case, tile_origin=(1, 0))
        self.assertEqual(len(original.queries), 2)
        self.assertTrue(all(len(unit.directed_edges) == 0 for unit in original.queries))
        self.assertEqual(len(shifted.queries), 1)
        self.assertEqual(len(shifted.queries[0].directed_edges), 2)
        self.assertNotEqual(original.query_contract_id, shifted.query_contract_id)

    def test_tile_missing_active_support_is_unavailable_with_original_edges_retained(self):
        case = image(supports=("0x0", "1x0"), grid=np.array([[0, 0], [1, 0]], dtype=int))
        plan = build_tile_queries(case, tile_origin=(0, 0))
        label = evaluate_count_queries(plan, counts(supports=("0x0",)))
        self.assertEqual(len(plan.queries[0].directed_edges), 2)
        self.assertFalse(label.available[0])
        self.assertEqual(label.reasons[0], "missing_count_rows_fixed_support")
        self.assertTrue(np.isnan(label.values[0]))

    def test_original_cardinal_neighbors_and_unit_programs(self):
        self.assertEqual(A_GENES, ("CXCL9", "CXCL10"))
        self.assertEqual(B_GENES, ("CD3D", "CD3E", "CD8A", "CD8B"))
        plan = build_cardinal_queries(image())
        center = plan.queries[0]
        self.assertEqual(center.original_neighbor_ids, ("-1x0", "1x0"))
        self.assertEqual(center.degree, 2)
        self.assertNotIn("1x1", center.original_neighbor_ids)  # Diagonal is excluded.
        self.assertEqual(sum(edge.weight for edge in center.query.kernel), 2)
        values = np.zeros((4, 6))
        values[0, 0] = 5
        values[1, 2] = 8
        values[2, 2] = 12
        labels = evaluate_count_queries(plan, counts(values=values))
        self.assertTrue(labels.available[0])
        self.assertEqual(labels.values[0], 50)  # 5*(8+12)/original degree2.

    def test_missing_original_neighbor_never_changes_geometry_or_denominator(self):
        plan = build_cardinal_queries(image())
        missing = counts(supports=("0x0", "1x0", "1x1"))
        eligibility = metadata_query_eligibility(plan, missing.coverage)
        self.assertFalse(eligibility.available[0])
        self.assertEqual(eligibility.reasons[0], "missing_count_rows_fixed_support")
        self.assertEqual(plan.queries[0].degree, 2)
        labels = evaluate_count_queries(plan, missing)
        self.assertFalse(labels.available[0])
        self.assertTrue(np.isnan(labels.values[0]))

    def test_missing_cd3e_header_makes_entire_a1_query_unavailable(self):
        plan = build_cardinal_queries(image(case_id="A1"))
        five = tuple(g for g in SIX_GENE_IDS if g != "CD3E")
        available = metadata_query_eligibility(plan, counts(case_id="A1", genes=five).coverage)
        self.assertEqual(len(available.available), len(SUPPORTS))
        self.assertFalse(np.any(available.available))
        self.assertTrue(all(reason == "missing_required_gene_headers" for reason in available.reasons))
        labels = evaluate_count_queries(plan, counts(case_id="A1", genes=five))
        self.assertTrue(np.all(np.isnan(labels.values)))

    def test_metadata_population_does_not_depend_on_count_magnitude(self):
        plan = build_cardinal_queries(image())
        zero = counts()
        high = counts(values=np.full((4, 6), 1000.))
        left = metadata_query_eligibility(plan, zero.coverage)
        right = metadata_query_eligibility(plan, high.coverage)
        self.assertEqual(left.fingerprint, right.fingerprint)
        np.testing.assert_array_equal(left.available, right.available)
        self.assertTrue(evaluate_count_queries(plan, zero).available[0])
        self.assertEqual(evaluate_count_queries(plan, zero).values[0], 0)

    def test_unexpected_cell_mask_failure_is_reported_without_population_drop(self):
        plan = build_cardinal_queries(image())
        declared = metadata_query_eligibility(plan, counts().coverage)
        mask = np.ones((4, 6), dtype=bool)
        mask[1, 3] = False
        values = np.zeros((4, 6))
        values[1, 3] = np.nan
        labels = evaluate_count_queries(plan, counts(values=values, observed=mask), declared)
        self.assertFalse(labels.available[0])
        self.assertEqual(labels.reasons[0], "unobserved_required_base")
        self.assertIn(plan.query_ids[0], labels.unexpected_unavailable_query_ids)
        self.assertTrue(np.isnan(labels.values[0]))

    def test_exact_count_id_and_gene_reorder_is_legal(self):
        plan = build_cardinal_queries(image())
        values = np.arange(24, dtype=float).reshape(4, 6)
        original = counts(values=values)
        reordered = counts(supports=tuple(reversed(SUPPORTS)),
                           genes=tuple(reversed(SIX_GENE_IDS)), values=values[::-1, ::-1])
        np.testing.assert_array_equal(evaluate_count_queries(plan, original).values,
                                      evaluate_count_queries(plan, reordered).values)
        self.assertEqual(original.coverage.fingerprint, reordered.coverage.fingerprint)
        totals, complete = reordered.program_totals(SUPPORTS)
        np.testing.assert_array_equal(totals, np.column_stack((values[:, :2].sum(1),
                                                              values[:, 2:].sum(1))))
        self.assertTrue(np.all(complete))

    def test_counts_alignment_marks_absent_rows_and_genes_not_zero(self):
        subset = counts(supports=("1x0",), genes=("CXCL9",), values=[[0]])
        aligned = subset.aligned(("0x0", "1x0"))
        self.assertEqual(aligned.gene_ids, SIX_GENE_IDS)
        self.assertFalse(np.any(aligned.observed[0]))
        self.assertTrue(np.all(np.isnan(aligned.values[0])))
        self.assertTrue(aligned.observed[1, 0])
        self.assertEqual(aligned.values[1, 0], 0)
        self.assertFalse(np.any(aligned.observed[1, 1:]))
        totals, complete = subset.program_totals(("0x0", "1x0"))
        self.assertFalse(np.any(complete))
        self.assertTrue(np.all(np.isnan(totals)))

    def test_grid_is_exact_integer_original_id_geometry(self):
        with self.assertRaises(ValueError):
            image(grid=GRID.astype(float))
        with self.assertRaises(ValueError):
            image(supports=("0x0", "2x0", "-1x0", "1x1"))
        with self.assertRaises(ValueError):
            image(grid=np.array([[0, 0], [0, 0], [-1, 0], [1, 1]]))
        with self.assertRaises(ValueError):
            image(rna_blind=False)

    def test_observed_counts_are_exact_nonnegative_integers_and_ids_unique(self):
        with self.assertRaises(ValueError):
            counts(supports=("0x0", "0x0"))
        with self.assertRaises(ValueError):
            counts(genes=("CXCL9", "CXCL9"))
        with self.assertRaises(ValueError):
            counts(genes=("other",))
        with self.assertRaises(ValueError):
            counts(values=np.full((4, 6), .5))
        with self.assertRaises(ValueError):
            counts(values=np.full((4, 6), -1.))
        with self.assertRaises(ValueError):
            counts(values=np.full((4, 6), np.nan))

    def test_isolated_center_is_retained_unavailable(self):
        isolated = image(supports=("0x0",), grid=np.array([[0, 0]], dtype=int))
        plan = build_cardinal_queries(isolated)
        self.assertEqual(len(plan.queries), 1)
        self.assertEqual(plan.queries[0].degree, 0)
        labels = evaluate_count_queries(plan, counts(supports=("0x0",)))
        self.assertFalse(labels.available[0])
        self.assertEqual(labels.reasons[0], "no_original_cardinal_neighbors")
        self.assertTrue(np.isnan(labels.values[0]))

    def test_case_identity_and_declared_plan_mismatch_reject(self):
        plan = build_cardinal_queries(image())
        with self.assertRaises(ValueError):
            evaluate_count_queries(plan, counts(case_id="C1"))
        other = build_cardinal_queries(image(case_id="C1"))
        other_coverage = CountCoverage("C1", "source-C1", SUPPORTS, SIX_GENE_IDS, "meta-C1")
        with self.assertRaises(ValueError):
            evaluate_count_queries(plan, counts(), metadata_query_eligibility(other, other_coverage))

    def test_defensive_arrays_and_h_only_plan_lineage(self):
        values = np.ones((4, 3))
        case = image(embeddings=values, provenance={"selection": "fixed-metadata-v1"})
        plan = build_cardinal_queries(case)
        values[:] = 999
        self.assertEqual(case.embeddings[0, 0], 1)
        with self.assertRaises(ValueError):
            case.embeddings.setflags(write=True)
        with self.assertRaises(ValueError):
            case.native_grid_xy.setflags(write=True)
        self.assertEqual(plan.image_input_identity, case.input_identity)
        self.assertEqual(plan.image_producer_identity, case.image_producer_identity)
        self.assertTrue(all(q.query.query_contract_id == plan.query_contract_id for q in plan.queries))


if __name__ == "__main__":
    unittest.main()
