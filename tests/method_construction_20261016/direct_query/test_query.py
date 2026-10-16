"""Tiny deterministic query contracts; no real-data intake or scientific fit."""

import unittest

import numpy as np

from virtualst.method_construction_20261016.direct_query.query import (
    BaseCoefficient,
    DirectedKernelTerm,
    FixedQuery,
    NativeField,
    SparseLinearForm,
    corrected_count_query,
    finite_law_query,
    mean_product_query,
    second_moment_query,
)


def form(name, *coefficients):
    return SparseLinearForm(name, tuple(BaseCoefficient(*v) for v in coefficients))


def query(forms, edges, name="instance-1", **kwargs):
    return FixedQuery(
        query_id=name,
        query_contract_id="prospective-rule-1",
        forms=tuple(forms),
        kernel=tuple(DirectedKernelTerm(*edge) for edge in edges),
        kernel_identity="fixed-native-geometry-v1",
        **kwargs,
    )


def field(values, support_ids=("s1", "s2"), gene_ids=("g1", "g2"),
          observed=None, identity="toy-input-v1"):
    values = np.asarray(values, dtype=float)
    if observed is None:
        observed = np.ones(values.shape, dtype=bool)
    return NativeField(values, observed, support_ids, gene_ids, identity)


class QueryContracts(unittest.TestCase):
    def test_overlap_uses_common_base_even_for_different_region_ids(self):
        q = query([
            form("region-left", ("s1", "g1", 1), ("s2", "g1", 2)),
            form("region-right", ("s2", "g1", 3), ("s2", "g2", 1)),
        ], [("region-left", "region-right", 2)])
        counts = field([[2, 5], [3, 7]])
        result = corrected_count_query(q, counts)
        self.assertTrue(result.available)
        # (2+2*3)*(3*3+7) - (2*3)*3 = 110.
        self.assertEqual(result.value, 110)
        self.assertEqual(mean_product_query(q, counts, "mean-v1").value, 128)

    def test_disjoint_native_support_shared_gene_has_no_correction(self):
        q = query([
            form("a", ("s1", "g1", 2)),
            form("b", ("s2", "g1", 3)),
        ], [("a", "b", 1)])
        self.assertEqual(corrected_count_query(q, field([[2, 0], [3, 0]])).value, 36)

    def test_multiple_kernel_terms_use_fixed_total_weight(self):
        q = query([form("a", ("s1", "g1", 1)), form("b", ("s2", "g1", 1))],
                  [("a", "a", 1), ("a", "b", 3)])
        observed = field([[2, 0], [3, 0]])
        # Corrected self-product2 and cross-product6, with total kernel mass4.
        self.assertEqual(corrected_count_query(q, observed).value, 5)
        self.assertEqual(mean_product_query(q, observed, "mean-v1").value, 5.5)

    def test_missing_nonzero_gene_or_mask_is_unavailable_without_renormalization(self):
        q = query([
            form("a", ("s1", "g1", 1)),
            form("b", ("s2", "absent", 1)),
        ], [("a", "a", 1), ("a", "b", 3)])
        result = corrected_count_query(q, field([[2, 0], [3, 0]]))
        self.assertFalse(result.available)
        self.assertIsNone(result.value)
        self.assertEqual(result.reason, "missing_gene_ids")
        masked = field([[2, 5], [np.nan, 7]], observed=[[True, True], [False, True]])
        q2 = query([form("a", ("s2", "g1", 1))], [("a", "a", 1)])
        result = corrected_count_query(q2, masked)
        self.assertEqual(result.reason, "unobserved_required_base")
        missing_support = query([form("a", ("s3", "g1", 1))], [("a", "a", 1)])
        self.assertEqual(corrected_count_query(missing_support, masked).reason,
                         "missing_support_ids")

    def test_zero_weight_terms_are_irrelevant_and_native_zero_is_observed(self):
        q = query([
            form("a", ("s1", "g1", 1), ("missing", "absent", 0)),
            form("unused", ("missing", "absent", 1)),
            form("empty-unused", ("missing", "absent", 0)),
        ], [("a", "a", 1), ("a", "unused", 0),
            ("a", "empty-unused", 0), ("unknown", "unknown", 0)])
        result = corrected_count_query(q, field([[0, 0], [0, 0]]))
        self.assertTrue(result.available)
        self.assertEqual(result.value, 0)

    def test_empty_positive_kernel_is_explicitly_unavailable(self):
        q = query([form("a", ("s1", "g1", 1))], [("a", "a", 0)])
        result = corrected_count_query(q, field([[1, 0], [0, 0]]))
        self.assertFalse(result.available)
        self.assertEqual(result.reason, "empty_kernel")
        self.assertIsNone(result.value)

    def test_empty_active_form_is_unavailable_across_contractions(self):
        empty = form("empty", ("missing", "absent", 0))
        self.assertEqual(empty.coefficients, ())  # A generic zero form is legal.
        q = query([form("a", ("s1", "g1", 1)), empty],
                  [("a", "a", 1), ("a", "empty", 2)])
        native_zero = field([[0, 0], [0, 0]])
        callback_calls = []

        def moment(left, right):
            callback_calls.append((left, right))
            return 0.

        contractions = (
            lambda: corrected_count_query(q, native_zero),
            lambda: mean_product_query(q, native_zero, "mean-v1"),
            lambda: second_moment_query(q, native_zero, moment, "mean-v1"),
            lambda: finite_law_query(q, [1.], np.zeros((1, 2, 2)), native_zero, "mean-v1"),
        )
        for index, contract in enumerate(contractions):
            with self.subTest(contraction=index):
                result = contract()
                self.assertFalse(result.available)
                self.assertIsNone(result.value)
                self.assertEqual(result.reason, "empty_active_form")
                self.assertEqual(result.details, ("empty",))
        self.assertEqual(callback_calls, [])

    def test_directed_native_program_kernel_keeps_its_orientation(self):
        forms = [form("A1", ("s1", "g1", 1)), form("A2", ("s2", "g1", 1)),
                 form("B1", ("s1", "g2", 1)), form("B2", ("s2", "g2", 1))]
        forward = query(forms, [("A1", "B2", 1)])
        backward = query(forms, [("A2", "B1", 1)])
        values = field([[2, 5], [3, 7]])
        self.assertEqual(corrected_count_query(forward, values).value, 14)
        self.assertEqual(corrected_count_query(backward, values).value, 15)
        self.assertNotEqual(forward.fingerprint, backward.fingerprint)

    def test_exact_id_reorder_and_ancestry_fingerprints(self):
        forms = [form("a", ("s1", "g1", 1)), form("b", ("s2", "g2", 1))]
        q = query(forms, [("a", "b", 1)], ancestry={"rule": "H-only-v1"})
        original = field([[2, 5], [3, 7]])
        reordered = field([[7, 3], [5, 2]], support_ids=("s2", "s1"),
                          gene_ids=("g2", "g1"))
        left = mean_product_query(q, original, "mean-checkpoint-1")
        right = mean_product_query(q, reordered, "mean-checkpoint-1")
        self.assertEqual(left.value, right.value)
        self.assertEqual(left.fingerprint, right.fingerprint)
        self.assertEqual(left.query_contract_id, "prospective-rule-1")
        self.assertEqual(left.query_fingerprint, q.fingerprint)
        self.assertEqual(left.mean_checkpoint_identity, "mean-checkpoint-1")
        self.assertNotEqual(left.fingerprint,
                            mean_product_query(q, original, "mean-checkpoint-2").fingerprint)
        same_query = query(tuple(reversed(forms)), [("a", "b", 1)],
                           ancestry={"rule": "H-only-v1"})
        self.assertEqual(same_query.fingerprint, q.fingerprint)
        with self.assertRaises(ValueError):
            field([[1, 2], [3, 4]], support_ids=("s1", "s1"))
        with self.assertRaises(ValueError):
            field([[1, 2], [3, 4]], gene_ids=("g1", "g1"))
        with self.assertRaises(ValueError):
            query(forms, [("a", "b", 1)], kernel_origin="target_RNA")

    def test_finite_law_and_second_moments_match_analytic_poisson_identity(self):
        q = query([
            form("a", ("s1", "g1", 1), ("s1", "g2", 1)),
            form("b", ("s1", "g1", 1)),
        ], [("a", "b", 1)])
        base = field([[0.5, 1.5]], support_ids=("s1",))
        atoms = np.array([[[1., 0.]], [[0., 3.]]])
        law = finite_law_query(q, [0.5, 0.5], atoms, base, "mean-v1")
        self.assertTrue(law.available)
        self.assertEqual(law.value, 0.5)
        self.assertEqual(mean_product_query(q, base, "mean-v1").value, 1.0)
        moments = {(("s1", "g1"), ("s1", "g1")): 0.5,
                   (("s1", "g2"), ("s1", "g1")): 0.0}
        contraction = second_moment_query(q, base, lambda a, b: moments.get((a, b)),
                                          "mean-v1")
        self.assertEqual(contraction.value, 0.5)
        # A finite capture law sharing Poisson's conditional first two moments:
        # at intensity1, counts0/2 equally likely; at intensity3, counts0/4
        # have probabilities1/4,3/4. No stochastic simulation is used.
        count_atoms = [([0, 0], .25), ([2, 0], .25),
                       ([0, 0], .125), ([0, 4], .375)]
        expected_label = sum(p * corrected_count_query(
            q, field([values], support_ids=("s1",))).value for values, p in count_atoms)
        self.assertEqual(expected_label, law.value)
        absent = second_moment_query(q, base, lambda a, b: None, "mean-v1")
        self.assertFalse(absent.available)
        self.assertEqual(absent.reason, "missing_second_moment")

    def test_model_moments_do_not_read_target_values_and_zero_mass_atom_is_irrelevant(self):
        q = query([form("a", ("s1", "g1", 1))], [("a", "a", 1)])
        metadata = field([[np.nan, np.nan]], support_ids=("s1",))
        moments = second_moment_query(q, metadata, lambda a, b: 4., "mean-H-only")
        self.assertTrue(moments.available)
        self.assertEqual(moments.value, 4)
        atoms = np.array([[[2., np.nan]], [[np.nan, np.nan]]])
        result = finite_law_query(q, [1., 0.], atoms, metadata, "mean-H-only")
        self.assertTrue(result.available)
        self.assertEqual(result.value, 4)

    def test_region_program_factory_and_defensive_immutability(self):
        a = SparseLinearForm.from_region_program("a", {"s1": .5, "s2": .5}, {"g1": 2})
        q = query([a], [("a", "a", 1)])
        values = np.array([[2., 0.], [3., 0.]])
        observation = field(values)
        values[:] = 999
        self.assertEqual(mean_product_query(q, observation, "mean-v1").value, 25)
        with self.assertRaises(ValueError):
            observation.values.setflags(write=True)
        with self.assertRaises(ValueError):
            form("duplicate", ("s1", "g1", 1), ("s1", "g1", 2))


if __name__ == "__main__":
    unittest.main()
