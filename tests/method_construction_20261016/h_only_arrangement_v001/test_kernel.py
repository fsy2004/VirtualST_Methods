"""Independent dense-S reference checks for the sparse H-only overlap kernel."""
from dataclasses import fields, replace
import unittest
from unittest.mock import patch

import numpy as np

from virtualst.method_construction_20261016.h_only_arrangement_v001.contract import HOnlySection
from virtualst.method_construction_20261016.h_only_arrangement_v001.kernel import prepare_overlap_kernel


def image(n=6, edges=((0, 1), (1, 2), (3, 4))):
    return HOnlySection(support_ids=tuple('s' + str(i) for i in range(n)), native_xy=np.column_stack((np.arange(n), np.zeros(n, dtype=int))),
        gene_ids=('g', 'h'), features=np.arange(n * 3).reshape(n, 3), edges=np.asarray(edges, dtype=np.int64).reshape(-1, 2),
        feature_producer_id='invented-H3', input_identity='invented-input', source_group='fitA',
        section_id='kernel-section', assay='invented-native')


class SparseOverlapKernelChecks(unittest.TestCase):
    def test_matches_independent_dense_s_psd_symmetry_diagonal_and_isolated(self):
        section = image(); kernel = prepare_overlap_kernel(section); n = section.n_supports
        adjacency = np.eye(n, dtype=bool)
        for a, b in section.edges:
            adjacency[a, b] = adjacency[b, a] = True
        S = adjacency / np.sqrt(adjacency.sum(axis=1))[:, None]
        expected = S @ S.T
        result = kernel.values(np.arange(n)[:, None], np.arange(n)[None, :])
        np.testing.assert_allclose(result, expected, rtol=0, atol=5e-16)
        np.testing.assert_array_equal(result, result.T); np.testing.assert_array_equal(np.diag(result), 1.)
        self.assertGreaterEqual(np.linalg.eigvalsh(result).min(), -1e-14)
        self.assertEqual(kernel.neighbors, ((0, 1), (0, 1, 2), (1, 2), (3, 4), (3, 4), (5,)))
        self.assertEqual(kernel.values(5, 5), 1.); self.assertEqual(kernel.values(5, 0), 0.)
        self.assertEqual(kernel.values(0, 2), .5); self.assertIs(kernel.image, section)
        with self.assertRaises(ValueError):
            result.setflags(write=True)

    def test_complete_neighborhood_rank_one_and_empty_graph_identity(self):
        complete = image(3, ((0, 1), (0, 2), (1, 2))); kernel = prepare_overlap_kernel(complete)
        np.testing.assert_array_equal(kernel.values(np.arange(3)[:, None], np.arange(3)[None, :]), 1.)
        isolated = prepare_overlap_kernel(image(3, ()))
        np.testing.assert_array_equal(isolated.values(np.arange(3)[:, None], np.arange(3)[None, :]), np.eye(3))

    def test_batched_queries_keep_complete_context_and_no_dense_state(self):
        section = image(); kernel = prepare_overlap_kernel(section)
        i, j = np.asarray([0, 1, 2, 3, 5]), np.asarray([2, 0, 1, 4, 5])
        full = kernel.values(i, j)
        np.testing.assert_array_equal(full, np.r_[kernel.values(i[:2], j[:2]), kernel.values(i[2:], j[2:])])
        # The prepared object stores neighborhoods/degrees, never n-by-n state.
        for f in fields(kernel):
            value = getattr(kernel, f.name)
            if isinstance(value, np.ndarray):
                self.assertNotEqual(value.shape, (section.n_supports, section.n_supports))
        self.assertEqual(sum(map(len, kernel.neighbors)), section.n_supports + 2 * len(section.edges))
        with patch('virtualst.method_construction_20261016.h_only_arrangement_v001.kernel._hash', side_effect=AssertionError('rehash')):
            np.testing.assert_array_equal(full, kernel.values(i, j))

    def test_native_row_permutation_and_graph_orientation_preserve_values(self):
        original = image(); first = prepare_overlap_kernel(original)
        perm = np.asarray([5, 3, 1, 4, 2, 0]); reverse = np.argsort(perm)
        changed = replace(original, support_ids=tuple(original.support_ids[i] for i in perm),
                          native_xy=original.native_xy[perm], features=original.features[perm],
                          edges=reverse[original.edges[:, ::-1]])
        second = prepare_overlap_kernel(changed)
        old = np.arange(original.n_supports)
        np.testing.assert_array_equal(first.values(old[:, None], old[None, :]),
                                      second.values(reverse[:, None], reverse[None, :]))

    def test_invalid_indices_and_replaced_state_are_rejected(self):
        section = image(); kernel = prepare_overlap_kernel(section)
        for i, j in ((True, 0), (0., 1), (-1, 0), (0, 6), ([0, 1], [0, 1, 2])):
            with self.assertRaises(ValueError):
                kernel.values(i, j)
        with self.assertRaises(ValueError):
            kernel._degrees.setflags(write=True)
        object.__setattr__(kernel, 'neighbors', tuple(reversed(kernel.neighbors)))
        with self.assertRaises(ValueError):
            kernel.values(0, 1)
        kernel = prepare_overlap_kernel(section)
        object.__setattr__(section, 'edges', section.edges.copy())
        with self.assertRaises(ValueError):
            kernel.values(0, 1)


if __name__ == '__main__':
    unittest.main()
