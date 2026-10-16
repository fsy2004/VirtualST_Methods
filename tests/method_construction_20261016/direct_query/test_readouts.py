"""Constructed analytic-law checks only; no scientific data, fitting or sampling."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from virtualst.method_construction_20261016.direct_query.readouts import (
    FiniteAtomReadout, GaussianPSDKernel, LognormalReadout, load_readout,
)


def ancestry():
    return dict(input_ancestry={"input_identity": "constructed common H-only means"},
                query_ancestry={"query_contract_id": "constructed fixed linear queries"})


class AnalyticReadoutChecks(unittest.TestCase):
    def test_exact_exclusion_and_marginal_matched_lognormal_lower_bound(self):
        atoms = FiniteAtomReadout(np.array([.5, .5]), np.array([.5, .5]),
            np.array([[2., 0.], [0., 2.]]), **ancestry())
        np.testing.assert_array_equal(atoms.atom_values, np.eye(2))
        np.testing.assert_array_equal(atoms.mean, [.5, .5])
        np.testing.assert_allclose(atoms.second_moment_matrix(), np.diag([.5, .5]), atol=2e-16)
        self.assertEqual(atoms.pair_second_moments([0], [1])[0], 0.)
        for rho in (-1., -.4, 0., .7, 1.):
            c = np.log(2.) * np.array([[1., rho], [rho, 1.]])
            lognormal = LognormalReadout(np.array([.5, .5]), covariance=c, **ancestry())
            moment = lognormal.second_moment_matrix()
            np.testing.assert_allclose(moment.diagonal(), [.5, .5], atol=1e-15)
            self.assertGreaterEqual(moment[0, 1], .125 - 1e-15)
        self.assertAlmostEqual(LognormalReadout(np.array([.5, .5]),
            covariance=np.log(2.) * np.array([[1., -1.], [-1., 1.]]),
            **ancestry()).pair_second_moments([0], [1])[0], .125)

    def test_valid_gaussian_kernel_signed_loadings_and_zero_means(self):
        mu = np.array([1.4, .8, 0.])
        u = np.array([[.4], [-.2], [.3]])
        kernel = GaussianPSDKernel(np.array([[0.], [1.], [2.]]), .7,
                                   identity="constructed Euclidean Gaussian")
        matrix = kernel.matrix()
        c = matrix * (u @ u.T)
        model = LognormalReadout(mu, loadings=u, kernel=kernel, **ancestry())
        expected = np.outer(mu, mu) * np.exp(c)
        np.testing.assert_allclose(model.second_moment_matrix(), expected, atol=1e-15)
        np.testing.assert_allclose(LognormalReadout(mu, covariance=c,
            **ancestry()).second_moment_matrix(), expected, atol=1e-15)
        self.assertLess(expected[0, 1], mu[0] * mu[1])
        np.testing.assert_array_equal(model.second_moment_matrix()[2], 0.)
        self.assertGreaterEqual(np.linalg.eigvalsh(model.covariance_matrix()).min(), -1e-13)
        # Native adjacency is legal for a query but not automatically a PSD covariance kernel.
        with self.assertRaisesRegex(ValueError, "PSD"):
            LognormalReadout(np.ones(2), loadings=np.ones((2, 1)),
                kernel=np.array([[0., 1.], [1., 0.]]), kernel_identity="adjacency", **ancestry())
        with self.assertRaisesRegex(ValueError, "PSD"):
            LognormalReadout(np.ones(2), covariance=np.array([[1., 2.], [2., 1.]]), **ancestry())
        with self.assertRaisesRegex(ValueError, "PSD"):
            LognormalReadout(np.ones(2), covariance=1e-200 * np.array([[1., 2.], [2., 1.]]), **ancestry())
        with self.assertRaisesRegex(ValueError, "dense"):
            LognormalReadout(np.ones(3), covariance=np.eye(3), dense_limit=2, **ancestry())

    def test_overlapping_programs_preserve_base_atom_linear_relations(self):
        model = FiniteAtomReadout(np.array([1., 2., 3.]), np.array([.2, .3, .5]),
            np.array([[1., .5, 2.], [.5, 2., 1.], [1., 1., 1.]]), **ancestry())
        w = np.array([[1., 0., 0.], [1., 1., 0.], [0., 0., 1.], [2., 1., 0.]])
        program_atoms = w @ model.atom_values
        self.assertTrue(np.all(program_atoms[1] >= program_atoms[0]))
        np.testing.assert_allclose(program_atoms[3], program_atoms[0] + program_atoms[1])
        means = np.array([model.linear_mean(row) for row in w])
        moments = np.array([[model.linear_second_moment(a, b) for b in w] for a in w])
        self.assertAlmostEqual(means[3], means[0] + means[1])
        np.testing.assert_allclose(moments[3], moments[0] + moments[1], atol=1e-14)
        np.testing.assert_allclose(moments[:, 3], moments[:, 0] + moments[:, 1], atol=1e-14)
        # The same identities hold for any gene-level lognormal law too.
        lognormal = LognormalReadout(model.mean, covariance=np.eye(3) * .2, **ancestry())
        self.assertAlmostEqual(lognormal.linear_second_moment(w[3], w[2]),
            lognormal.linear_second_moment(w[0], w[2]) +
            lognormal.linear_second_moment(w[1], w[2]))

    def test_same_gate_law_supplies_mean_and_second_moment(self):
        mu, p = np.array([0., 2., 1.]), np.array([.25, .75])
        model = FiniteAtomReadout(mu, p,
            np.array([[0., 2.], [1., 3.], [2., 0.]]), **ancestry())
        atom_values = model.atom_values
        np.testing.assert_allclose(atom_values @ p, model.mean, atol=1e-15)
        np.testing.assert_allclose(model.second_moment_matrix(),
            (atom_values * p[None, :]) @ atom_values.T, atol=1e-15)
        a, b = np.array([1., -.2, .4]), np.array([0., 1., 2.])
        self.assertAlmostEqual(model.linear_mean(a), (a @ atom_values) @ p)
        self.assertAlmostEqual(model.linear_second_moment(a, b),
                               np.dot(p, (a @ atom_values) * (b @ atom_values)))
        augmented = np.block([[np.ones((1, 1)), model.mean[None, :]],
            [model.mean[:, None], model.second_moment_matrix()]])
        self.assertGreaterEqual(np.linalg.eigvalsh(augmented).min(), -1e-13)
        self.assertGreaterEqual(np.linalg.eigvalsh(model.covariance_matrix()).min(), -1e-13)

    def test_stationary_collapses_and_distinct_atom_gradients(self):
        mu, p = np.array([1.2, .7]), np.array([.4, .6])
        a, b = np.array([1., .2]), np.array([.3, 1.])
        ones = np.ones((2, 2))
        collapsed = FiniteAtomReadout(mu, p, ones, **ancestry())
        np.testing.assert_allclose(collapsed.linear_second_moment_amplitude_gradient(a, b),
                                   0., atol=1e-15)
        eps = 1e-5
        distinct = np.array([[.8, 1.3], [1.4, .7]])
        for amplitudes, is_collapsed in ((ones, True), (distinct, False)):
            model = FiniteAtomReadout(mu, p, amplitudes, **ancestry())
            analytic = model.linear_second_moment_amplitude_gradient(a, b)
            numeric = np.empty_like(amplitudes)
            for index in np.ndindex(amplitudes.shape):
                plus, minus = amplitudes.copy(), amplitudes.copy()
                plus[index] += eps
                minus[index] -= eps
                numeric[index] = (FiniteAtomReadout(mu, p, plus, **ancestry()).linear_second_moment(a, b) -
                    FiniteAtomReadout(mu, p, minus, **ancestry()).linear_second_moment(a, b)) / (2 * eps)
            np.testing.assert_allclose(analytic, numeric, atol=2e-10, rtol=2e-7)
            self.assertEqual(np.linalg.norm(analytic) < 1e-10, is_collapsed)
        kernel = GaussianPSDKernel(np.array([[0.], [.5]]), 1.)
        for loadings, is_collapsed in ((np.zeros((2, 2)), True),
                                      (np.array([[.3, -.1], [-.2, .4]]), False)):
            model = LognormalReadout(mu, loadings=loadings, kernel=kernel, **ancestry())
            analytic = model.linear_second_moment_loading_gradient(a, b)
            numeric = np.empty_like(loadings)
            for index in np.ndindex(loadings.shape):
                plus, minus = loadings.copy(), loadings.copy()
                plus[index] += eps
                minus[index] -= eps
                numeric[index] = (LognormalReadout(mu, loadings=plus, kernel=kernel,
                    **ancestry()).linear_second_moment(a, b) - LognormalReadout(mu,
                    loadings=minus, kernel=kernel, **ancestry()).linear_second_moment(a, b)) / (2 * eps)
            np.testing.assert_allclose(analytic, numeric, atol=2e-10, rtol=2e-7)
            self.assertEqual(np.linalg.norm(analytic) < 1e-10, is_collapsed)

    def test_atom_domains_exact_zeros_readonly_and_no_hidden_gate_floor(self):
        mu, p = np.array([0., 1.]), np.array([.1, .9])
        amplitudes = np.array([[0., 2.], [2., 0.]])
        meta = ancestry()
        model = FiniteAtomReadout(mu, p, amplitudes, **meta)
        mu[1] = 99.
        p[:] = .5
        amplitudes[:] = 4.
        meta["input_ancestry"]["input_identity"] = "mutated"
        np.testing.assert_array_equal(model.mean, [0., 1.])
        np.testing.assert_array_equal(model.gate_probabilities, [.1, .9])
        self.assertEqual(model.input_ancestry["input_identity"], "constructed common H-only means")
        self.assertEqual(model.atom_values[1, 1], 0.)
        with self.assertRaises(ValueError):
            model.amplitudes.setflags(write=True)
        with self.assertRaisesRegex(ValueError, "denominator"):
            FiniteAtomReadout(np.array([0., 1.]), np.array([.5, .5]),
                np.array([[0., 0.], [1., 1.]]), **ancestry())
        with self.assertRaisesRegex(ValueError, "positive"):
            FiniteAtomReadout(np.ones(2), np.array([0., 1.]), np.ones((2, 2)), **ancestry())
        with self.assertRaisesRegex(ValueError, "sum"):
            FiniteAtomReadout(np.ones(2), np.array([.3, .8]), np.ones((2, 2)), **ancestry())
        with self.assertRaisesRegex(ValueError, "floor"):
            FiniteAtomReadout(np.ones(2), np.array([.1, .9]), np.ones((2, 2)),
                gate_floor=.2, **ancestry())
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            FiniteAtomReadout(np.array([-1., 1.]), np.array([.5, .5]),
                np.ones((2, 2)), **ancestry())

    def test_sparse_pairs_do_not_require_dense_full_base_matrix(self):
        n = 130
        model = FiniteAtomReadout(np.ones(n), np.array([.5, .5]),
                                 np.ones((n, 2)), dense_limit=4, **ancestry())
        np.testing.assert_allclose(model.pair_second_moments([0, 129], [129, 0]), [1., 1.], atol=3e-16)
        with self.assertRaisesRegex(ValueError, "dense"):
            model.second_moment_matrix()
        lognormal = LognormalReadout(np.ones(n), loadings=np.zeros((n, 1)),
            kernel=GaussianPSDKernel(np.arange(n)[:, None], 2.), dense_limit=4, **ancestry())
        np.testing.assert_array_equal(lognormal.pair_second_moments([0, 129], [129, 0]), [1., 1.])
        a, b = np.zeros(n), np.zeros(n)
        a[0], b[129] = 2., 3.
        self.assertEqual(lognormal.linear_second_moment(a, b), 6.)
        with self.assertRaisesRegex(ValueError, "dense"):
            lognormal.second_moment_matrix()

    def test_no_pickle_exact_reload_and_query_input_metadata_binding(self):
        models = [
            FiniteAtomReadout(np.array([.5, .5]), np.array([.5, .5]),
                np.array([[2., 0.], [0., 2.]]), base_ids=(("s1", "g1"), ("s2", "g2")),
                gate_floor=.2, **ancestry()),
            LognormalReadout(np.array([.5, .5]), covariance=np.eye(2) * .2, **ancestry()),
            LognormalReadout(np.array([.5, .5]), loadings=np.array([[.2], [-.3]]),
                kernel=np.eye(2), kernel_identity="constructed identity PSD", **ancestry()),
            LognormalReadout(np.array([.5, .5]), loadings=np.array([[.2], [-.3]]),
                kernel=GaussianPSDKernel(np.array([[0.], [1.]]), .8), **ancestry()),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            for index, model in enumerate(models):
                stem = Path(temporary) / str(index)
                model.save(stem)
                with np.load(Path(str(stem) + ".npz"), allow_pickle=False) as arrays:
                    self.assertTrue(all(arrays[key].dtype != object for key in arrays.files))
                restored = load_readout(stem)
                self.assertEqual(restored.base_ids, model.base_ids)
                self.assertEqual(dict(restored.input_ancestry), dict(model.input_ancestry))
                self.assertEqual(dict(restored.query_ancestry), dict(model.query_ancestry))
                np.testing.assert_array_equal(restored.mean, model.mean)
                np.testing.assert_array_equal(restored.second_moment_matrix(), model.second_moment_matrix())
                self.assertFalse(restored.mean.flags.writeable)
            metadata_path = Path(temporary) / "0.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertNotIn("labels", metadata)
            self.assertNotIn("target_counts", metadata)
            metadata["query_ancestry"]["query_contract_id"] = "changed"
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "integrity"):
                load_readout(Path(temporary) / "0")


if __name__ == "__main__":
    unittest.main()
