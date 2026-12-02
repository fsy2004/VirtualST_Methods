"""Mathematical and patient-boundary benchmarks for P4."""

import sys
import unittest
from math import exp, factorial, lgamma
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.pilots.p4_poststrat_count import (
    CPM, CountLaw, EcoFit, cardinal_pairs, cpm_mse_gradient, eco_dictionary, log_spd, nb_pair_gradient,
    nb_readouts, nb_total_log_prob, pair_log_prob, pair_state_weights, poisson_difference_bounds,
    poststratify, regional_moments, svec, validate_cohorts, validate_folds, within_design,
)


def discrete_pmf(mean, phi, max_count):
    n = np.arange(max_count)
    if mean == 0:
        return (n == 0).astype(float)
    return np.exp([lgamma(k + phi) - lgamma(phi) - lgamma(k + 1)
                   - phi * np.log1p(mean / phi) + k * np.log(mean / (mean + phi)) for k in n])


class P4Mathematics(unittest.TestCase):
    def test_last_penrose_expected_bounds(self):
        x = np.arange(90)
        y, o = np.meshgrid(x, x, indexing="ij")
        y, o = y.ravel(), o.ravel()
        lo, hi = poisson_difference_bounds(y, y + o)
        f = np.log1p(CPM * y / np.maximum(y + o, 1))
        for means in ((0, 0), (0, 6), (.04, .1), (.7, 4), (5, 8), (21, 30)):
            with self.subTest(means=means):
                mass = [np.array([exp(-m) * m**int(k) / factorial(int(k)) for k in x]) for m in means]
                p = np.outer(*mass).ravel()
                np.testing.assert_allclose(p.sum(), 1, rtol=1e-12)
                variance = p @ (f - p @ f)**2
                self.assertLessEqual(p @ lo, variance + 1e-12)
                self.assertLessEqual(variance, p @ hi + 1e-12)

    def test_frullani_discrete_enumeration_and_empty_library(self):
        n = np.arange(240)
        for mu, phi in (([0, 0, 0], [2, 2, 2]), ([.003, .04, 0], [.3, 1, 5]),
                        ([2.7, .6, 7], [1.1, 4, 3]), ([6, 0, .4], [.9, .5, 22])):
            with self.subTest(mu=mu, phi=phi):
                pmf = [discrete_pmf(m, p, len(n)) for m, p in zip(mu, phi)]
                a = nb_readouts(mu, phi, panel=2)
                b = nb_readouts(mu, phi, panel=2, order=32)
                for g in range(2):
                    other = np.convolve(*[p for j, p in enumerate(pmf) if j != g])
                    sites = n[:, None] + np.arange(len(other))
                    cpm = np.log1p(CPM * n[:, None] / np.maximum(sites, 1))
                    ref = [pmf[g] @ cpm @ other, pmf[g] @ np.log1p(n), pmf[g][0]]
                    for scale, target in zip(("log1p_cpm", "log1p_raw", "zero"), ref):
                        np.testing.assert_allclose(a[scale][g], target, rtol=1e-7, atol=1e-14)
                        np.testing.assert_allclose(a[scale][g], b[scale][g], rtol=1e-8, atol=1e-14)
                if max(mu) == 0:
                    self.assertTrue(np.array_equal(a["log1p_cpm"], np.zeros(2)))
                    self.assertTrue(np.array_equal(a["log1p_raw"], np.zeros(2)))

    def test_frullani_large_library_monte_carlo(self):
        mu, phi = np.array([2., 18., 2980.]), np.array([.47, 2.8, 15.])
        expected = nb_readouts(mu, phi, panel=2)
        rng = np.random.default_rng(1729)
        y = rng.negative_binomial(phi, phi / (mu + phi), size=(900_000, len(mu)))
        cpm = np.log1p(CPM * y[:, :2] / np.maximum(y.sum(axis=1, keepdims=True), 1))
        for key, values in (("log1p_cpm", cpm), ("log1p_raw", np.log1p(y[:, :2]))):
            se = values.std(axis=0) / np.sqrt(len(y))
            self.assertTrue(np.all(np.abs(expected[key] - values.mean(axis=0)) < 5 * se))

    def test_poststratification_and_shuffle_conservation(self):
        rng = np.random.default_rng(42)
        q = rng.dirichlet(np.ones(8), size=150)
        pi = q.mean(0)
        dictionary = eco_dictionary(pi, np.ones(8)/8, rng.normal(size=(8, 11)),
                                    rng.normal(size=(11, 4)), rng.normal(size=(4, 8)),
                                    rng.normal(size=(8, 4)))
        estimate, mean, within = poststratify(q, dictionary)
        shuffled, shuffled_mean, _ = poststratify(q[rng.permutation(len(q))], dictionary)
        local = within_design(q, rng.normal(size=(len(q), 18)))
        delta = local @ rng.normal(size=(18, 11))
        for difference in (estimate - mean - within, mean - estimate.mean(0),
                           mean - shuffled_mean, mean - shuffled.mean(0),
                           mean - (estimate + delta).mean(0), (q - pi).T @ local):
            self.assertLess(np.max(np.abs(difference)), 1e-12)

    def test_log_spd_and_svec(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(2, 16, 7))
        x = x @ x.swapaxes(-1, -2)
        xlog = log_spd(x)
        eig, basis = np.linalg.eigh(xlog)
        restored = (basis * np.exp(eig)[:, None, :]) @ basis.swapaxes(-1, -2)
        self.assertGreater(np.linalg.eigvalsh(restored).min(), 0)
        regularized = x + (1e-3/16 * np.trace(x, axis1=1, axis2=2))[:, None, None] * np.eye(16)
        np.testing.assert_allclose(restored, regularized, rtol=1e-10, atol=1e-11)
        self.assertEqual(svec(xlog).shape, (2, 136))
        self.assertAlmostEqual(svec(xlog)[0] @ svec(xlog)[1], np.sum(xlog[0] * xlog[1]))

    def test_pair_coupling_preserves_all_marginals(self):
        law = CountLaw(np.array([2., 3., 9.]), .3, np.array([.5, -.8, .04]), np.array([0., 1., 1.]))
        rho = law.probabilities(np.array([[2., 1.], [-1., -1.]]))
        base = np.array([[1., .7, 18.], [2., .2, 15.]])
        q = np.array([[.1, .9], [.6, .4]])
        state = law.states(base)
        values = {**nb_readouts(state, law.phi, panel=2), "raw": state[..., :2]}
        ref = law.read(base, q, 2)
        weights = [pair_state_weights(rho), pair_state_weights(rho, independent=True)]
        for mass in weights:
            for axis in (-1, -2):
                marginal = mass.sum(axis=axis)
                np.testing.assert_allclose(marginal, .25, atol=1e-10)
                for scale, readout in values.items():
                    np.testing.assert_allclose(np.einsum("nk,nd,kdg->ng", q, marginal, readout),
                                               ref[scale], atol=1e-10)
        ll = np.log(np.array([[.2, .6, .1, .8], [.08, .11, .6, .7]]))
        self.assertGreater(abs(pair_log_prob(ll, rho[0]) - pair_log_prob(ll, rho[0], True)), 1e-3)

    def test_total_count_mass_by_convolution(self):
        mu, phi = np.array([4.7, .2, 8.1]), np.array([1.1, .3, 6.])
        pmfs = [discrete_pmf(a, b, 50) for a, b in zip(mu, phi)]
        truth = np.convolve(np.convolve(pmfs[0], pmfs[1]), pmfs[2])[:35]
        found = nb_total_log_prob(np.arange(35), np.broadcast_to(mu, (35, len(mu))), phi)
        np.testing.assert_allclose(np.exp(found), truth, rtol=1e-9, atol=1e-14)
        shaped = np.array([.2, 1.7, 8.1])
        high = np.array([1, 500, 2500, 3300, 7500])
        expected = np.array([lgamma(n+10)-lgamma(10)-lgamma(n+1)-10*np.log(301)
                             + n*np.log(300/301) for n in high])
        inferred = nb_total_log_prob(high, np.broadcast_to(300*shaped, (len(high), 3)), shaped)
        np.testing.assert_allclose(inferred, expected, atol=2e-10, rtol=0)

    def test_count_and_cpm_gradients(self):
        rng = np.random.default_rng(494)
        q = rng.dirichlet(np.ones(3), size=(2, 2))
        y = rng.poisson(3, size=(2, 2, 5))
        rho = np.array([.1, -.3])
        phi = np.linspace(.4, 5, 5)
        mu = rng.uniform(.5, 15, size=(2, 2, 3, 4, 5))
        step = 2e-5

        def derivative(a, j, fn, multiply=True):
            forward, backward = np.copy(a), np.copy(a)
            if multiply:
                forward[j] *= np.exp(step)
                backward[j] *= np.exp(-step)
            else:
                forward[j] += step
                backward[j] -= step
            return (fn(forward)-fn(backward))/(2*step)

        _, gm, gp, gr = nb_pair_gradient(y, mu, phi, q, rho)
        at = (0, 0, 2, 1, 3)
        for actual, numeric in (
            (gm[at], derivative(mu, at, lambda z: nb_pair_gradient(y, z, phi, q, rho)[0])),
            (gp[2], derivative(phi, 2, lambda z: nb_pair_gradient(y, mu, z, q, rho)[0])),
            (gr[0], derivative(rho, 0, lambda z: nb_pair_gradient(y, mu, phi, q, z)[0], False)),
        ):
            np.testing.assert_allclose(actual, numeric, rtol=1e-5, atol=1e-9)
        t = rng.uniform(0, 6, size=(2, 4))
        for n in (mu[0], mu[0, 0]):
            j = (0,)*(n.ndim-2) + (1, 4)
            _, gm, gp = cpm_mse_gradient(n, phi, q[0], t)
            np.testing.assert_allclose(gm[j], derivative(n, j,
                lambda z: cpm_mse_gradient(z, phi, q[0], t)[0]), rtol=1e-5, atol=1e-9)
            np.testing.assert_allclose(gp[2], derivative(phi, 2,
                lambda z: cpm_mse_gradient(n, z, q[0], t)[0]), rtol=1e-5, atol=1e-9)

    def test_ecological_interaction_is_identifiable_on_constructed_plates(self):
        rng = np.random.default_rng(53)
        q = [rng.dirichlet(1+rng.uniform(0, 4, 4), size=56) for _ in range(22)]
        pi = np.stack([x.mean(axis=0) for x in q])
        w = np.ones(len(q))/len(q)
        alpha = rng.normal(size=(4, 9))
        b = rng.normal(size=(9, 2))
        c = 6*rng.normal(size=(2, 4))
        v = rng.normal(size=(4, 2))
        y = [x @ eco_dictionary(p, w @ pi, alpha, b, c, v) for x, p in zip(q, pi)]
        eco = EcoFit(q, y, w, w @ pi)
        models = [eco.fit(0, 0), eco.fit(2, .001, iterations=40)]
        mse = [np.mean([np.square(m.predict(x)-a).mean() for x, a in zip(q, y)]) for m in models]
        self.assertLess(mse[1], .2*mse[0])

    def test_regional_exact_covariance(self):
        phi = np.array([1.2, 3., 4.3])
        law = CountLaw(phi, .2, np.array([.3, -.8, .4]), np.zeros(3))
        base = np.array([[.5, 3., 11.], [3., .1, 17.]])
        q = np.array([[.32, .68], [.5, .5]])
        proj = np.array([[1., 1.], [1., -1.], [1., 0.]])
        mean, cov, ind = regional_moments(law, base, q, np.array([[0, 1]]), np.array([-.7]),
                                            np.array([0, 0]), proj)
        for variance, is_ind in ((cov, False), (ind, True)):
            w = pair_state_weights(-.7, independent=is_ind)
            m = law.states(base)
            left = m[:, None, :, None, :]
            right = m[None, :, None, :, :]
            prob = q[0, :, None, None, None]*q[1, None, :, None, None]*w
            expected = left@proj + right@proj
            conditional_var = (left + left**2/phi + right + right**2/phi) @ (proj**2)
            np.testing.assert_allclose(mean[0], np.sum(expected * prob[..., None], axis=(0, 1, 2, 3)))
            np.testing.assert_allclose(variance[0], np.sum((conditional_var+(expected-mean[0])**2) *
                                       prob[..., None], axis=(0, 1, 2, 3)))

    def test_cardinal_matching_is_nonoverlapping(self):
        xy = np.stack(np.meshgrid(np.arange(6), np.arange(7), indexing="ij"), axis=-1).reshape(-1, 2)
        grid = xy[np.random.default_rng(37).permutation(len(xy))]
        pair = cardinal_pairs(grid)
        self.assertEqual(len(pair), 21)
        self.assertEqual(len(np.unique(pair)), 42)
        np.testing.assert_array_equal(np.abs(grid[pair[:, 0]]-grid[pair[:, 1]]).sum(axis=1), 1)


class P4Boundaries(unittest.TestCase):
    def test_nested_patient_partition_checks(self):
        outer = [(('a', 'b'), ('c', 'd')), (('c', 'd'), ('a', 'b'))]
        inner = [[(('a',), ('b',)), (('b',), ('a',))],
                 [(('c',), ('d',)), (('d',), ('c',))]]
        validate_folds(outer, "abcd", inner)
        with self.assertRaises(ValueError):
            validate_folds(outer, "abcd", inner[::-1])
        with self.assertRaises(ValueError):
            validate_folds([(('a','b','c'), ('c','d')), outer[1]], "abcd")

    def test_external_strict_inventory_and_overlap(self):
        def slide(name, patient, source=None):
            return SimpleNamespace(name=name, patient=patient, audit=dict(stnet_same_donor_images=[],
                                   stnet_identical_image=source, encoder_weight_sha256="same"))
        train = [slide("ST", "BC1111")]
        ext = [slide(n, str(i + 2000)) for i, n in enumerate(("A1", "B1", "C1", "D1"))]
        validate_cohorts(train, ext)
        for bad in (slide("E1", "2010"), slide("D1", "1111"), slide("D1", "2020", "match")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_cohorts(train, ext[:3] + [bad])


if __name__ == "__main__":
    unittest.main()
