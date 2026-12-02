"""Independent FP64 math witnesses for ARCHITECTURE_V5.md, section 7."""

from dataclasses import replace
import math
import time
import unittest

import numpy as np
from scipy.special import binom
import torch

from src.virtualst.v5 import TissueGeometry
from src.virtualst.v5.dictionary import (
    BoundedResidualComparator, DictionaryReferences, DictionarySpec, build_dictionary,
    decode_blocks, effective_information, purity_dilution,
)
from src.virtualst.v5.identifiability import MassPolytope, design, row_certificate, sharp_bounds
from src.virtualst.v5.joint_pgf import (
    Assay, GammaAtoms, MassTile, Placement, build_capture, cross_window_covariance, log_pgf,
    readouts, window_mean, window_zero_prob,
)
from src.virtualst.v5.spatial_solver import (
    Barrier, MassOptions, implicit_vjp, project_bounded_nonneg_mass, solve_mass,
)

SEEDS = (42, 43, 44)


def geometry(capture, n, *, edges=(), conductance=()):
    t = lambda value: torch.as_tensor(value, dtype=torch.float64)
    size = len(n)
    return TissueGeometry(
        t(n), t(capture), torch.eye(size, dtype=torch.float64),
        torch.zeros((size, size), dtype=torch.float64), t(edges).reshape(-1, size),
        t(conductance), t(np.ones(size)), t(np.zeros((size, 2))),
        "enhanced_instance", False,
    )


def dictionary(baseline, genes, state_lineage, tumor, *, cis=None, trans=None,
               u=None, v=None, nu=None, loads=None):
    g, k = np.shape(baseline)
    j = len(tumor)
    refs = DictionaryReferences(
        baseline, np.zeros((g, k, 0)) if cis is None else cis,
        np.zeros((g, k, 0)) if trans is None else trans,
        np.zeros((g, 0)) if nu is None else nu, ("synthetic-reference",),
    )
    spec = DictionarySpec(
        tuple(genes), tuple(f"lineage{i}" for i in range(k)), state_lineage, tumor,
        np.zeros((j, 0)) if u is None else u, np.zeros((j, 0)) if v is None else v,
        np.zeros((j, 0)) if loads is None else loads,
    )
    return build_dictionary(refs, ("synthetic-held-out",), spec)


def _negative_binomial(shape, scale, cutoff=320):
    """Count PMF by Gamma–Poisson recursion. Omitted tail is geometrically bounded."""
    pmf = np.empty(cutoff + 1)
    pmf[0] = math.exp(-shape * math.log1p(scale))
    p = scale / (1 + scale)
    for n in range(1, cutoff + 1):
        pmf[n] = pmf[n-1] * ((shape+n-1)/n) * p
    geometric_ratio = p * max(1., (shape+cutoff)/(cutoff+1))
    tail = pmf[-1] * geometric_ratio / (1-geometric_ratio)
    return pmf, tail


def _enumerate(mu, fraction, shapes, rho):
    """Enumerate independent Gamma–Poisson totals, then binomial composition."""
    cell, cell_tail = _negative_binomial(shapes[0], rho * mu / shapes[0])
    field, field_tail = _negative_binomial(shapes[1], (1-rho) * mu / shapes[1])
    pmf = np.convolve(cell, field)
    q = math.fsum(pmf[1:])
    n = np.arange(1, 321)[:, None]
    k = np.arange(321)[None, :]
    probabilities = binom(n, k) * fraction**k * (1-fraction)**np.maximum(n-k, 0)
    cpm = float(pmf[1:321] @ (probabilities * np.log1p(10_000*k/n)).sum(axis=1) / q)
    # Positive log-CPM is bounded by log(10001); omitted probability bounds its tail.
    tail = math.log1p(10_000) * (math.fsum(pmf[321:]) + cell_tail + field_tail) / q
    return q, cpm, tail, pmf


class StageAWitnesses(unittest.TestCase):
    """Each witness emits its numerical evidence to the Stage A CLI."""

    def setUp(self):
        self.evidence = {}
        self.started = time.perf_counter()

    def tearDown(self):
        self.evidence["wall_seconds"] = time.perf_counter() - self.started

    def close(self, actual, expected, tolerance):
        error = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)), initial=0))
        self.assertLessEqual(error, tolerance, msg=f"{actual!r} vs {expected!r}")
        return error

    def enclosed(self, interval, expected, tail=0., tolerance=1e-6):
        lo, hi = interval
        self.assertLessEqual(lo, expected - tail)
        self.assertLessEqual(expected + tail, hi)
        self.assertLessEqual(hi-lo, tolerance)
        return hi-lo

    def test_A1_dictionary_and_mass(self):
        d = dictionary([[2., 2.], [0., 0.]], ("g", "absent"), [0, 1], [True, False],
                       cis=[[[1.], [1.]], [[100.], [100.]]], u=[[math.log(4)], [1.]])
        p = np.array([[.25, .75], [.125, .375], [0., 0.]])
        decoded = np.column_stack([values for _, values in decode_blocks(p, d, block_size=1)])
        errors = [self.close(decoded[:, 0], [3.5, 1.75, 0.], 1e-12),
                  self.close(2*purity_dilution(1.5, .5, 4.), 3.5, 1e-12)]
        self.assertTrue(np.array_equal(decoded[:, 1].view(np.uint64), np.zeros(3, np.uint64)))
        self.assertTrue(np.array_equal(d.D[1].view(np.uint64), np.zeros(2, np.uint64)))
        exclusive = dictionary([[2.], [1.]], ("s1", "s2"), [0], [True],
                               nu=[[2.], [1.]], loads=[[3.]])
        errors.append(self.close(exclusive.D[:, 0], [6., 3.], 1e-12))
        errors.append(self.close(exclusive.baseline_loads, [[1.]], 1e-12))
        tied = dictionary([[2.], [1.]], ("s1", "s2"), [0], [True],
                          nu=[[2., 2.], [1., 1.]], loads=[[.5, .5]])
        errors.append(self.close(tied.baseline_loads, [[.5, .5]], 1e-12))
        determinants, targets = [], []
        for A, B in ((1., 2.), (2., 1.)):
            d_branch = dictionary(
                [[1., 1.], [0., 1.], [1., 0.]], ("sum", "product", "target"),
                [0, 1], [False, True], cis=[[[0.], [1.]]]*3,
                trans=[[[1.], [1.]], [[0.], [2.]], [[1.], [0.]]],
                u=[[0.], [math.log(B/A)]], v=[[math.log(A)], [math.log(A)]])
            f = next(decode_blocks([[1., 1.]], d_branch))[1][0]
            jacobian = [[d_branch.D[0, 1], f[0]], [f[1], 2*f[1]]]
            determinants.append(float(np.linalg.det(jacobian)))
            targets.append(float(f[2]))
            errors.append(self.close(f[:2], [3., 2.], 1e-12))
        errors.append(self.close(determinants, [2., -2.], 1e-12))
        errors.append(self.close(targets, [1., 2.], 1e-12))
        mean = np.array([1., 2., 4., 8.])
        Q = np.pad(exclusive.stoichiometry, ((0, 2), (0, 0)))
        S = np.ones((4, 1))
        B = np.column_stack((2*Q, [0., 0., 1., -1.]))
        N, W = np.column_stack((S, Q)), np.diag(1/mean)
        cross = B.T @ W @ N
        expected = B.T @ W @ B - cross @ np.linalg.solve(N.T @ W @ N, cross.T)
        info = effective_information(mean, B, S, Q)
        errors.append(self.close(info, expected, 1e-12))
        errors.append(self.close(info[0], [0., 0.], 1e-12))
        self.assertGreater(effective_information(mean, B, S)[0, 0], 0.)
        comparator = BoundedResidualComparator()
        tagged = comparator(decoded, np.full_like(decoded, 1e4))
        errors.append(self.close(tagged.values, decoded*1.25, 1e-12))
        for function, args in (
            (row_certificate, (tagged, [1.])),
            (row_certificate, ([[1.]], comparator)),
            (sharp_bounds, ([[1.]], [1.], MassPolytope((1, 1), 5.), tagged, 0.)),
            (design, (tagged, d, (), ())),
        ):
            with self.assertRaisesRegex(TypeError, "bounded_residual"):
                function(*args)
        self.evidence.update(
            means=decoded[:, 0].tolist(), structural_zero_bitwise=True,
            pool=exclusive.D[:, 0].tolist(), form_B_determinants=determinants,
            form_B_targets=targets, effective_information=info.tolist(),
            comparator_rejected=True, max_abs_error=max(errors),
        )

    def test_A2_spatial_kkt_and_vjp(self):
        incidence = np.array([[1., -1.]])
        geom = geometry([[1., 1.]], [1., 1.], edges=incidence, conductance=[.5])
        barrier = Barrier.from_geometry(geom)
        self.close(Barrier.fixed_reference(geom).toarray(), incidence.T @ incidence *.5, 1e-12)
        options = MassOptions(tv=.5, ell=1., kkt_tol=1e-12)
        parameters = np.array([4., 1., 1., .5])

        def solve(x, initial=None):
            return solve_mass(
                x[:2, None], np.eye(2), np.eye(2), [[0, 1]], [x[2]],
                replace(barrier, conductance=x[3:]), 5., replace(options, initial=initial),
            )

        solution = solve(parameters)
        optimum_error = self.close(solution.p[:, 0], [3., 2.], 1e-9)
        self.assertEqual(solution.status, "converged")
        self.assertLessEqual(solution.kkt, 1e-9)
        self.assertLessEqual(max(solution.primal_residual, solution.dual_residual), 1e-9)
        s = solution.system
        self.assertGreater(1/s.step - s.dual_step*s.L_squared_bound, s.H_bound/2)
        self.assertGreaterEqual(s.H_bound, np.linalg.norm(s.H.toarray(), 2))
        self.assertGreaterEqual(s.L_squared_bound, np.linalg.norm(s.L.toarray(), 2)**2)
        vjp = implicit_vjp(solution, [[1.], [0.]])
        self.assertEqual(vjp.status, "differentiable")
        self.assertLessEqual(vjp.adjoint_residual, 1e-9)
        grads = np.r_[vjp.F.ravel(), vjp.h, vjp.B_e]
        analytic_error = self.close(grads, [.75, .25, -.25, -.5], 1e-6)
        central, five_point = [], []
        for axis in np.eye(4):
            step = 1e-5
            mm, m, p, pp = [solve(parameters + offset*step*axis).p[0, 0]
                            for offset in (-2, -1, 1, 2)]
            central.append((p-m)/(2*step))
            five_point.append((mm-8*m+8*p-pp)/(12*step))
        central_error = self.close(grads, central, 1e-6)
        five_point_error = self.close(grads, five_point, 1e-6)
        start_errors = []
        for seed in SEEDS:
            alternate = solve(parameters, np.random.default_rng(seed).uniform(-8, 8, (2, 1)))
            self.assertEqual(alternate.status, "converged")
            self.assertLessEqual(alternate.kkt, 1e-9)
            start_errors.append(self.close(alternate.p, solution.p, 1e-9))
        fused = solve(np.array([2.2, 2., 1., .5]))
        self.close(fused.p[:, 0], [2.1, 2.1], 1e-9)
        fused_vjp = implicit_vjp(fused, [[1.], [0.]])
        self.assertEqual(fused_vjp.status, "differentiable")
        self.close(np.r_[fused_vjp.F.ravel(), fused_vjp.h, fused_vjp.B_e], [.5, .5, 0, 0], 1e-9)
        threshold = implicit_vjp(solve(np.array([3., 2., 1., .5])), [[1.], [0.]])
        self.assertEqual(threshold.status, "nondifferentiable")
        projection = project_bounded_nonneg_mass([3., 2., -1.], 2.)
        self.close(projection, [1.5, .5, 0.], 1e-12)
        self.evidence.update(
            p=solution.p.ravel().tolist(), optimum_max_abs_error=optimum_error, kkt=solution.kkt,
            kkt_primal_inf=solution.primal_residual, kkt_dual_inf=solution.dual_residual,
            adjoint_residual=vjp.adjoint_residual, gradient=grads.tolist(),
            gradient_analytic_max_abs_error=analytic_error,
            gradient_central_max_abs_error=central_error, gradient_five_point_max_abs_error=five_point_error,
            random_start_max_abs_error=max(start_errors), fused=fused.p.ravel().tolist(),
            threshold=threshold.status, projection=projection.tolist(),
        )

    def test_A3_capture_and_gate(self):
        Bn, Bc = np.array([[.8, .8], [.2, .2]]), np.array([[.2, .2], [.8, .8]])
        ref = np.array([[.3, .6], [.4, .2]])
        geom = geometry(ref, [1., 2.])
        d = dictionary([[2., 1.], [3., 4.]], ("g", "h"), [0, 1], [True, False])
        p = np.array([[3., 1.], [.5, 2.]])
        X = (40*(Bn-Bc))[:, :1]
        pi = np.array([[[.9, .25], [.1, .75]], [[.1, .75], [.9, .25]]])
        placement = Placement(X, np.ones((2, 1)), np.eye(2), True, True, {"g": (Bn, Bc)}, {"g": pi})
        assay = Assay(2., d.genes, {})
        cap = build_capture(geom, placement, assay)
        self.assertEqual(cap.mode, "placement")
        snr_error = self.close(cap.snr[0], 6.7882250994, 1e-9)
        off = {}
        for key, candidate in (
            ("equal_columns", replace(placement, contrast=np.zeros_like(X))),
            ("collinear", replace(placement, nuisance=np.column_stack((np.ones(2), X)))),
            ("missing_blur", replace(placement, blur_calibrated=False)),
            ("missing_support", replace(placement, supported=False)),
            ("design_rank", replace(placement, contrast=np.tile(X, 2))),
        ):
            off[key] = build_capture(geom, candidate, assay).mode
        for size in (55., 100.):
            coarse = build_capture(geom, placement, replace(assay, size_um=size))
            off[f"{size:g}_um"] = coarse.mode
            self.close(coarse.coefficient(0, slice(None), [0, 1], 2), np.repeat(ref.T[..., None], 2, axis=2), 1e-12)
        self.assertEqual(set(off.values()), {"mass_only"})
        with self.assertRaisesRegex(ValueError, "sum to at most one"):
            build_capture(geom, placement, replace(assay, native_kernel={"g": [[.6], [.6]]}))
        with self.assertRaisesRegex(ValueError, "sum to at most one"):
            build_capture(geometry([[.8, .8], [.3, .3]], [1, 1]), None, assay)
        full = next(cap.mass_blocks(p, d)).values
        chunked = np.zeros_like(full)
        for source, bins, values in cap.mass_blocks(p, d, source_block=1, gene_block=1, window_block=1):
            chunked[np.ix_(source, bins)] = values
        direct_g = np.array([sum(geom.n[a].item()*p[a, j]*d.D[0, j]
                                 * (pi[a, 0, j]*Bn[:, a]+pi[a, 1, j]*Bc[:, a])
                                 for j in range(2)) for a in range(2)])
        direct_h = (p @ d.D[1])[:, None] * geom.n.numpy()[:, None] * ref.T
        chunk_error = max(self.close(chunked, full, 1e-12),
                          self.close(full[:, ::2], direct_g, 1e-12),
                          self.close(full[:, 1::2], direct_h, 1e-12))
        total = (p @ d.D.T) * geom.n.numpy()[:, None]
        captured = full.reshape(2, 2, 2).sum(axis=1)
        uncaptured = total * np.column_stack((np.zeros(2), 1-ref.sum(axis=0)))
        conservation = self.close(captured + uncaptured, total, 1e-12)
        self.assertTrue(np.all(uncaptured[:, 1] > 0))
        atoms = GammaAtoms([[1., 1.]], 1., 1., .5)
        windows = ([0, 1], [2, 3])
        merged = window_mean(full, atoms, [0, 1, 2, 3], 4)
        summed = sum(window_mean(full, atoms, w, 4) for w in windows)
        merge_error = self.close(merged, summed, 1e-12)
        streamed = cap.mass_blocks(p, d, source_block=1, gene_block=1, window_block=1)
        self.close(window_mean(streamed, atoms, [0, 1, 2, 3], 4), merged, 1e-12)
        M, c = design(cap, d, ([(0, "g")],), [(i, gene) for i in range(2) for gene in d.genes])
        self.close([float((M @ p.ravel())[0]), float(c @ p.ravel())], [full[:, 0].sum(), merged], 1e-12)
        self.evidence.update(snr=cap.snr[0], snr_abs_error=snr_error, fine_mode=cap.mode,
                             disabled_modes=off, chunk_max_abs_error=chunk_error,
                             merge_abs_error=merge_error, conservation_max_abs_error=conservation,
                             uncaptured=uncaptured.tolist())

    def test_A4_joint_pgf_and_certified_readouts(self):
        atoms = GammaAtoms([[1.]], 1., 1., .5)
        fine, coarse = 2*(math.sqrt(2)-1), 2*(math.sqrt(5)-1)
        mass = [[fine, coarse-fine]]
        zero = [window_zero_prob(mass, atoms, w, 2) for w in ([0], [0, 1])]
        self.close(zero, [.5, .2], 1e-12)
        state = ([[2., 0.]], [[0., 2.]])
        _, _, _, pmf = _enumerate(2., .5, (1., 1.), .5)
        n = np.arange(len(pmf))
        discrete_mean = n @ pmf / 2
        discrete_var = n**2 @ pmf / 2 - discrete_mean**2
        discrete_cov = -discrete_mean**2
        z = np.array([.35, .8])
        mixture_pgf = sum(math.exp(log_pgf(m, atoms, z)) for m in state) / 2
        self.close(mixture_pgf, (z[0]**n + z[1]**n) @ pmf / 2, 1e-10)
        plugin = [[1., 1.]]
        variance_delta = discrete_var - cross_window_covariance(plugin, atoms, [0], [0], 2)
        cov_delta = discrete_cov - cross_window_covariance(plugin, atoms, [0], [1], 2)
        self.close([variance_delta, cov_delta], [1.5, -1.5], 1e-10)
        state_zeros = []
        for a in (.100109, 6.438300):
            b = 20 + 400/(20-a)
            prob = (b-20)/(b-a)
            expectation = prob*a + (1-prob)*b
            self.close(prob*(a-20)**2 + (1-prob)*(b-20)**2, 400, 1e-10)
            state_zeros.append(window_zero_prob([[expectation]], atoms, [0], 1))
        self.close(state_zeros, [1/121, 1/121], 1e-12)

        shape = (.7, 1.3)
        cases = ((3., .25, .35), (3., .25, .65), (3., .25, 0.), (3., .25, 1.),
                 (1e-120, .25, .35), (2., 1., .35))
        case_records = []
        for mu, fraction, rho in cases:
            active = GammaAtoms([[1.]], *shape, rho)
            result = readouts([[mu*fraction, mu*(1-fraction)]], active, [0, 1], [0], 2)
            self.assertEqual(result.status, "certified")
            q, expected, tail, _ = _enumerate(mu, fraction, shape, rho)
            self.assertGreater(result.q, 0.)
            q_error = abs(result.q/q-1.)
            self.assertLessEqual(q_error, 1e-12)
            width = self.enclosed(result.m_log_cpm_pos, expected, tail)
            _, _, _, gene_pmf = _enumerate(mu*fraction, 1., shape, rho)
            raw = float(np.log1p(np.arange(len(gene_pmf))) @ gene_pmf)
            self.enclosed(result.log1p_raw, raw)
            self.close(result.p0, gene_pmf[0], 1e-12)
            case_records.append(dict(mu_L=mu, fraction=fraction, rho=rho, q=result.q,
                                     q_rel_error=q_error, cpm_interval=list(result.m_log_cpm_pos),
                                     cpm_oracle=expected, enumeration_tail=tail, cpm_width=width,
                                     raw_interval=list(result.log1p_raw), raw_oracle=raw))
        witness = case_records[0]
        self.close(witness["q"], .84, 1e-12)
        self.close(witness["cpm_oracle"], 4.622702281115503, 1e-12)
        self.enclosed(witness["cpm_interval"], 4.622702281115503)
        empty = readouts([[0., 0.]], atoms, [0, 1], [0], 2)
        self.assertEqual((empty.q, empty.m_log_cpm_pos, empty.log1p_raw), (0., None, (0., 0.)))
        zero_gene = readouts([[0., 3.]], atoms, [0, 1], [0], 2)
        self.assertEqual((zero_gene.p0, zero_gene.m_log_cpm_pos, zero_gene.log1p_raw),
                         (1., (0., 0.), (0., 0.)))

        shared = GammaAtoms([[.75, .25], [.25, .75]], .7, 1.3, .35)
        full = np.array([[2., 0., .25], [0., 3., .50]])
        tiles = [MassTile(np.array([a]), np.array([b]), full[a:a+1, b:b+1])
                 for a in range(2) for b in range(3)]
        w1, w2 = [0, 2], [1, 2]
        full_cov = cross_window_covariance(full, shared, w1, w2, 3)
        tile_cov = cross_window_covariance(iter(tiles), shared, w1, w2, 3)
        tile_error = self.close(tile_cov, full_cov, 1e-10)
        expected_C = .35**2/.7*np.eye(2) + .65**2/1.3*(shared.omega.T @ shared.omega).toarray()
        self.close(tile_cov, .75 + full[:, w1].sum(axis=1) @ expected_C @ full[:, w2].sum(axis=1), 1e-10)
        z = [.4, .7, .2]
        self.close(log_pgf(iter(reversed(tiles)), shared, z), log_pgf(full, shared, z), 1e-10)
        self.evidence.update(
            between_scale_zero_rates=zero, variance_difference=variance_delta,
            cross_window_covariance_difference=cov_delta, same_mean_zero_rates=state_zeros,
            count_oracles=case_records, tile_covariance=tile_cov,
            tiled_covariance_abs_error=tile_error, q_zero_returns_none=True, zero_gene=True,
        )

    def test_A5_row_certificate_and_sharp_bounds(self):
        d = dictionary([[1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 2, 0]],
                       ("s0", "s1", "target"), [0, 1, 2, 3], [False]*4)
        cap = build_capture(geometry([[1.]], [1.]), None, Assay(55., d.genes, {}))
        source = ([(0, "s0")], [(0, "s1")], [(0, "s0")])
        M, c = design(cap, d, source, [(0, "target")])
        self.close(M, [[1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 0, 0]], 1e-12)
        self.close(c, [1, 1, 2, 0], 1e-12)
        K = MassPolytope((1, 4), 3.)
        cert = row_certificate(M, c, K)
        self.assertEqual(cert.status, "numeric_pass")
        q_error = self.close(cert.q_star, [.5, 2., .5], 1e-10)
        self.close(cert.amplification, math.sqrt(4.5), 1e-10)
        self.close(cert.decode([1, 1, 1]), 3., 1e-10)
        e1, e4 = np.eye(4)[[0, 3]]
        self.assertEqual(row_certificate(M, e1, K).status, "numeric_fail")
        lp, primal, dual = {}, [], []
        for budget, target, bounds in ((0., c, (3., 3.)), (0., e1, (0., 1.)),
                                       (.1, c, (2.7, 3.3)), (.1, e1, (0., 1.1))):
            result = sharp_bounds(M, target, K, [1., 1., 1.], budget)
            self.assertEqual(result.status, "optimal")
            self.close([result.lo, result.hi], bounds, 1e-8)
            key = f"{'c' if target is c else 'e1'}_eps_{budget:g}"
            lp[key] = [result.lo, result.hi]
            primal.extend(result.primal_residual)
            dual.extend(result.dual_gap)
        self.assertEqual(sharp_bounds(M, c, K, [2., 1., 1.], 0.).status, "infeasible")
        fixed = replace(K, fixed_zero=(False, False, False, True))
        self.assertEqual(fixed.affine_hull().basis.shape, (4, 3))
        self.assertEqual(row_certificate(M, e4, K).status, "numeric_fail")
        fixed_cert = row_certificate(M, e4, fixed)
        self.assertEqual(fixed_cert.status, "numeric_pass")
        self.close(fixed_cert.decode([1, 1, 1]), 0., 1e-12)
        fixed_lp = sharp_bounds(M, e4, fixed, [1., 1., 1.], .1)
        self.close([fixed_lp.lo, fixed_lp.hi], [0., 0.], 1e-12)
        near = row_certificate(np.diag([1., 1e-12]), [0., 1.])
        self.assertEqual((near.rank, near.status), (2, "numeric_pass"))
        self.close(near.amplification / 1e12, 1., 1e-12)
        self.close(near.back_substitution_residual, 0., 1e-12)
        anchor = np.array([[1., 1., 1.], [1., 1., 0.], [1., 0., 0.]])
        determinant = float(np.linalg.det(anchor))
        self.close(determinant, -1., 1e-12)
        anchor_cert = row_certificate(anchor, [0., 1., 0.])
        self.close(anchor_cert.q_star, [0., 1., -1.], 1e-10)
        self.evidence.update(
            q_star=cert.q_star.tolist(), q_max_abs_error=q_error, q_norm=cert.amplification,
            row_residual=cert.residual, back_substitution_residual=cert.back_substitution_residual,
            singular_values=cert.singular_values.tolist(), rank=cert.rank, threshold=cert.threshold,
            lp=lp, max_lp_primal_residual=max(primal), max_lp_dual_gap=max(dual),
            fixed_p4=0., near_singular_amplification=near.amplification,
            anchor_determinant=determinant,
        )


if __name__ == "__main__":
    unittest.main()
