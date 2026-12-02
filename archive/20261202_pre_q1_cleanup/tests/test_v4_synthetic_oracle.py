"""Stage A synthetic and independent numerical witnesses for BioMech-ST V4."""

import itertools
import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np
from scipy.optimize import least_squares
from scipy.special import betaln
from scipy.stats import nbinom
import torch
from torch.nn import functional as nnf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.v4 import (
    BarrierTransportSolver, BioMechEquilibriumCore, BoundedLineageCalibration,
    CertifiedPGFTable, DualNormEquilibriumFn, Exposures, OrthogonalSlideProjection,
    SignedSparseWeight, TissueGeometry, assemble_complex_capacity,
    chunked_physical_mixture, compute_exposures, compute_other_genes_weight,
    crop_mask_pad_1x, exact_nb_dm_frullani_oracle, project_dual_norm_budget,
    weighted_poisson_deviance,
)

FP64 = torch.float64
SEED = 1729


def t(value):
    return torch.as_tensor(value, dtype=FP64)


def maximum(value):
    return float(value.detach().abs().amax())


def geometry(footprints, *, barrier=1., calibrated=True, mode="enhanced_instance"):
    p = t(footprints)
    atoms = p.shape[1]
    return TissueGeometry(
        torch.ones(atoms, dtype=FP64), torch.eye(atoms, dtype=FP64),
        p.to_sparse_csr(), (torch.ones((atoms, atoms), dtype=FP64)
                            - torch.eye(atoms, dtype=FP64)),
        t([[-1., 1.]]), t([barrier]), t([1., 4.]), t([[.4, .2]]).expand(atoms, 2),
        mode, calibrated,
    )


def zero_bypass_response(geom, solver, stimulus):
    """Receiver zero sees environmental channels but has a disconnected target."""
    exposures = compute_exposures(
        geom, solver, t([[[1.]], [[1.]]]), torch.stack((stimulus*0., stimulus)).reshape(2, 1),
        torch.zeros(2, 1, 1, 1, dtype=FP64), t([[1.]]), t([[1.]]),
        t([[0.]]), t([[1.]]), t([[.4, .2]]), 1., 1.,
    )
    exposures = Exposures(*exposures[:2], exposures.ecm * stimulus)
    core = BioMechEquilibriumCore(
        t([[1., 1.]]), t([[[.2], [.1]]]), t([[[0., 0., 0.], [.2, .3, .3]]]),
        t([[[.1], [.1]]]), t([[[.2, 0.], [0., .2]]]),
        t([[[1., 0.], [0., 1.]]]), t([[[0.], [.5]]]),
        t([[[.2]]]), t([[[.3]]]), t([[.1, -.2]]), t([.5]), 1., 1.,
    )
    return core(t([[[.4]], [[.1]]]), exposures, t([.3]))[0, 0].exp()


def _five_point(evaluate, point, index, step):
    unit = torch.zeros_like(point)
    unit[index] = step
    return (-evaluate(point+2*unit) + 8*evaluate(point+unit)
            - 8*evaluate(point-unit) + evaluate(point-2*unit)) / (12*step)


BLOCKS = (2, 2, 2, 2, 1, 1, 2, 2, 2, 2, 6, 2, 4, 1, 2, 4, 1, 2, 1, 1)


def _transport_loss(theta, geom, solver):
    # Differentiate sources, routing, all TF inputs, feedback, and readout.
    (sig, c, cs, mix, secreted, contact, ecm, d, m, a, v, b, w, z,
     basal, tf, u, r, um, gamma) = theta.split(BLOCKS)
    exposure = compute_exposures(
        geom, solver, c.reshape(2, 1, 1), sig[:, None], cs.reshape(2, 1, 1, 1),
        contact.reshape(1, 1), secreted.reshape(1, 1), t([[1.]]),
        mix[None], ecm[None], 1., 1.4,
    )
    core = BioMechEquilibriumCore(
        d[None], a.reshape(1, 2, 1), v.reshape(1, 2, 3), b.reshape(1, 2, 1),
        w.reshape(1, 2, 2), tf.reshape(1, 2, 2), r.reshape(1, 2, 1),
        um.reshape(1, 1, 1), u.reshape(1, 1, 1), basal[None], gamma, .7, .8,
    )
    decode = core.prepare_readout(m.reshape(2, 1, 1), exposure, z)
    mu = chunked_physical_mixture(
        geom.A_cap, geom.n, torch.ones(2, 1, dtype=FP64), decode, 1, 1,
        d_g=t([.8, 1.4]),
    )
    return weighted_poisson_deviance(t([[.15, .4], [.3, .35]]), mu, t([.6, 1.3]),
                                     slide_weight=.7, window_weights=t([1., 3.]))


def _signed_deviance_residual(prediction, target, weights):
    """Smooth signed square root of D(target, prediction) for least squares."""
    change = prediction/target - 1.
    small = abs(change) < 1e-4
    local = np.where(small, change, 0.)
    ratio = .5 + local*(-1/3 + local*(.25 + local*(-.2 + local/6)))
    distant = np.where(small, .4, change)
    ratio = np.where(small, ratio, (distant - np.log1p(distant))/distant**2)
    return (change * np.sqrt(weights * target * ratio)).ravel()


def _gain_observable(inputs, capture, params, swapped):
    gains, log_edges, basal = params[:2], params[2:4], params[4:]
    forcing = inputs * gains
    h = np.zeros_like(forcing)
    for _ in range(15):
        value = np.tanh(forcing + .2*h)
        h += (value-h)/(1.-.2*(1.-value**2))
    private = (h[:, ::-1] if swapped else h) * np.exp(log_edges)
    # Two fixed reference edges anchor the TF columns. The third gene is stable.
    logits = np.column_stack((private, np.zeros_like(h[:, 0]), .8*h)) + basal
    return capture @ np.exp(logits)


def _gain_fit(inputs, capture, target, weights, swapped, starts):
    edge_limit = math.log(2.)
    bounds = ([0., 0., -edge_limit, -edge_limit, *([-1.]*5)],
              [1., 1., edge_limit, edge_limit, *([1.]*5)])
    fits = []
    for gains in starts:
        start = np.r_[gains, [-.12, .12], np.zeros(5)]

        def residual(params):
            output = _gain_observable(inputs, capture, params, swapped)
            return _signed_deviance_residual(output, target, weights)

        fit = least_squares(residual, start, bounds=bounds, gtol=1e-13, ftol=1e-13, xtol=1e-13)
        if not fit.success:
            raise AssertionError(fit.message)
        fits.append((float(np.dot(fit.fun, fit.fun)/len(target)), fit.x))
    return fits


def _enumerate_nb_dm(s, p, kappa=3., alpha=4., C0=1e4):
    """Independent NB by depth and beta-binomial by count, including depth zero."""
    positive = kappa/(kappa+s)
    cutoff = max(1, int(nbinom.isf(1e-15, kappa, positive)))
    while nbinom.sf(cutoff, kappa, positive) >= 1e-14:
        cutoff += 1
    tail = nbinom.sf(cutoff, kappa, positive)
    first_moment_tail = s * nbinom.sf(cutoff-1, kappa+1., positive)
    nb = nbinom.pmf(np.arange(cutoff+1), kappa, positive)
    if s < 1e-6:
        nb[0] = math.exp(-kappa*math.log1p(s/kappa))
        for depth in range(1, cutoff+1):
            nb[depth] = nb[depth-1]*(kappa+depth-1)/depth * (s/(kappa+s))
    raw, log_raw, log_cpm, p_zero = 0., 0., 0., nb[0]
    a, b = alpha*p, alpha*(1.-p)
    for depth in range(1, cutoff+1):
        if p in (0., 1.):
            values = np.array([depth*p])
            probability = np.ones(1)
        else:
            values = np.arange(depth+1)
            k = values[:-1]
            zero = np.exp(betaln(a, b+depth) - betaln(a, b))
            ratio = ((depth-k)/(k+1))*((a+k)/(b+depth-k-1))
            probability = zero * np.r_[1., np.cumprod(ratio)]
        raw += nb[depth] * (probability @ values)
        log_raw += nb[depth] * (probability @ np.log1p(values))
        log_cpm += nb[depth] * (probability @ np.log1p(C0*values/depth))
        p_zero += nb[depth] * probability[0] * (values[0] == 0)
    q = float(nb[1:].sum())
    return np.array([raw, log_raw, log_cpm/q, q, p_zero]), float(tail), float(first_moment_tail)


class StageAWitnesses(unittest.TestCase):
    """Each test emits a serializable evidence record for the CLI."""

    def setUp(self):
        self.rng = torch.Generator().manual_seed(SEED)
        self.evidence = {}
        self.started = time.perf_counter()

    def tearDown(self):
        self.evidence["wall_seconds"] = time.perf_counter() - self.started

    def test_A1_geometry_orthogonality_zero_bypass(self):
        first, second = t([.5, .5])*t([2., 1.]), t([2/3, 1/3])*t([1.5, 1.5])
        self.assertTrue(torch.equal(first, second))
        q0 = t([[.2, .0, .8], [1., .0, .0], [.5, .4, .1]])
        calibration = BoundedLineageCalibration()
        q = calibration(q0, t([[9., 5., -7.], [.9, .2, .7], [-2., 1., .9]]))
        self.assertTrue(torch.equal(q[q0 == 0], q0[q0 == 0]))
        ratio = q[q0 > 0] / q0[q0 > 0]
        self.assertGreaterEqual(float(ratio.min()), math.exp(-.5))
        self.assertLessEqual(float(ratio.max()), math.exp(.5))
        self.assertLess(maximum(q.sum(-1)-1.), 1e-15)

        image = torch.rand(3, 8, 9, generator=self.rng, dtype=FP64) * 255.
        outer = torch.rand(image.shape, generator=self.rng, dtype=FP64) * 255.
        # A boundary crop exercises both exact image support and padding.
        outer[..., :3, :3] = image[..., :3, :3]
        outside = torch.ones_like(image, dtype=torch.bool)
        outside[..., :3, :3] = False
        self.assertTrue((outer[outside] != image[outside]).all())

        def encode(patch):
            separated = torch.log1p(patch/255.)
            small = nnf.interpolate(separated[None], size=(3, 3), mode="bilinear",
                                    align_corners=False)[0]
            m = small.mean(dim=(-2, -1))
            q = calibration(t([[.5, .5, 0.]]), m[None])
            return q, m

        local = [encode(crop_mask_pad_1x(x, (1, 1), 2)) for x in (image, outer)]
        diff = max(maximum(a-b) for a, b in zip(*local, strict=True))
        self.assertEqual(diff, 0.)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(*local, strict=True)))

        def broken(x):
            tokens = x.reshape(3, -1)/255.
            return (tokens * tokens.softmax(-1)).sum(-1)

        broken_diff = maximum(broken(image)-broken(outer))
        self.assertGreater(broken_diff, 0.)
        projection = OrthogonalSlideProjection(t([1., 2., 1., 4.]))
        e = t([[.4, -1.], [1.5, .6], [2.6, 7.], [-.4, .3]])
        slide, within = projection(e)
        pythagoras = maximum(projection.squared_norm(e) - projection.squared_norm(slide)
                              - projection.squared_norm(within))
        self.assertEqual(float(projection.omega_s.sum()), 1.)
        self.assertLess(pythagoras, 1e-14)
        before, after = t([[.8, .2], [0., 0.]]), t([[.8, .2], [.5, -1.]])
        leak = maximum((after-after.mean(0))[0] - (before-before.mean(0))[0])
        self.assertGreater(leak, 0.)

        geom = geometry([[1., 0.], [0., 1.]])
        muted = geometry([[1., 0.], [0., 1.]], calibrated=False, mode="self_contained_grid")
        self.assertEqual(muted.J_c._nnz(), 0)
        solver = BarrierTransportSolver(geom, (1.,))
        signal = t(.4).requires_grad_()
        baseline = zero_bypass_response(geom, solver, signal)
        perturbed = zero_bypass_response(geom, solver, t(.9))
        change = perturbed-baseline
        cut = torch.autograd.grad(baseline[0], signal, retain_graph=True)[0]
        live = torch.autograd.grad(baseline[1], signal)[0]
        self.assertEqual(float(change[0].detach()), 0.)
        self.assertEqual(float(cut), 0.)
        self.assertGreater(float(change[1].detach()), 1e-3)
        self.assertGreater(float(live), 1e-3)
        self.evidence.update(
            anchor_mass=first.tolist(), lineage_ratio_range=[float(ratio.min()), float(ratio.max())],
            crop_max_abs_diff=diff, broken_attention_max_abs_diff=broken_diff,
            orthogonality_abs_error=pythagoras, recentering_leak=leak,
            cut_finite_difference=float(change[0].detach()), cut_gradient=float(cut),
            uncut_finite_difference=float(change[1].detach()), uncut_gradient=float(live),
        )


    def test_A2_transport_and_implicit_adjoint(self):
        geom = geometry([[.5], [.5]])
        solver = BarrierTransportSolver(geom, (1.,))
        constant_error = maximum(solver.solve(geom.M_A, 0)-1.)
        self_kernel = float(solver.projected_self_kernel()[0, 0])
        self.assertLess(constant_error, 1e-13)
        self.assertLess(abs(self_kernel-.25), 1e-13)
        closed = BarrierTransportSolver(geometry([[1., 0.], [0., 1.]], barrier=0.), (1.,))
        cross_flux = float(closed.solve(t([1., 0.]), 0)[1])
        self.assertEqual(cross_flux, 0.)

        rhs = t([[1., -2., 0.], [4., 1., 0.]])
        reference = solver.solve(rhs, 0)
        pcg_parity, pcg_residual = {}, {}
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            local_rhs = rhs.to(device).requires_grad_()
            pcg = solver.solve(local_rhs, 0, method="pcg")
            vjp = torch.autograd.grad(pcg, local_rhs, torch.ones_like(pcg))[0]
            self.assertLess(maximum(vjp.cpu()-solver.solve(torch.ones_like(rhs), 0)), 1e-13)
            pcg_parity[device] = maximum(pcg.cpu()-reference)
            pcg_residual[device] = maximum(t(solver.F_m[0].toarray()) @ pcg.cpu()-rhs)
            self.assertLess(pcg_parity[device], 1e-13)
            self.assertLess(pcg_residual[device], 1e-13)

        cap = t([[[.6]]])
        source = t([[.75]])
        joint = t([[[[.11]]]])
        args = geom, solver, cap, source, joint, t([[1.]]), t([[1.]])
        post = t([[1.]]), t([[.5, .1]]), 1., 1.
        disallowed = float(compute_exposures(*args, t([[0.]]), *post).secreted.item())
        allowed = float(compute_exposures(*args, t([[1.]]), *post).secreted.item())
        self.assertEqual(disallowed, 0.)
        self.assertLess(abs(allowed - .0275), 1e-15)
        self.assertGreater(abs(allowed - .25*.6*.75), .08)
        complementary = assemble_complex_capacity(t([[1., 0.], [0., 1.]]), [0, 1], [1., 1.])
        self.assertEqual(float(complementary.mean()), 0.)

        signed = SignedSparseWeight(t([[1., 0.], [-2., -.5], [0., .25]]))
        with torch.no_grad():
            signed.beta_family.fill_(.4)
            signed.xi_e.copy_(t([10., -10.]))
        self.assertTrue(torch.equal(signed(), t([[1., 0.], [-4., -.5], [0., .125]])))

        d = t([1., .9])
        a, v, b, w = project_dual_norm_budget(
            d, t([[2.], [-.1]]), t([[.7], [.1]]), t([[.3], [.7]]),
            t([[.9, -.2], [.8, .7]]),
        )
        inputs = (d[:, None]*torch.cat((a, v, b), 1)).abs().sum(1)
        feedback = (d[:, None]*w).abs()
        row, col = float(feedback.sum(1).max()), float(feedback.sum(0).max())
        self.assertLessEqual(float(inputs.max()), 1.)
        self.assertLessEqual(max(row, col), .5)
        m, e, z = t([[.4], [-1.]]), t([[.3], [-1.]]), t([.9])
        h, residual = DualNormEquilibriumFn.apply(d, a, v, b, w, m, e, z, 1e-8)
        tight, _ = DualNormEquilibriumFn.apply(d, a, v, b, w, m, e, z, 1e-15)
        true_residual = ((d * (m @ a.T + e @ v.T + z @ b.T + h @ w.T)).tanh()-h).abs().amax(1)
        self.assertTrue(torch.equal(residual, true_residual))
        gap = maximum(tight-h)
        residual_bound = 2*maximum(residual)
        self.assertLessEqual(gap, residual_bound+3e-15)
        saturated, _ = DualNormEquilibriumFn.apply(
            t([1., 1.]), t([[1.], [1.]]), t([[0.], [0.]]), t([[0.], [0.]]),
            t([[0., .5], [.5, 0.]]), t([[1.]]), t([[1.]]), t([1.]),
        )
        slope_min = float((1.-saturated.square()).min())
        slope_floor = 1./math.cosh(1.5)**2
        self.assertGreaterEqual(slope_min, slope_floor)
        self.assertLess(slope_min, .3)

        # Identity read-in exposes the adjoint as grad_x / tanh'(activation).
        x = t([[.2, -.6]]).requires_grad_()
        eye = torch.eye(2, dtype=FP64)
        w = t([[.19, -.11], [.23, .18]])
        h_adj, _ = DualNormEquilibriumFn.apply(t([1., 1.]), eye, t([[0.], [0.]]),
                                               t([[0.], [0.]]), w, x, t([[0.]]), t([0.]))
        upstream = t([[.75, -.31]])
        adj_slope = (1.-(x.detach()+h_adj.detach() @ w.T).tanh().square())[0]
        adjoint = torch.autograd.grad(h_adj, x, upstream)[0][0]/adj_slope
        system = eye - (adj_slope[:, None]*w).T
        adjoint_ref = torch.linalg.solve(system, upstream[0])
        adj_residual = float((system @ adjoint-upstream[0]).abs().sum())
        adj_error = float((adjoint-adjoint_ref).abs().sum())
        self.assertLess(adj_residual, 1e-12)
        self.assertLessEqual(adj_error, 2*adj_residual + 2e-15)

        fixture = geometry([[.8, .25], [.2, .75]])
        fixture_solver = BarrierTransportSolver(fixture, (.7, 1.4))
        size = sum(BLOCKS)
        point = (.08 + .22*torch.rand(size, generator=self.rng, dtype=FP64)).requires_grad_()

        def evaluate(value):
            return _transport_loss(value, fixture, fixture_solver)

        analytic = torch.autograd.grad(evaluate(point), point)[0]
        adjoint_errors, adjoint_worst = [], []
        for step in (4e-4, 2e-4):
            with torch.no_grad():
                fd = torch.stack([_five_point(evaluate, point, index, step) for index in range(size)])
            rel = float(torch.linalg.vector_norm(analytic-fd)/torch.linalg.vector_norm(fd))
            supported = fd.abs() > 1e-8
            worst = maximum((analytic[supported]-fd[supported])/fd[supported])
            self.assertLess(rel, 1e-6)
            self.assertLess(worst, 1e-6)
            if (~supported).any():
                self.assertLess(maximum(analytic[~supported]-fd[~supported]), 1e-10)
            adjoint_errors.append(rel)
            adjoint_worst.append(worst)
        self.evidence.update(
            constant_field_abs_error=constant_error, projected_self_kernel=self_kernel,
            closed_cross_flux=cross_flux, pcg_value_max_abs_diff=pcg_parity,
            pcg_true_residual_max_abs=pcg_residual, paracrine_no_autocrine=disallowed,
            gated_joint_autocrine=allowed, marginal_product_counterfactual=.25*.6*.75,
            complementary_complex_capacity=0., input_row_norm=float(inputs.max()),
            feedback_row_norm=row, feedback_column_norm=col, forward_error=gap,
            forward_twice_residual=residual_bound, tanh_slope_floor=slope_floor,
            observed_minimum_slope=slope_min, adjoint_true_l1_residual=adj_residual,
            adjoint_l1_error=adj_error, five_point_steps=[4e-4, 2e-4],
            full_gradient_relative_errors=adjoint_errors, worst_coordinate_errors=adjoint_worst,
        )

    def test_A3_gain_recovery_and_shuffled_graph(self):
        crossed = np.array(list(itertools.product((0., 1.), repeat=2)))
        pure = np.eye(4)
        mixed = (pure + np.roll(pure, 1, axis=0))*.5
        capture = np.r_[pure, mixed]
        true = np.r_[.6, .85, 0., 0., -.12, .17, .07, -.19, .22]
        target = _gain_observable(crossed, capture, true, False)
        starts = ((.18, .26), (.48, .74), (.9, .65))
        recoveries, shuffled, lower_bounds = {}, {}, {}
        for nu in (0., .5, 1.):
            weights = (target.mean(0)+1.)**(-nu)
            fits = _gain_fit(crossed, capture, target, weights, False, starts)
            recoveries[str(nu)] = [p[:2].tolist() for _, p in fits]
            self.assertLess(max(np.abs(p[:2]-true[:2]).max() for _, p in fits), 1e-6)
            wrong = _gain_fit(crossed, capture, target, weights, True, starts)
            shuffled[str(nu)] = min(risk for risk, _ in wrong)
            # Profile the blind private marker's pure-window group means for
            # a global lower bound valid even outside the optimizer's result.
            lower = 0.
            for gene in (0, 1):
                for value in (0., 1.):
                    group = target[:4, gene][crossed[:, 1-gene] == value]
                    residual = _signed_deviance_residual(group.mean(), group, weights[gene])
                    lower += float(residual @ residual)/len(target)
            lower_bounds[str(nu)] = lower
            self.assertGreater(lower, 1e-3)
            self.assertGreaterEqual(shuffled[str(nu)], lower)

        # Check the optimizer's vectorized observable against the actual Core.
        identity = torch.eye(2, dtype=FP64)[None]
        zero = torch.zeros(4, 1, 1, dtype=FP64)
        e = Exposures(zero, zero, zero)
        readout = t([[[1., 0.], [0., 1.], [0., 0.], [.8, 0.], [0., .8]]])
        core = BioMechEquilibriumCore(
            t([[1., 1.]]), identity, t([[[0.]*3, [0.]*3]]), t([[[0.], [0.]]]),
            .2*identity, readout, t([[[0.]]*5]), t([[[0., 0.]]]), t([[[0.]]]),
            t(true[4:])[None], t([0.]), 1., 1.,
        )
        m = t(np.arctanh(crossed*true[:2]))[:, None, :]
        decode = core.prepare_readout(m, e, t([0.]))
        parity = maximum(chunked_physical_mixture(
            t(capture), t([1.]*4), t([[1.]]*4), decode, 2, 2,
        )-t(target))
        self.assertLess(parity, 1e-11)

        collinear = crossed[:, [0, 0]]
        tie = _gain_observable(collinear, capture, true, False)
        tie_risk = min(risk for risk, _ in _gain_fit(
            collinear, capture, tie, np.ones(5), True, starts,
        ))
        self.assertLess(tie_risk, 1e-12)

        def abundance(g):
            h = np.tanh(g)
            return np.exp(h)+2*np.exp(-h)

        wanted = abundance(.95)
        u_prime_zero = -1.
        risk_prime_zero = (1.-wanted/3.)*u_prime_zero
        zero_risk = float(np.square(_signed_deviance_residual(3., wanted, 1.)).sum())
        self.assertGreater(risk_prime_zero, 0.)
        self.assertGreater(zero_risk, 0.)
        self.assertGreater(float(np.square(_signed_deviance_residual(
            abundance(1e-3), wanted, 1.,
        )).sum()), zero_risk)
        boundary_solutions = []
        for start in (0., .15, .6, .9, 1.):
            fit = least_squares(lambda g: _signed_deviance_residual(abundance(g), wanted, 1.),
                                [start], bounds=(0., 1.), gtol=1e-14, xtol=1e-14, ftol=1e-14)
            self.assertTrue(fit.success)
            boundary_solutions.append((float(fit.cost * 2), float(fit.x[0])))
        recovered_boundary = min(boundary_solutions)
        self.assertLess(abs(recovered_boundary[1]-.95), 1e-6)
        self.assertLess(boundary_solutions[0][1], 1e-7)
        self.evidence.update(
            recovered_gains=recoveries, shuffled_excess_risk=shuffled,
            shuffled_global_risk_lower_bound=lower_bounds, collinear_excess_risk=tie_risk,
            crossed_core_forward_parity=parity, boundary_U_derivative=u_prime_zero,
            boundary_risk_derivative=risk_prime_zero, boundary_excess_risk=zero_risk,
            boundary_multistart_fit=boundary_solutions, recovered_boundary_gain=recovered_boundary[1],
        )


    def test_A4_physical_mixture_and_chunk_gradients(self):
        lambda_log = t([[[.8, -.8]], [[-.8, .8]]])
        capture = t([[.5, .5]])
        mean = chunked_physical_mixture(capture, t([1., 1.]), t([[1.], [1.]]),
                                       lambda a, g: lambda_log[a, :, g], 1, 1, num_genes=2)
        self.assertLess(maximum(mean-math.cosh(.8)), 1e-12)

        def abundance(x):
            return (2*(x/(1.+x)).tanh()).exp()

        states = t([0., 2.])
        probabilities = t([.5, .5])
        exact = float(probabilities @ abundance(states))
        collapsed = float(abundance(probabilities @ states))
        correlated_100 = states[:, None].expand(2, 100) @ torch.full((100,), .01, dtype=FP64)
        enumerated = float(probabilities @ abundance(correlated_100))
        trigger = abs(collapsed-enumerated)/enumerated
        self.assertGreater(trigger, .01)
        self.assertLess(abs(exact-enumerated), 1e-12)
        self.assertLess(abs(exact-2.103869), 5e-7)
        self.assertLess(abs(collapsed-2.519938), 5e-7)

        n, q = t([.8, 1.1]), t([[1.], [1.]])
        original = torch.eye(2, dtype=FP64)
        native = chunked_physical_mixture(original, n, q, lambda a, g: lambda_log[a, :, g],
                                         1, 2, num_genes=2)
        merged = chunked_physical_mixture(original.sum(0, keepdim=True), n, q,
                                          lambda a, g: lambda_log[a, :, g], 2, 1, num_genes=2)
        additivity = maximum(native.sum(0)-merged[0])
        self.assertLess(additivity, 1e-13)

        shape = (9, 3, 7)
        q0 = torch.rand(shape[:2], generator=self.rng, dtype=FP64).softmax(-1)
        q0[0] = t([0., 1., 0.])
        base = torch.randn(shape, generator=self.rng, dtype=FP64)*.45
        atoms = .5 + torch.rand(shape[0], generator=self.rng, dtype=FP64)
        c0 = torch.rand(5, shape[0], generator=self.rng, dtype=FP64)
        c0[c0 < .35] = 0.
        c0[-1] = 0.
        c1 = c0.roll(1, dims=1)
        localization = ("r", "n", "n", "r", "n", "r", "n")
        scaling = torch.rand(7, generator=self.rng, dtype=FP64)+.3
        objective = torch.randn(5, 7, generator=self.rng, dtype=FP64)
        parity = {}
        for dtype, tolerance in ((FP64, 1e-12), (torch.float32, 1e-5)):
            local_q = q0.to(dtype).clone().requires_grad_()
            load = base.to(dtype).clone().requires_grad_()
            mass = atoms.to(dtype).clone().requires_grad_()
            d_g = scaling.to(dtype).clone().requires_grad_()
            inputs = local_q, load, mass, d_g
            # Structural zeros are fixed support in both pullbacks.
            masked_q = local_q * (q0 > 0)
            atom = mass[:, None]*(masked_q[:, :, None]*load.exp()).sum(1)
            values = torch.stack([
                (c0 if kind == "r" else c1).to(dtype) @ atom[:, gene]
                for gene, kind in enumerate(localization)
            ], dim=-1)*d_g
            cost = (values*objective.to(dtype)).sum()
            gradients = torch.autograd.grad(cost, inputs)
            comparisons = []
            for ba, bg in ((1, 1), (2, 3), (4, 2), (8, 6)):
                output = chunked_physical_mixture(
                    {"r": c0.to_sparse_csr(), "n": c1.to_sparse()}, mass, local_q,
                    lambda a, g: load[a, :, g], ba, bg, d_g=d_g, localization=localization,
                )
                pullback = torch.autograd.grad((output*objective.to(dtype)).sum(), inputs)
                error = maximum(output-values)
                grad_error = max(maximum(g-r) for g, r in zip(pullback, gradients, strict=True))
                self.assertLess(error, tolerance)
                self.assertLess(grad_error, tolerance)
                comparisons.append(dict(B_a=ba, B_g=bg, value_error=error, gradient_error=grad_error))
            parity[str(dtype)] = comparisons
        extreme = chunked_physical_mixture(
            t([[1., 0.]]), t([1e-300, 1.]), t([[1.], [1.]]),
            lambda a, g: t([[[800.]], [[900.]]])[a, :, g], 1, 1,
            num_genes=1, d_g=t([math.exp(-110.)]),
        )
        self.assertLess(maximum(extreme - math.exp(800. - 300.*math.log(10.) - 110.)), 1e-13)
        self.evidence.update(
            cosh_mixture=mean.tolist()[0], exact_correlated_sender_mean=exact,
            deterministic_sender_mean=collapsed, hundred_sender_enumeration=enumerated,
            trigger_relative_gap=trigger, capture_additivity_abs_error=additivity,
            chunk_parity=parity,
        )

    def test_A5_observation_oracle_and_certified_table(self):
        kappa, alpha, C0 = 3., 4., 1e4
        errors = []
        max_tail, max_tail_mass = 0., 0.
        enum_cases = [(s, p) for s in (.1, 2.5, 50., 500.) for p in (1e-5, .01, .25)]
        enum_cases += [(1e-12, .25), (2.5, 0.), (2.5, 1.)]
        references, discrete = {}, {}
        for s, p in enum_cases:
            independent, tail, tail_mass = _enumerate_nb_dm(s, p)
            exact = exact_nb_dm_frullani_oracle(s, p, kappa, alpha, C0)
            differences = np.abs(np.array(exact)-independent)
            self.assertLess(tail, 1e-13)
            self.assertLess(float(differences.max()), 1e-10)
            max_tail = max(max_tail, tail)
            max_tail_mass = max(max_tail_mass, tail_mass)
            errors.append(differences)
            references[s, p] = exact
            discrete[s, p] = independent
        limit = exact_nb_dm_frullani_oracle(1e-12, .25, kappa, alpha, C0)
        self.assertLess(abs(limit.m_log_cpm_pos - .25*math.log1p(C0)), 1e-10)
        self.assertEqual(tuple(exact_nb_dm_frullani_oracle(0., .25, kappa, alpha)), (0., 0., None, 0., 1.))

        mean = t([[.4, 1.1, .3, .7], [1.5, .6, .5, 2.]])
        collapsed = torch.cat((mean[:, :2], mean[:, 2:].sum(-1, keepdim=True)), dim=-1)
        self.assertLess(maximum(collapsed.sum(-1)-mean.sum(-1)), 1e-15)
        panel, other = collapsed.mean(0)[:2], collapsed.mean(0)[2]
        a_panel = (panel+1.).rsqrt()
        other_weight = compute_other_genes_weight(a_panel, panel, other)
        self.assertLess(maximum(other_weight*other - (a_panel*panel).mean()), 1e-15)
        weights = torch.cat((a_panel, other_weight[None]))
        observable = references[2.5, .25]
        independent, _, _ = _enumerate_nb_dm(2.5, .25)
        positive_library_error = abs(observable.m_raw/observable.q_pos - independent[0]/independent[3])
        self.assertLess(positive_library_error, 1e-10)
        base_risk = float(weighted_poisson_deviance(collapsed, collapsed, weights))
        perturbations = [t([[.02, 0., -.02], [-.02, 0., .02]]),
                         t([[0., 0., .4], [0., 0., 0.]]),
                         t([[1e-10, 0., 0.], [0., 0., 0.]]), collapsed*.1]
        risks = [float(weighted_poisson_deviance(collapsed, collapsed+delta, weights))
                 - base_risk for delta in perturbations]
        self.assertEqual(base_risk, 0.)
        self.assertGreater(min(risks), 0.)
        self.assertEqual(float(weighted_poisson_deviance(
            torch.tensor([[0, 1], [2, 0]]), t([[0., 1.], [2., 0.]]), t([1., 1.]),
        )), 0.)
        zero = t([0.]).requires_grad_()
        zero_risk = weighted_poisson_deviance(t([0.]), zero, t([1.]), slide_weight=0.)
        self.assertEqual(float(zero_risk.detach()), 0.)
        self.assertEqual(float(torch.autograd.grad(zero_risk, zero)[0]), 1.)

        start = time.perf_counter()
        table = CertifiedPGFTable(kappa=kappa, alpha=alpha, s_max=35768., C0=C0)
        build_seconds = time.perf_counter() - start
        self.assertEqual(table.coefficients.nbytes, 6718464)
        table_grid = []
        for s, p in itertools.product((.1, 1., 2.5, 50., 500., 35768.),
                                      (0., 1e-7, 1e-5, 1e-3, .01, .25, .99, 1.)):
            expected = references.get((s, p))
            if expected is None:
                expected = exact_nb_dm_frullani_oracle(s, p, kappa, alpha, C0)
            out, radius, order = table.evaluate_with_error(s, p)
            error = np.abs(np.array(out)-np.array(expected))
            self.assertLess(float(error.max()), 1e-4)
            self.assertTrue(np.all(error[[1, 2, 4]] <= radius + 1e-10))
            self.assertLess(float(radius.max()), 1e-4)
            if p in (0., 1.):
                self.assertEqual(out.m_log_cpm_pos, 0. if p == 0. else math.log1p(C0))
            table_grid.append(dict(s=s, p=p, max_abs_error=float(error.max()),
                                   readout_errors=error.tolist(), radii=radius.tolist(), order=order))
        discrete_table_errors = []
        for (s, p), expected in discrete.items():
            out, radius, _ = table.evaluate_with_error(s, p)
            error = np.abs(np.array(out) - expected)
            self.assertTrue(np.all(error[[1, 2, 4]] <= radius + 1e-10))
            self.assertLess(float(error.max()), 1e-4)
            discrete_table_errors.append(float(error.max()))
        self.assertIsNone(table(0., .25).m_log_cpm_pos)
        # Derivatives across both sides of the x/y tile overlap are continuous.
        smoothness = 0.
        dx = 1e-5
        for coordinate in (table.width*9-table.overlap, table.width*9+table.overlap):
            for along_x in (True, False):
                def values(value):
                    return table.kernels(value, .7) if along_x else table.kernels(6., value)
                left = (3*values(coordinate)-4*values(coordinate-dx)+values(coordinate-2*dx))/(2*dx)
                right = (-3*values(coordinate)+4*values(coordinate+dx)-values(coordinate+2*dx))/(2*dx)
                smoothness = max(smoothness, float(np.max(np.abs(left-right))))
        self.assertLess(smoothness, 1e-7)
        self.evidence.update(
            enumeration_cases=len(enum_cases), max_enumeration_nb_tail=max_tail,
            max_enumeration_omitted_mass=max_tail_mass,
            max_exact_vs_enumeration_error=float(np.max(errors)),
            enumeration_comparison_by_output=np.max(errors, axis=0).tolist(),
            readout_order=["raw", "log_raw", "log_cpm_pos", "q_pos", "p_zero"],
            radius_order=["log_raw", "log_cpm_pos", "p_zero"],
            positive_library_mu_over_q=observable.m_raw/observable.q_pos,
            positive_library_mean_abs_error=positive_library_error, curvature_weight=float(other_weight),
            deviance_excess_risks=risks, table_query_count=len(table_grid),
            coefficient_bytes=table.coefficients.nbytes, table_array_bytes=table.nbytes,
            table_megabytes=table.nbytes/1e6, table_build_seconds=build_seconds,
            kernel_error_budget=table.kernel_error,
            max_tile_rounding_envelope=table.max_rounding_envelope,
            max_table_vs_enumeration_error=max(discrete_table_errors),
            max_tile_derivative_jump=smoothness,
            table_max_abs_error=max(row["max_abs_error"] for row in table_grid),
            table_max_error_radius=max(max(row["radii"]) for row in table_grid), table_grid=table_grid,
        )


if __name__ == "__main__":
    unittest.main()

