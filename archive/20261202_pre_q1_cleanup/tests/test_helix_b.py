"""HELIX-B finite-amplitude, capture and coarse-only interface tests."""
import inspect
import json
import py_compile
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts/15_train_helix_b_showdown.py"
sys.path.insert(0, str(ROOT / "src"))

from virtualst.models.helix_b import (
    CaptureIntegral, CoarseRidgeBaseline, ExactDoubleContrastStateField, OrthogonalPrototypeResidualDecoder,
    PhysicalSubSpotFieldV2, ProjectiveInvariantStateModel, coarse_targets, fit_amplitude, fixed_groups,
    projective_basis, projected_spectrum_numpy, reallocate_amplitude, torch,
)


def contrast_fixture(seed=401):
    rng = np.random.default_rng(seed)
    ctrl, stim = rng.uniform(.02, 1, (2, 4, 48))
    ctrl /= ctrl.sum(1, keepdims=True)
    stim /= stim.sum(1, keepdims=True)
    target = 1
    shifts = stim - ctrl
    matrix = np.vstack((ctrl, np.delete(shifts, target, axis=0), shifts[target]))
    rhs = np.zeros((len(matrix), 2))
    rhs[-1, 0] = rhs[target, 1] = 1
    c, d = np.linalg.lstsq(matrix, rhs, rcond=None)[0].T
    return rng, ctrl, stim, c, d, target


def projective_fixture():
    rng = np.random.default_rng(301)
    profiles = rng.lognormal(0, .7, (7, 4, 2, 96))
    profiles /= profiles.sum(-1, keepdims=True)
    target = 1
    anchors = profiles.mean(axis=0)
    basis, contrasts = projective_basis(profiles, target, anchors)
    nuisance = np.delete(profiles, target, axis=1).reshape(-1, profiles.shape[-1])
    return rng, profiles, anchors, target, nuisance, basis, contrasts


class MathematicalInvariants(unittest.TestCase):
    def test_finite_residuals_keep_three_contrasts_and_strict_positivity(self):
        rng, ctrl, stim, c, d, _ = contrast_fixture()
        z = rng.random((48, len(ctrl), 1))
        base = ctrl + z * (stim - ctrl)
        k = np.column_stack((np.ones(len(c)), c, d))
        for magnitude in (0, 1, 100, 1e20, 1e100):
            with self.subTest(magnitude=magnitude):
                mu = projected_spectrum_numpy(base, magnitude * rng.normal(size=base.shape), k)
                self.assertTrue(np.all(mu > 0))
                self.assertLess(np.abs(mu @ k - base @ k).max(), 1e-12)
        k[:, -1] = 2 * k[:, 1]
        mu = projected_spectrum_numpy(base, rng.normal(0, 100, base.shape), k)
        self.assertLess(np.abs(mu @ k - base @ k).max(), 1e-12)

    def test_arbitrary_abundance_perturbation_preserves_constant_state(self):
        rng, ctrl, stim, c, d, target = contrast_fixture()
        state = rng.random((4, 80, 4, 1))
        expected = np.array([.01, .35, .8, .99])
        state[:, :, target, 0] = expected[:, None]
        base = ctrl + state * (stim - ctrl)
        k = np.column_stack((np.ones(len(c)), c, d))
        mu = projected_spectrum_numpy(base, rng.normal(0, 100, base.shape), k)
        area, intensity = rng.uniform(.05, 5, (2, 4, 80))
        estimates = []
        for target_range in ((.04, .07), (.20, .90), (.94, .99)):
            share = rng.dirichlet([.5, .5, .5], (4, 80))
            target_share = rng.uniform(*target_range, size=(4, 80))
            share = np.insert(share * (1 - target_share[..., None]), target, target_share, axis=-1)
            rates = np.einsum("ru,rut,rutg->rug", intensity, share, mu)
            region = np.einsum("ru,rug->rg", area, rates)
            estimates.append((region @ c) / (region @ d))
            self.assertLess(np.abs(estimates[-1] - expected).max(), 1e-12)
        self.assertLess(np.ptp(estimates, axis=0).max(), 1e-12)

    def test_sparse_capture_additivity_and_conditioning(self):
        rng = np.random.default_rng(81)
        widths = rng.uniform(.1, 1, 196)
        integral = CaptureIntegral.tiled(12, widths / widths.sum())
        groups = np.arange(12).reshape(3, 4)
        rates = rng.uniform(0, 200, (integral.n_sites, 31))
        native = integral(rates)
        combined = integral(rates, groups)
        self.assertLess(np.abs(combined - native[groups].sum(1)).max(), 1e-6)
        self.assertLess(np.abs(combined.sum(0) - native.sum(0)).max(), 1e-6)
        self.assertLess(np.abs(combined.sum(0) - widths @ rates.reshape(12, 196, -1).sum(0) /
                               widths.sum()).max(), 1e-6)
        for membership, shape in ((None, native.shape), (groups, combined.shape)):
            observed = rng.integers(0, 500, size=shape)
            observed[:, 0] = 0
            projected = integral.condition_on_counts(rates, observed, membership)
            self.assertLess(np.abs(integral(projected, membership) - observed).max(), 1e-10)
            self.assertTrue(np.all(projected[:, 0] == 0))
        overlap = CaptureIntegral(2, 3, np.array([0, 0, 1, 1]), np.array([0, 1, 1, 2]), np.ones(4))
        self.assertRaisesRegex(ValueError, "disjoint", overlap.condition_on_counts, rates[:3], native[:2])
        merged = np.array([[0, 1]])
        conditioned = overlap.condition_on_counts(rates[:3], native[:1], merged)
        np.testing.assert_allclose(overlap(conditioned, merged), native[:1], rtol=1e-14)

    def test_fixed_square_and_visium_complete_groups(self):
        squares = np.array([(r, c) for r in range(-2, 6) for c in range(6) if (r, c) != (1, 1)])
        groups = fixed_groups(squares)
        self.assertEqual(groups.shape, (11, 4))
        self.assertEqual(np.unique(groups).size, groups.size)
        for coords in squares[groups]:
            self.assertEqual(set(map(tuple, coords - coords[0])), {(0, 0), (0, 1), (1, 0), (1, 1)})
        order = np.random.default_rng(17).permutation(len(squares))
        np.testing.assert_array_equal(squares[order][fixed_groups(squares[order])], squares[groups])
        hex_grid = np.array([(r, c) for r in range(30) for c in range(r % 2, 60, 2)])
        clusters = fixed_groups(hex_grid, hexagonal=True)
        self.assertGreater(len(clusters), 100)
        self.assertEqual(np.unique(clusters).size, clusters.size)
        dxy = hex_grid[clusters] - hex_grid[clusters[:, :1]]
        np.testing.assert_array_equal(3 * dxy[:, 1:, 0] ** 2 + dxy[:, 1:, 1] ** 2,
                                      np.full((len(clusters), 6), 4))

    def test_uniform_split_native_units_include_uncovered_spots(self):
        from types import SimpleNamespace

        model = object.__new__(CoarseRidgeBaseline)
        model.model = SimpleNamespace(predict=lambda x: (8 * x) + 4)
        model.center, model.scale = 0, 1
        model.uniform, model.group_size = True, 4
        morph = np.arange(5, dtype=np.float64)[:, None]
        groups = np.array([[0, 1, 2, 3]])
        native = model.predict(morph, groups)
        np.testing.assert_array_equal(native[:, 0], [4., 4., 4., 4., 9.])

    def test_maximal_basis_and_two_identifiable_target_endpoints(self):
        _, _, anchors, target, nuisance, basis, contrasts = projective_fixture()
        self.assertEqual(basis.shape, (96, 32))
        np.testing.assert_allclose(basis.T @ basis, np.eye(32), atol=1e-12, rtol=0)
        self.assertLess(np.abs(nuisance @ basis).max(), 1e-12)
        self.assertLess(np.abs(nuisance @ contrasts).max(), 1e-12)
        np.testing.assert_allclose(anchors[target] @ contrasts, [[0, 1], [1, 1]], atol=1e-12, rtol=0)

    def test_calibration_learns_coarse_amplitude_and_conserves_area_weighted_mass(self):
        rng = np.random.default_rng(15)
        mean = rng.lognormal(0, 1.1, (21, 4, 6))
        area = rng.uniform(.1, 2, mean.shape[:2])
        mean[..., -1] = 0
        tau_true = .317
        allocation = area[..., None] * (mean / area[..., None]) ** tau_true
        allocation = np.divide(allocation, allocation.sum(1, keepdims=True), out=np.zeros_like(allocation),
                               where=allocation.sum(1, keepdims=True) > 0)
        measured = mean.sum(1, keepdims=True) * allocation
        tau, loss = fit_amplitude(mean, area, measured)
        self.assertAlmostEqual(tau, tau_true, places=6)
        self.assertLess(loss, 1e-14)
        for exponent in (0., tau, 1.):
            calibrated = reallocate_amplitude(mean, area, exponent)
            np.testing.assert_allclose(calibrated.sum(1), mean.sum(1), rtol=0, atol=1e-12)
            self.assertTrue(np.all(calibrated >= 0))
        np.testing.assert_array_equal(reallocate_amplitude(mean, area, 1.), mean)
        at_zero = reallocate_amplitude(mean, area, 0.) / area[..., None]
        self.assertLess(np.ptp(at_zero, axis=1).max(), 1e-12)


class PipelineContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = runpy.run_path(str(CLI))

    def scene(self):
        grid = np.array([(r, c) for r in range(4) for c in range(4)])
        rng = np.random.default_rng(11)
        return self.cli["Histology"]("fixture", "held", grid[:, ::-1].astype(float), grid,
                                     rng.normal(size=(16, 196, 64)).astype(np.float16), 1)

    def test_super_coarse_blocks_use_only_complete_observed_groups(self):
        he = self.scene()
        parents = self.cli["super_coarse_groups"](he, he.groups)
        np.testing.assert_array_equal(parents, [[0, 1, 2, 3]])
        no_parent = self.cli["super_coarse_groups"](he, he.groups[1:])
        self.assertEqual(len(no_parent), 0)
        from types import SimpleNamespace

        grid = np.array([(r, c) for r in range(24) for c in range(r % 2, 48, 2)])
        hexagonal = SimpleNamespace(grid=grid, hexagonal=True)
        groups = fixed_groups(grid, hexagonal=True)
        parents = self.cli["super_coarse_groups"](hexagonal, groups)
        self.assertGreater(len(parents), 10)
        self.assertEqual(np.unique(parents).size, parents.size)
        delta = grid[groups[parents[:, 0], 0]] - grid[groups[parents[:, 1], 0]]
        np.testing.assert_array_equal(3 * delta[:, 0] ** 2 + delta[:, 1] ** 2, 28)

    def test_e6_training_regions_share_endpoints_across_the_paired_conditions(self):
        rng, profiles, _, target, _, _, _ = projective_fixture()
        x, pi, z = self.cli["paired_regions"](profiles[:, None], target, rng)
        self.assertEqual(x.shape, (24, 4, 8, 96))
        np.testing.assert_allclose(x.sum(-1), 1., atol=1e-12, rtol=0)
        np.testing.assert_array_equal(pi[:, ::2], pi[:, 1::2])
        np.testing.assert_array_equal(z[:, :2], z[:, 2:])
        delta_lo = (x[:, 1] - x[:, 0]) / pi[:, 0, None, None]
        delta_hi = (x[:, 3] - x[:, 2]) / pi[:, 2, None, None]
        np.testing.assert_allclose(delta_lo, delta_hi, atol=1e-12, rtol=0)

    def test_training_api_sees_identical_coarse_counts_under_within_group_swaps(self):
        he = self.scene()
        y = np.arange(16 * 5, dtype=np.int64).reshape(16, -1)
        rearranged = y.copy()
        rearranged[he.groups] = rearranged[he.groups[:, ::-1]]
        self.assertFalse(np.array_equal(y, rearranged))
        src = self.cli["SpatialSource"]
        genes = tuple("abcde")
        first, = self.cli["training_labels"]([src(he, genes, lambda: y, {})], genes)
        second, = self.cli["training_labels"]([src(he, genes, lambda: rearranged, {})], genes)
        np.testing.assert_array_equal(first.counts, second.counts)
        self.assertEqual(first.counts.shape, (4, 5))
        self.assertFalse(hasattr(first.he, "counts"))
        self.assertRaises(ValueError, coarse_targets, y, np.array([[0, 1, 4, 5], [4, 5, 8, 9]]))
        self.assertRaises(ValueError, coarse_targets, y.astype(float), he.groups)

    def test_held_counts_are_opened_after_every_he_prediction(self):
        from types import SimpleNamespace

        he = self.scene()
        train_he = he.subset(np.arange(len(he.xy)), "train")
        y = np.arange(16 * 5, dtype=np.int64).reshape(16, -1)
        genes = tuple("abcde")
        events = []

        def seal():
            events.append("open")
            self.assertEqual(events, ["first", "second", "open"])
            return y

        src = self.cli["SpatialSource"]
        train = src(train_he, genes, lambda: y, {})
        held = src(he, genes, seal, {})

        def fit(rows, *_):
            self.assertEqual(rows[0].counts.shape, (4, len(genes)))
            self.assertFalse(hasattr(rows[0].he, "counts"))
            return {"first": "first", "second": "second"}, np.eye(len(genes)), {}

        def predict(model, query, *_):
            self.assertIs(query, he)
            self.assertFalse(hasattr(query, "counts"))
            events.append(model)
            return np.ones(y.shape), 0.

        fold = self.cli["spatial_fold"]
        with patch.dict(fold.__globals__, panel_fit=lambda *_: genes, fit_spatial=fit, predict_spatial=predict):
            result = fold([train], [held], genes, {}, SimpleNamespace(batch_groups=2), "cpu", "contract")
        self.assertEqual(events, ["first", "second", "open"])
        self.assertEqual(result["held"][0]["models"]["first"]["paired_spots"], 16)
        fields = tuple(inspect.signature(self.cli["predict_spatial"]).parameters)
        self.assertEqual(fields, ("model", "he", "batch_size", "device"))

    def test_py_compile_and_data_dry_run(self):
        work = ROOT / "work/tmp"
        work.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            for i, path in enumerate((CLI, Path(__file__), ROOT / "src/virtualst/models/helix_b.py")):
                py_compile.compile(str(path), cfile=str(Path(tmp) / f"{i}.pyc"), doraise=True)
        if not (ROOT / "data/derived/stnet_kaiko_patch_moments.npz").is_file():
            self.skipTest("The manifest-backed local STNet token data are required for --dry-run")
        result = subprocess.run([sys.executable, "-B", str(CLI), "--dry-run"], cwd=ROOT,
                                capture_output=True, text=True, check=True, timeout=90)
        receipt = json.loads(result.stdout)
        self.assertEqual(receipt["status"], "dry_run_passed")
        self.assertEqual(len(receipt["HER2ST"]), 4)
        self.assertGreater(receipt["coarse_groups"], 0)
        self.assertEqual(receipt["morphology_shape"][-1], 64)
        self.assertGreater(receipt["morphology_pca_sampled_tokens"], 64)

    def test_v1_output_prefix_is_protected(self):
        result = subprocess.run([sys.executable, "-B", str(CLI), "--dry-run",
                                 "--out-prefix", "results/helix_b_showdown.json"], cwd=ROOT,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("would overwrite the HELIX-B v1 results", result.stderr)


@unittest.skipIf(torch is None, "PyTorch unavailable in this interpreter")
class TorchContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_exact_projection_float64_and_backpropagation(self):
        rng, ctrl, stim, c, d, _ = contrast_fixture()
        torch.manual_seed(81)
        model = ExactDoubleContrastStateField(8, ctrl, stim, c, d, amplitude=100.)
        hidden = torch.randn(23, 8, requires_grad=True)
        spectrum = model.spectrum(model.ctrl[0], torch.tensor(rng.normal(0, 100, (23, 48))))
        self.assertTrue((spectrum > 0).all())
        self.assertLess(float(((spectrum - model.ctrl[0]) @ model.constraints).abs().max()), 1e-12)
        rate, residual, state, share = model(hidden, diagnostics=True)
        self.assertLess(float(residual.detach()), 1e-12)
        self.assertTrue((rate > 0).all())
        self.assertTrue(((state > 0) & (state < 1)).all())
        torch.testing.assert_close(share.sum(-1), torch.ones(23, dtype=torch.float64))
        (rate.square().sum()).backward()
        self.assertTrue(torch.isfinite(hidden.grad).all() and hidden.grad.abs().max() > 0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_orthogonal_prototype_residual_and_finite_gradients(self):
        rng = np.random.default_rng(17)
        decoded = OrthogonalPrototypeResidualDecoder(128, rng.lognormal(0, 1., (8, 48)))
        h = torch.randn(23, 128, requires_grad=True)
        spectrum, base = decoded.spectrum(h, audit=True)
        self.assertEqual(decoded.alpha_r.item(), 0.)
        torch.testing.assert_close(spectrum, base, atol=0, rtol=0)
        direction = torch.linspace(-1, 1, spectrum.shape[-1], dtype=spectrum.dtype)
        opening_gradient, = torch.autograd.grad((spectrum * direction).sum(), decoded.alpha_r)
        self.assertTrue(torch.isfinite(opening_gradient) and opening_gradient != 0)
        with torch.no_grad():
            decoded.alpha_r.fill_(4.)
        spectrum, base = decoded.eval().spectrum(h)
        self.assertEqual(spectrum.dtype, torch.float64)
        constraints = torch.cat((torch.ones_like(decoded.spectra[:1]).T, decoded.spectra.T), dim=1)
        self.assertTrue((spectrum > 0).all())
        self.assertGreater(float((spectrum - base).abs().max().detach()), 1e-4)
        self.assertLess(float((spectrum.sum(-1) - 1).abs().max().detach()), 1e-12)
        self.assertLess(float(((spectrum - base) @ constraints).abs().max().detach()), 1e-12)
        decoded.train()
        rates = decoded(h)
        self.assertEqual(rates.dtype, torch.float32)
        rates.square().mean().backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in decoded.parameters()))

    def test_projective_state_and_decoder_invariance_across_abundance(self):
        rng, profiles, anchors, target, nuisance, basis, contrasts = projective_fixture()
        background = rng.dirichlet(np.ones(len(nuisance))) @ nuisance
        pi = np.linspace(.05, .95, 19)
        states = np.array([.08, .39, .81])
        endpoint = profiles[2, target]
        lineage = endpoint[0] + states[:, None] * (endpoint[1] - endpoint[0])
        mixtures = (1 - pi[None, :, None]) * background + pi[None, :, None] * lineage[:, None, :]
        x = torch.from_numpy(mixtures.reshape(-1, mixtures.shape[-1]))
        for scale in (1., 1e-8):
            model = ProjectiveInvariantStateModel(basis, *anchors.transpose(1, 0, 2),
                                                  *(scale * contrasts).T, target)
            with torch.inference_mode():
                features = model.state_features(x).reshape(len(states), len(pi), -1).numpy()
                rate, state, share, residual = model(x, diagnostics=True)
            state_out = state[:, target].reshape(len(states), len(pi)).numpy()
            self.assertLess(np.ptp(features, axis=1).max(), 1e-12)
            self.assertLess(np.ptp(state_out, axis=1).max(), 1e-12)
            self.assertLess(float(residual), 1e-12)
            self.assertTrue((rate > 0).all())
            self.assertLess(float((rate.sum(-1) - 1).abs().max()), 1e-12)
            c, d = model.field.constraints[:, 1:].unbind(dim=1)
            torch.testing.assert_close((rate @ c) / (rate @ d), state[:, target], atol=1e-12, rtol=0)
            self.assertEqual(share.shape, state.shape)

    def test_calibration_adapter_has_no_native_label_access(self):
        cli = runpy.run_path(str(CLI))
        contract = PipelineContracts()
        contract.cli = cli
        fixture = contract.scene()

        class CoarseOnlyHistology(type(fixture)):
            @property
            def counts(self):
                raise AssertionError("Calibration accessed native labels")

        he = CoarseOnlyHistology(fixture.name, fixture.patient, fixture.xy, fixture.grid, fixture.tokens, fixture.crop)
        counts = np.arange(1, 13).reshape(4, 3).astype(np.int64)
        row = cli["CoarseSlide"](he, he.groups, counts)
        model = PhysicalSubSpotFieldV2(64, 3).eval()
        model.log_phi = torch.nn.Parameter(torch.zeros(3))
        device = torch.device("cpu")
        calibration = cli["calibrate_spatial"](model, [row], 2, device)
        self.assertEqual(calibration["parents"], 1)
        self.assertTrue(0 <= calibration["tau"] <= 1)
        native, _ = cli["predict_spatial"](model, he, 2, device)
        calibrated, error = cli["calibrate_prediction"](native, he, calibration["tau"])
        self.assertLess(error, 1e-14)
        np.testing.assert_allclose(native[he.groups].sum(1), calibrated[he.groups].sum(1), rtol=0, atol=1e-12)

    def test_one_hop_tile_invariance_and_capture(self):
        mod = runpy.run_path(str(CLI))
        grid = np.array([(i, j) for i in range(6) for j in range(6)])
        rng = np.random.default_rng(16)
        he = mod["Histology"]("fixture", "test", grid[:, ::-1].astype(float), grid,
                              rng.normal(size=(36, 196, 64)).astype(np.float16), 1.)
        decoder = OrthogonalPrototypeResidualDecoder(128, rng.uniform(.1, 1., (8, 12)))
        with torch.no_grad():
            decoder.alpha_r.fill_(.5)
        model = PhysicalSubSpotFieldV2(64, 12, decoder=decoder).eval()
        model.log_phi = torch.nn.Parameter(torch.zeros(12))
        center, whitening, _ = mod["fit_morphology_pca"]([he], 42)
        model.register_buffer("token_center", torch.from_numpy(center))
        model.register_buffer("token_whitening", torch.from_numpy(whitening))
        one = he.groups[:1]
        expected_spots = set(one.ravel()).union(*(he.adjacent[i] for i in one.ravel()))
        self.assertEqual(len(he.tile(one, True)[0]), len(expected_spots) * 196)
        device = torch.device("cpu")
        with torch.inference_mode():
            fine, mass = mod["predict_spatial"](model, he, 2, device)
            broad, _ = mod["predict_spatial"](model, he, 8, device)
        np.testing.assert_allclose(fine, broad, atol=1e-6, rtol=0)
        self.assertLess(mass, 1e-6)


if __name__ == "__main__":
    unittest.main()
