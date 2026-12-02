"""HELIX-A invariants plus a manifest-backed preflight through the CLI."""
import importlib.util
import inspect
import json
from pathlib import Path
import py_compile
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/14_train_helix_a_showdown.py"
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("helix_a_showdown", SCRIPT)
showdown = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = showdown
spec.loader.exec_module(showdown)

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from virtualst.models import helix_a as models


def numpy_givens(angles):
    rotation = np.zeros((*angles.shape[:-1], 8, 8))
    for k, theta in enumerate(np.moveaxis(angles, -1, 0)):
        i = 2 * k
        rotation[..., i, i] = rotation[..., i + 1, i + 1] = np.cos(theta)
        rotation[..., i, i + 1] = -np.sin(theta)
        rotation[..., i + 1, i] = np.sin(theta)
    return rotation


def dense_incidence(i, j, gain, left, right, nodes):
    incidence = np.zeros((len(i) * 8, nodes * 8))
    for edge, (a, b) in enumerate(zip(i, j)):
        rows = slice(edge * 8, (edge + 1) * 8)
        incidence[rows, a * 8:(a + 1) * 8] = np.sqrt(gain[edge]) * left[edge]
        incidence[rows, b * 8:(b + 1) * 8] = -np.sqrt(gain[edge]) * right[edge]
    return incidence


class NumpyInvariants(unittest.TestCase):
    def test_givens_and_incidence_bound(self):
        rng = np.random.default_rng(22)
        i = np.array([0, 0, 1, 2])
        j = np.array([1, 2, 3, 3])
        a, b = numpy_givens(rng.normal(size=(2, len(i), 4)))
        np.testing.assert_allclose(a.transpose(0, 2, 1) @ a, np.broadcast_to(np.eye(8), a.shape), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(a), 1, atol=1e-12)
        incidence = dense_incidence(i, j, rng.uniform(size=len(i)), a, b, 4)
        spectrum = np.linalg.eigvalsh(incidence.T @ incidence)
        degree = np.bincount(np.r_[i, j]).max()
        self.assertGreaterEqual(spectrum.min(), -1e-12)
        self.assertLessEqual(spectrum.max(), 2 * degree)
        self.assertLessEqual(np.max(np.abs(1 - spectrum / (2 * degree + 1))), 1 + 1e-12)

    def test_physical_gap_and_facing_strips(self):
        xy = np.array([[0., 0.], [1., 0.], [2., 0.], [8., 0.], [9., 0.]])
        grid = np.tile(np.arange(14), 14)
        tokens = np.broadcast_to(grid[None, :, None], (len(xy), 196, 64))
        geometry = showdown.tissue_geometry(tokens, xy)
        self.assertEqual(geometry.left.shape[1:], (4, 64))
        self.assertTrue(np.all(geometry.edges[:, geometry.edges[0] <= 2] <= 2))
        index = np.flatnonzero((geometry.edges[0] == 0) & (geometry.edges[1] == 1))[0]
        np.testing.assert_allclose(geometry.left[index], 12.5, atol=2e-6)
        np.testing.assert_allclose(geometry.right[index], .5, atol=1e-7)
        np.testing.assert_allclose(geometry.mmd, 0, atol=1e-10)
        isolated = showdown.tissue_geometry(tokens[:1], xy[:1])
        self.assertEqual(isolated.max_degree, 0)
        self.assertEqual(isolated.edges.shape, (2, 0))

    def test_fission_cross_covariance_and_seen_exposure(self):
        rng = np.random.default_rng(33)
        intensity = rng.lognormal(2, .5, (50_000, 4))
        intensity[:, 1] += 2 * intensity[:, 0]
        observed = rng.poisson(intensity)
        left, right, a, b = showdown.fission_targets(observed, 2, 40, np.random.default_rng(19))
        np.testing.assert_allclose(showdown.cross_covariance(left, right) / .16,
                                   np.cov(intensity.T), atol=1.3)
        modified = observed.copy()
        modified[:, 2:] += 500
        _, _, a2, b2 = showdown.fission_targets(modified, 2, 40, np.random.default_rng(19))
        np.testing.assert_array_equal(a[:, :2], a2[:, :2])
        np.testing.assert_array_equal(b[:, :2], b2[:, :2])
        assay, _ = showdown.prepare_assay(observed, np.ones(4, bool), np.arange(len(a)), 40, 19, seen_count=2)
        assay2, _ = showdown.prepare_assay(modified, np.ones(4, bool), np.arange(len(a)), 40, 19, seen_count=2)
        np.testing.assert_array_equal(assay.log_cpm[:, :2], assay2.log_cpm[:, :2])
        self.assertTrue(all(np.isfinite(z).all() for z in (a, b, a2, b2)))

    def test_gene_episodes_mask_rows_and_cross_covariance_columns(self):
        panel = [f"ENSG{i:011d}" for i in range(250)]
        coverage = {g: i % 2 == 0 for i, g in enumerate(panel)}
        seen, unseen = showdown.split_genes(panel, coverage)
        self.assertEqual((len(seen), len(unseen)), (200, 50))
        self.assertEqual(sum(coverage[g] for g in unseen), 25)
        self.assertEqual(showdown.split_genes(panel, coverage), (seen, unseen))
        self.assertFalse(set(seen) & set(unseen))
        rng = np.random.default_rng(11)
        x = rng.standard_normal((300, 200))
        cov = np.cov(x.T)
        public = rng.standard_normal((250, 49))
        support = np.sort(rng.choice(200, 160, replace=False))
        withheld = np.setdiff1d(np.arange(250), support)
        prior = showdown.fold_st_prior(cov, public, support)
        np.testing.assert_array_equal(prior[withheld], 0.)
        changed = cov.copy()
        query = withheld[withheld < 200]
        changed[query, :] += 1e5
        changed[:, query] -= 1e5
        np.testing.assert_array_equal(showdown.fold_st_prior(changed, public, support), prior)

    def test_beta_calibration_on_paired_edges(self):
        p = np.arange(4., dtype=float)[:, None] ** 2
        edges = np.array([[0, 1, 2], [1, 2, 3]])
        scores = showdown.edge_scores(p, .5 * p + 2, 1.5 * p - 3, edges)
        self.assertEqual(scores["E2_beta_cal"], 1.)
        self.assertTrue(np.isnan(showdown.edge_scores(p, p, p, edges[:, :1])["E2_beta_cal"]))

    def test_patient_pairing_and_endpoint_direction(self):
        full = showdown.FULL
        rows = [
            {"arm": full, "patient": "A", "metrics": {"E1_pcc": .1, "E2_edge_rmse": 1.5}},
            {"arm": full, "patient": "A", "metrics": {"E1_pcc": .5, "E2_edge_rmse": 1.5}},
            {"arm": full, "patient": "B", "metrics": {"E1_pcc": .7, "E2_edge_rmse": 1.5}},
            {"arm": "other", "patient": "A", "metrics": {"E1_pcc": .2, "E2_edge_rmse": 2.}},
            {"arm": "other", "patient": "B", "metrics": {"E1_pcc": .6, "E2_edge_rmse": 1.}},
        ]
        report = showdown.summarize(rows)
        self.assertAlmostEqual(report["patient_equal_means"][full]["E1_pcc"]["mean"], .5)
        pair = report["paired_full_vs_comparator"]["other"]
        self.assertEqual(pair["E1_pcc"]["full_win_rate"], 1)
        self.assertEqual(pair["E2_edge_rmse"]["full_win_rate"], .5)


@unittest.skipIf(torch is None, "PyTorch is unavailable in this interpreter")
class TorchInvariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(91)
        torch.set_num_threads(2)
        xy = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.], [2., 1.]])
        self.tokens = torch.randn((len(xy), 196, 64))
        geom = showdown.tissue_geometry(self.tokens.numpy(), xy)
        self.graph = models.TissueGraph(*(torch.from_numpy(x) for x in geom[:-1]), geom.max_degree)
        self.cls = torch.randn((len(xy), 768))
        self.mask = torch.tensor([False, True, False, False, False])

    def test_restrictions_sparse_laplacian_and_spectral_bound(self):
        transport = models.SheafPeronaMalikTransport(steps=3)
        nn = torch.nn
        nn.init.normal_(transport.restriction[-1].weight, std=.1)
        gate, a, b = transport.geometry(self.graph, torch.randn(16))
        r, s = models.givens_blocks(a), models.givens_blocks(b)
        identity = torch.eye(8).expand_as(r)
        self.assertLess((r.transpose(-1, -2) @ r - identity).abs().max().item(), 1e-6)
        self.assertLess((s.transpose(-1, -2) @ s - identity).abs().max().item(), 1e-6)
        self.assertTrue(torch.allclose(torch.linalg.det(r), torch.ones_like(gate), atol=1e-6))
        h = torch.randn((len(self.cls), 64))
        actual = transport.laplacian(h, self.graph.edges, gate, a, b)
        i, j = self.graph.edges.numpy()
        for k in range(8):
            args = [x[:, k].detach().numpy() for x in (gate, r, s)]
            incidence = dense_incidence(i, j, *args, len(h))
            lap = incidence.T @ incidence
            eig = np.linalg.eigvalsh(lap)
            self.assertGreaterEqual(eig[0], -1e-8)
            self.assertLessEqual(eig[-1], 2 * self.graph.max_degree + 1e-6)
            expected = (lap @ h[:, 8*k:8*(k+1)].numpy().ravel()).reshape(-1, 8)
            np.testing.assert_allclose(actual[:, 8*k:8*(k+1)].detach(), expected, atol=2e-6)

    def test_pm_stop_and_broadcast_ablation(self):
        z = torch.randn(16)
        graph = self.graph
        low = graph._replace(jump=torch.zeros_like(graph.jump))
        high = graph._replace(jump=torch.full_like(graph.jump, 2))
        model = models.SheafPeronaMalikTransport(use_orthogonal_maps=False, program_selective_gate=False)
        a, ri, rj = model.geometry(low, z)
        b, _, _ = model.geometry(high, z)
        self.assertIsNone(ri)
        self.assertIsNone(rj)
        self.assertTrue(torch.all(b < a) and torch.all(b > 0))
        torch.testing.assert_close(b, b[:, :1].expand_as(b))
        model = models.SheafPeronaMalikTransport(use_pm_gate=False)
        self.assertEqual(len(model.step_logits), 3)
        torch.testing.assert_close(model.geometry(low, z)[0], model.geometry(high, z)[0])

    def test_slide_reset_and_visible_neighborhood(self):
        adapter = models.SlideTTTFiLMAdapter().eval()
        h, target = torch.randn((len(self.cls), 64)), self.tokens.mean(1)
        context, _ = adapter.prepare_reconstruction(h, target, self.graph, self.mask)
        modified = h.clone()
        modified[self.mask] = 1e4
        new_context, _ = adapter.prepare_reconstruction(modified, target, self.graph, self.mask)
        torch.testing.assert_close(context, new_context)
        with torch.no_grad():
            snapshot = {k: v.clone() for k, v in adapter.state_dict().items()}
            _, aux = adapter.adapt(h, target, self.graph, self.mask, auxiliary=True)
            _, modified_aux = adapter.adapt(modified, target, self.graph, self.mask, auxiliary=True)
            first, _ = adapter.adapt(h, target, self.graph, self.mask)
            second, _ = adapter.adapt(-h, -target, self.graph, ~self.mask)
            replay, _ = adapter.adapt(h, target, self.graph, self.mask)
            unadapted, _ = adapter.adapt(h, target, self.graph, self.mask, enabled=False)
        self.assertFalse(torch.allclose(first, second))
        self.assertFalse(torch.allclose(first, unadapted))
        torch.testing.assert_close(aux, modified_aux, atol=0, rtol=0)
        torch.testing.assert_close(first, replay, atol=0, rtol=0)
        for k, t in adapter.state_dict().items():
            torch.testing.assert_close(t, snapshot[k])
        self.assertTrue(all(p.grad is None for p in adapter.parameters()))
        public_args = set(inspect.signature(models.HELIX_A.forward).parameters)
        self.assertEqual(public_args, {"self", "tokens", "cls", "graph", "prior", "masked",
                                       "create_graph", "z_override"})

    def test_zero_init_identity_and_residual_gradient(self):
        model = models.HELIX_A(49, n_seen=7)
        public = torch.randn(7, 49)
        graph = self.graph
        altered = graph._replace(left=-graph.left, right=-graph.right, jump=2 - graph.jump,
                                 node_jump=2 - graph.node_jump)
        edgeless = graph._replace(edges=graph.edges[:, :0], left=graph.left[:0], right=graph.right[:0],
                                  jump=graph.jump[:0], distance=graph.distance[:0], mmd=graph.mmd[:0],
                                  node_jump=torch.zeros_like(graph.node_jump), max_degree=0)
        model.eval()
        with torch.no_grad():
            h = model.encoder(self.tokens, self.cls)
            z = torch.randn(16)
            for candidate in (graph, altered, edgeless):
                base = torch.cat((h, models.neighbor_mean(h, *candidate.directed())), -1)
                torch.testing.assert_close(model.spatial_features(h, z, candidate), base, atol=0, rtol=0)
                control = torch.stack([head(features(base)) for features, _, head in model.members]).mean(0)
                torch.testing.assert_close(model.read_seen(h, z, candidate)[0].log_cpm,
                                           control, atol=0, rtol=0)
            p, _ = model(self.tokens, self.cls, graph, public, self.mask, z_override=z)
            q, _ = model(self.tokens, self.cls, altered, public, self.mask, z_override=-z)
            torch.testing.assert_close(p.log_cpm, q.log_cpm, atol=0, rtol=0)
        model.train()
        optimizer = torch.optim.SGD(model.parameters(), lr=.05)
        target = torch.randn_like(p.log_cpm)
        p, aux = model(self.tokens, self.cls, graph, public, self.mask)
        (models.cgl_loss(p.log_cpm, target) + .1 * aux).backward()
        params = [model.sheaf_residual[-1].weight, model.sheaf_residual[-1].bias]
        for _, modulation, _ in model.members:
            weight = modulation.modulation.weight.grad
            self.assertTrue(torch.isfinite(weight).all())
            self.assertEqual(weight[:128].count_nonzero().item(), 0)
            self.assertGreater(weight[128:].count_nonzero().item(), 0)
        for param in params:
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.count_nonzero().item(), 0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        p, aux = model(self.tokens, self.cls, graph, public, self.mask)
        (models.cgl_loss(p.log_cpm, target) + .1 * aux).backward()
        for param in (model.transport.restriction[-1].weight, model.global_attention.in_proj_weight,
                      model.members[0][1].ttt_mlp.weight, model.sheaf_scale):
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.count_nonzero().item(), 0)

    def test_open_and_native_gradient_isolation(self):
        model = models.HELIX_A(49)
        public = torch.randn(250, 49)
        query, support = torch.randperm(200).split((40, 160))
        target = torch.randn(len(self.cls), 200)
        h, z, _ = model.slide_state(self.tokens, self.cls, self.graph, self.mask)
        seen, program = model.read_seen(h, z, self.graph)
        weights = model.seen_weights()
        weights.retain_grad()
        program.retain_grad()
        bridge_weights = model.open_transfer.episode(public[:200], weights, query, support)
        episode_loss = showdown.open_episode_loss(model, program, bridge_weights, target[:, query],
                                                   weights[query], models, torch)
        episode_loss.backward()
        self.assertIsNone(weights.grad)
        self.assertIsNone(program.grad)
        for name, param in model.named_parameters():
            if name.startswith("open_transfer."):
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(param.grad.count_nonzero().item(), 0, name)
            else:
                self.assertIsNone(param.grad, name)
        model.zero_grad(set_to_none=True)
        models.nb_loss(seen.native, seen.dispersion, torch.ones_like(seen.native)).backward()
        for name, param in model.named_parameters():
            if name.startswith("native_head.") or name == "phi":
                self.assertGreater(param.grad.count_nonzero().item(), 0, name)
            else:
                self.assertIsNone(param.grad, name)
        model.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            reference, _ = model(self.tokens, self.cls, self.graph, public, self.mask)
        model.open_transfer = models.OpenGeneTransfer(49, weights.shape[1], mode="krr")
        self.assertEqual(sum(p.numel() for p in model.open_transfer.parameters()), 0)
        krr, _ = model(self.tokens, self.cls, self.graph, public, self.mask)
        torch.testing.assert_close(krr.log_cpm[:, :200], reference.log_cpm[:, :200], atol=0, rtol=0)
        krr.log_cpm[:, 200:].square().mean().backward()
        for name, param in model.named_parameters():
            self.assertTrue(param.grad is None or param.grad.count_nonzero().item() == 0, name)

    def test_analytical_loo_krr_matches_explicit_refits(self):
        transfer = models.OpenGeneTransfer(5, 9, mode="krr")
        prior = torch.randn(12, 5, requires_grad=True)
        weights = torch.randn(9, 9, requires_grad=True)
        support = torch.arange(8)
        query = torch.tensor([8])
        fit = transfer.fit_krr(prior[support], weights[support])
        e = torch.nn.functional.normalize(prior[support].detach().double(), dim=-1)
        kernel = transfer.kernel(e, e)
        explicit = []
        for ridge in transfer.RIDGES:
            residual = []
            for i in support:
                keep = support[support != i]
                system = kernel[keep][:, keep] + ridge * torch.eye(len(keep), dtype=torch.float64)
                dual = torch.linalg.solve(system, weights.detach()[keep].double())
                residual.append(weights.detach()[i] - kernel[i, keep] @ dual)
            explicit.append(torch.stack(residual).square().mean())
        explicit = torch.stack(explicit)
        torch.testing.assert_close(fit.loo_mse, explicit, atol=1e-11, rtol=1e-9)
        self.assertEqual(fit.ridge.item(), transfer.RIDGES[int(explicit.argmin())])
        actual = transfer.predict_krr(prior[9:], fit)
        expect = transfer.kernel(torch.nn.functional.normalize(prior[9:].detach().double(), dim=-1), e)
        torch.testing.assert_close(actual, (expect @ fit.dual).float())
        self.assertEqual(actual.shape, (3, 9))
        self.assertTrue(torch.isfinite(actual).all())
        self.assertFalse(actual.requires_grad)
        torch.testing.assert_close(transfer.predict_krr(prior[10:11], fit), actual[1:2])
        torch.testing.assert_close(transfer(prior[9:], prior[support.flip(0)], weights[support.flip(0)]), actual)
        episode = transfer.episode(prior[:9], weights, query, support)
        altered = weights.detach().clone()
        altered[query] = 1e6
        torch.testing.assert_close(transfer.episode(prior[:9], altered, query, support), episode, atol=0, rtol=0)
        altered_prior = prior.detach().clone()
        altered_prior[9:] = 1e6
        new_fit = transfer.fit_krr(altered_prior[support], weights[support])
        for first, second in zip(fit, new_fit):
            torch.testing.assert_close(first, second, atol=0, rtol=0)

    def test_trainable_parameter_budget(self):
        # Test the widest accepted public prior and the additional TIGEM ST channels.
        public_dim = 49 + len(showdown.PREFIXES) + 1 + 1000
        nn_arms = (models.HELIX_A(public_dim), models.MIST_Style_Transformer(showdown.SEEN),
                   models.TIGEM_Style_GAT_GeneFiLM(public_dim + 17),
                   models.DeepSpot_Style_SubSpot(showdown.SEEN))
        for arm in nn_arms:
            with self.subTest(arm=type(arm).__name__):
                self.assertLess(sum(p.numel() for p in arm.parameters() if p.requires_grad), 600_000)
        helix = nn_arms[0]
        hyper = models.OpenGeneTransfer(public_dim, 2 * helix.program_dim + 1, mode="hyper")
        self.assertLess(sum(p.numel() for p in (*helix.parameters(), *hyper.parameters())), 600_000)
        for constructor in (models.CGL_Linear, models.StrongDecoupledRidge, models.Semantic_kNN_Impute):
            self.assertNotIsInstance(constructor(), torch.nn.Module)

    def test_structural_loss_reaches_all_seen_genes(self):
        p = torch.randn((len(self.cls), showdown.SEEN), requires_grad=True)
        a, b = torch.randn_like(p), torch.randn_like(p)
        corr = torch.eye(showdown.SEEN)
        valid = torch.ones(showdown.SEEN, dtype=torch.bool)
        axes = torch.eye(showdown.SEEN)[:, :8]
        active = torch.ones(8, dtype=torch.bool)
        loss = showdown.structural_loss(p, a, b, corr, valid, self.graph,
                                        np.random.default_rng(4), torch, axes, active)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertTrue(torch.all(p.grad.abs().sum(0) > 0))

    def test_fission_program_and_mantel_formulas(self):
        signal = torch.tensor([[-1., 1.], [0., 0.], [1., -1.]])
        p = (3 * signal + 5).requires_grad_()
        a, b = signal, 2 * signal
        actual = showdown.fission_program_loss(p, a, b, torch.eye(2), torch.tensor([True, False]))
        torch.testing.assert_close(actual, torch.tensor(1.))
        actual.backward()
        self.assertGreater(p.grad[:, 0].abs().sum().item(), 0)
        self.assertEqual(p.grad[:, 1].abs().sum().item(), 0)
        mask = torch.ones(3, 3, dtype=torch.bool).triu(1)
        target = torch.tensor([[1., -.1, .4], [0., 1., .2], [0., 0., 1.]])
        predicted = target * 2 + 3
        torch.testing.assert_close(showdown.fission_mantel_loss(predicted, target, mask, torch),
                                   torch.tensor(0.), atol=1e-7, rtol=0)
        anticorrelated = showdown.fission_mantel_loss(-predicted, target, mask, torch)
        torch.testing.assert_close(anticorrelated, torch.tensor(2.))
        torch.testing.assert_close(showdown.fission_mantel_loss(predicted, target, mask & False, torch),
                                   torch.tensor(0.))

    def test_integration_and_second_order_gradient(self):
        prior = torch.randn(9, 49)
        for second_order in (False, True):
            for heads in (1, 3):
                helix = models.HELIX_A(49, n_seen=7, n_heads=heads)
                out, aux = helix(self.tokens, self.cls, self.graph, prior, self.mask,
                                 create_graph=second_order)
                self.assertEqual(out.log_cpm.shape, (len(self.cls), len(prior)))
                self.assertEqual(out.native.shape, (len(self.cls), 7))
                self.assertEqual(out.dispersion.shape, (7,))
                self.assertTrue(torch.all(out.native > 0) and torch.all(out.dispersion > 0))
                h, z, _ = helix.slide_state(self.tokens, self.cls, self.graph, self.mask,
                                             create_graph=second_order)
                seen, program = helix.read_seen(h, z, self.graph)
                self.assertEqual(program.shape, (len(self.cls), heads * 64))
                torch.testing.assert_close(out.log_cpm[:, :7], seen.log_cpm, atol=0, rtol=0)
                torch.testing.assert_close(seen.log_cpm, helix.decode_open(program, helix.seen_weights()))
                (out.log_cpm[:, :7].square().mean() + aux).backward()
                for p in (helix.adapter.reconstruction[-1].weight, helix.adapter.code.weight,
                          helix.encoder.embed[0].weight, helix.encoder.cls.weight):
                    self.assertGreater(p.grad.abs().sum().item(), 0)
                    self.assertTrue(torch.isfinite(p.grad).all())
        for baseline in (models.MIST_Style_Transformer(9), models.DeepSpot_Style_SubSpot(9)):
            pred = baseline(self.tokens, self.cls, self.graph)
            self.assertEqual(pred.shape, (len(self.cls), len(prior)))
            pred.square().mean().backward()
        tigem = models.TIGEM_Style_GAT_GeneFiLM(49)
        pred, kl = tigem(self.tokens, self.cls, self.graph, prior)
        self.assertEqual(pred.shape, (len(self.cls), len(prior)))
        self.assertGreaterEqual(kl.item(), 0)
        (pred.square().mean() + kl).backward()


    def test_showdown_fit_schedule_and_exact_seen_ablations(self):
        torch.manual_seed(73)
        public = torch.randn(250, 49).numpy()
        rng = np.random.default_rng(41)
        histology, assays, slides = {}, {}, []
        for i in range(2):
            tokens = self.tokens.numpy() * (i + 1)
            xy = np.column_stack((np.arange(len(tokens)), np.zeros(len(tokens))))
            name = f"slide{i}"
            slides.append(SimpleNamespace(name=name, patient=f"donor{i}"))
            histology[name] = (tokens, showdown.tissue_geometry(tokens, xy), self.cls.numpy())
            count = rng.poisson(10., (len(tokens), 200))
            assays[name], _ = showdown.prepare_assay(
                count, np.ones(200, bool), np.arange(len(tokens)), 2000., i)
        axes, active = showdown.training_programs(slides, assays)
        args = SimpleNamespace(epochs=4, lr=.0015, scrna_only=True, second_order=False)
        runner = showdown.DeepShowdown(torch, models, histology, args, torch.device("cpu"))
        model, hyper, report = runner.fit(showdown.FULL, slides, assays, public, None, axes, active, 419)
        _, _, deep_report = runner.fit("DeepSpot_Style_SubSpot", slides, assays, public, None, axes, active, 419)
        np.testing.assert_allclose(report["learning_rate_by_epoch"], args.lr * np.array([.5, .75, 1., .525]))
        self.assertEqual(report["learning_rate_by_epoch"], deep_report["learning_rate_by_epoch"])
        predictions, ridge = runner.predict(model, showdown.FULL, slides, public, 419, hyper)
        self.assertIn(ridge, model.open_transfer.RIDGES)
        for slide in slides:
            name = slide.name
            full = predictions[showdown.FULL][name]
            for arm in (showdown.KRR_ONLY, showdown.HYPER_ONLY):
                np.testing.assert_array_equal(predictions[arm][name][:, :200], full[:, :200])
                self.assertFalse(np.array_equal(predictions[arm][name][:, 200:], full[:, 200:]))
            self.assertEqual(full.shape, (len(self.cls), 250))
            self.assertTrue(np.isfinite(full).all())


class CliChecks(unittest.TestCase):
    def test_report_stem_and_prior_version_protection(self):
        self.assertEqual([path.name for path in showdown.report_paths(showdown.DEFAULT_OUT_PREFIX)],
                         ["helix_a_v3_showdown.md", "helix_a_v3_showdown.json"])
        for prefix in (showdown.V1_OUT_PREFIX, showdown.V2_OUT_PREFIX):
            with self.assertRaisesRegex(ValueError, "reserved"):
                showdown.write_reports({}, prefix)
        scratch = ROOT / "work/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="helix_output_") as tmp:
            prefix = Path(tmp) / "custom.v2"
            report = dict(mode="test", gpu="test", assumptions={}, cohorts={}, folds=[])
            showdown.write_reports(report, prefix)
            md, raw = showdown.report_paths(prefix)
            self.assertEqual(md.name, "custom.v2.md")
            self.assertIn("# HELIX-A v3 showdown", md.read_text(encoding="utf-8"))
            self.assertEqual(json.loads(raw.read_text(encoding="utf-8")), report)

    def test_py_compile_and_real_dry_run(self):
        scratch = ROOT / "work/tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch, prefix="helix_checks_") as tmp:
            for source in (SCRIPT, ROOT / "src/virtualst/models/helix_a.py", Path(__file__)):
                py_compile.compile(str(source), cfile=str(Path(tmp) / f"{source.stem}.pyc"), doraise=True)
        run = subprocess.run([sys.executable, "-B", str(SCRIPT), "--dry-run"], cwd=ROOT,
                             capture_output=True, text=True, encoding="utf-8", timeout=180)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn('"status": "dry-run passed"', run.stdout)
        self.assertIn('"stnet_patients": 23', run.stdout)
        self.assertIn('"her2st_slides": 4', run.stdout)
        self.assertIn('"epochs": 30', run.stdout)
        self.assertIn('"train_program_axes": 8', run.stdout)


if __name__ == "__main__":
    unittest.main()
