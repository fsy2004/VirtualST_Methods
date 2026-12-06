"""CPU-only algebra and optimization regressions for the Beta field.

Assumptions & Choices

| Choice | Fixture |
| --- | --- |
| Geometry | Analytic overlap areas and shared-site tissue-distance quadrature |
| Anchors | First two fixture genes, with a third non-anchor for E3 |
| Scale | Linear reference mass, float64, no filtering or transformation |
| Fit | Synthetic receiver apertures, MSE, one shared coefficient, no penalty |
| Reproducibility | Analytic fixtures, rewiring seeds 19 and 29, no data split |
"""

import math
import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.paradigm.beta_cell_niche_field import (
    CellNativeNicheField,
    CellNichePrediction,
    PhysicalNicheExposure,
    QueryGenes,
    RewireSpec,
    UnresolvedTissue,
)


def tensor(values):
    return torch.tensor(values, dtype=torch.float64, device="cpu")


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


class PhysicalExposureTests(unittest.TestCase):
    def test_saturated_radius_control_reports_zero_and_knn_rewires(self):
        operator = PhysicalNicheExposure()
        weights = (tensor([[0., 1., 3., 3.], [2., 0., 3., 3.],
                           [3., 3., 0., 4.], [3., 3., 5., 0.]])[..., None]).requires_grad_()
        distance = tensor([[0., 1., 2., 2.], [1., 0., 2., 2.],
                           [2., 2., 0., 1.], [2., 2., 1., 0.]])
        spec = RewireSpec(torch.zeros(4, dtype=torch.long), torch.zeros(4, 4, dtype=torch.long),
                          seed=19, attempts=1)
        dense, dense_stats = operator.rewire_graph(weights, spec, return_stats=True)
        self.assertTrue(torch.equal(dense, weights))
        self.assertEqual((dense_stats.original_edges, dense_stats.changed_edges, dense_stats.changed_fraction),
                         (12, 0, 0.))

        graph = operator.knn_graph(weights, distance, k=1)
        self.assertEqual(graph.layout, torch.sparse_coo)
        self.assertEqual(graph._nnz(), 4)
        self.assertEqual(graph.indices()[1].tolist(), [1, 0, 3, 2])
        rewired, stats = operator.rewire_graph(graph, spec, return_stats=True)
        original, changed = graph.to_dense(), rewired.to_dense()
        lost_edges = ((original != 0) & (changed == 0)).count_nonzero().item()
        self.assertGreater(lost_edges, 0)
        self.assertEqual((stats.original_edges, stats.changed_edges, stats.changed_fraction),
                         (4, lost_edges, lost_edges / 4))
        for dim in (0, 1):
            self.assertTrue(torch.equal((original != 0).sum(dim), (changed != 0).sum(dim)))
        torch.testing.assert_close(original.sum(1), changed.sum(1))
        sender, receiver = tensor([[1], [2], [4], [8]]), tensor([[1], [1], [1], [1]])
        original_exposure = operator(graph, sender, receiver)
        new_exposure = operator(graph, sender, receiver, rewire_graph=spec)
        torch.testing.assert_close(new_exposure, operator(changed, sender, receiver))
        self.assertGreater((original_exposure - new_exposure).abs().max().item(), 0.)
        gradient, = torch.autograd.grad(new_exposure.sum(), weights)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertEqual(gradient.count_nonzero().item(), 4)

        empty_graph = operator.knn_graph(weights * 0., distance, k=1)
        empty, empty_stats = operator.rewire_graph(empty_graph, spec, return_stats=True)
        self.assertEqual(empty._nnz(), 0)
        self.assertEqual((empty_stats.original_edges, empty_stats.changed_fraction), (0, 0.))

    def test_sender_split_preserves_contact_and_soluble_exposure(self):
        operator = PhysicalNicheExposure()

        def exposure(shared_contact, owned_area):
            size = owned_area.shape[1]
            lengths = tensor(shared_contact).expand(size, -1)
            distances = tensor([[0.0, 0.4, 1.3, math.inf, 4.0]]).expand(size, -1)
            contact = operator.contact(lengths, tensor([8.0] * size))
            soluble = operator.paracrine(
                distances, owned_area, decay_length=0.9, cutoff=2.0, reference_area=2.7
            )
            sender = tensor([[100.0, 100.0]] + [[1.3, 0.8]] * (size - 1))
            receiver = tensor([[0.75, 0.4]] * size)
            return operator(torch.stack((contact, soluble), dim=-1), sender, receiver)[0]

        whole = exposure([2.0, 3.0], tensor([
            [1.0, 0.0], [0.0, 1.7], [0.0, 2.5], [0.0, 0.6], [0.0, 4.0],
        ]))
        split = exposure([2.0, 1.25, 1.75], tensor([
            [1.0, 0.0, 0.0], [0.0, 0.9, 0.8], [0.0, 0.0, 2.5],
            [0.0, 0.6, 0.0], [0.0, 3.3, 0.7],
        ]))
        expected = tensor([
            0.75 * 3.0 / 8.0 * 1.3,
            0.4 * 0.8 * (1.7 * math.exp(-0.4 / 0.9) + 2.5 * math.exp(-1.3 / 0.9)) / 2.7,
        ])
        torch.testing.assert_close(whole, expected, rtol=0, atol=1e-12)
        self.assertLess((whole - split).abs().max().item(), 1e-12)

    def test_rewiring_preserves_strata_distance_degrees_and_receiver_weights(self):
        operator = PhysicalNicheExposure()
        strata = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 1],
                               [1, 1, 1], [2, 1, 1], [1, 1, 1]], device="cpu")
        distance = torch.full((7, 7), 4, device="cpu")
        distance[0, 6] = distance[1, 6] = 5
        weights = torch.zeros((7, 7, 2), dtype=torch.float64, device="cpu")
        weights[0, 3, :] = 0.3
        weights[1, 4, :] = 0.7
        weights[2, 6, 0] = 0.5
        weights[0, 5, 0] = 0.2
        weights[0, 6, 0] = 0.1
        spec = RewireSpec(strata, distance, seed=19, attempts=1)
        rewired, stats = operator.rewire_graph(weights, spec, return_stats=True)
        expected = weights.clone()
        expected[0, 4, :], expected[1, 3, :] = weights[0, 3, :], weights[1, 4, :]
        expected[0, 3, :] = expected[1, 4, :] = 0
        self.assertTrue(torch.equal(expected, rewired))
        self.assertEqual((stats.original_edges, stats.changed_edges), (7, 4))
        for axis in (0, 1):
            self.assertTrue(torch.equal((weights != 0).sum(axis), (rewired != 0).sum(axis)))
        torch.testing.assert_close(weights.sum(1), rewired.sum(1), rtol=0, atol=5e-16)
        sender = torch.arange(14, dtype=weights.dtype, device="cpu").reshape(7, 2)
        receiver = torch.ones_like(sender)
        self.assertTrue(torch.equal(
            operator(weights, sender, receiver, rewire_graph=spec),
            operator(rewired, sender, receiver),
        ))
        distance[0, 4] = 6
        self.assertTrue(torch.equal(
            operator.rewire_graph(weights, RewireSpec(strata, distance, seed=29, attempts=8)),
            weights,
        ))


class CellNativeFieldTests(unittest.TestCase):
    def setUp(self):
        self.atlas = tensor([[3.0, 1.0, 0.8], [1.0, 5.0, 1.4]])
        self.loadings = tensor([[1.0, -0.4], [-0.8, 0.3], [0.0, 0.0]])
        self.model = CellNativeNicheField(2, self.atlas, [0, 1], self.loadings)
        self.mixture = tensor([[0.25, 0.75], [0.25, 0.75]])
        self.mass = tensor([4.5, 2.3])
        self.exposure = tensor([[0.2, 0.8], [0.9, 0.1]])

    def test_p1_disjoint_apertures_conserve_cell_and_unresolved_mass(self):
        unresolved = UnresolvedTissue(tensor([[3.0, 5.0, 2.0]]), tensor([1.7]))
        prediction = self.model.from_mixture(
            self.mixture, self.mass, self.exposure, beta=tensor([0.7, -0.4]),
            unresolved=unresolved,
        )
        # Three uniform supports: [-1,0], [0,1] and [1,2], each with y in [-1,1].
        area = tensor([2.0, 2.0, 2.0])
        quarter = math.pi / 4
        footprints = {
            "Visium disk": [[2 * quarter, 2 * quarter, 0], [quarter, quarter, 0],
                            [quarter, quarter, 0]],
            "HD square": [[1, 2, 1], [1, 1, 0], [0, 1, 1]],
            "cell triangle": [[1/3, 1, 5/3], [1/3, 0, 0], [0, 1, 5/3]],
        }
        sources = torch.cat((prediction.cell_mass, prediction.unresolved_mass))
        for name, overlaps in footprints.items():
            with self.subTest(aperture=name):
                integrated = prediction.integrate(tensor(overlaps), area)
                self.assertLess((integrated[1:].sum(0) - integrated[0]).abs().max().item(), 1e-12)
                expected = (sources * tensor(overlaps[0])[:, None] / area[:, None]).sum(0)
                torch.testing.assert_close(integrated[0], expected, rtol=0, atol=1e-12)
        torch.testing.assert_close(
            prediction.integrate(area[None, :], area)[0], sources.sum(0), rtol=0, atol=1e-12
        )
        self.assertAlmostEqual(prediction.unresolved_fraction.item(), 1.7 / 8.5, places=14)
        zero_beta = self.model.from_mixture(
            self.mixture, self.mass, self.exposure, beta=0, unresolved=unresolved
        )
        self.assertTrue(torch.equal(prediction.unresolved_mass, zero_beta.unresolved_mass))

    def test_gene_kernel_normalizes_on_source_axis_when_counts_match(self):
        mass = tensor([[1., 1.], [1., 1.]]).requires_grad_()
        prediction = CellNichePrediction(mass[:1], mass[1:], tensor(0.))
        overlap = tensor([[[2., 2.], [4., 4.]], [[1., .5], [0., 3.]]])
        shared = tensor([2., 4.])
        integrated = prediction.integrate(overlap, shared)
        torch.testing.assert_close(integrated, tensor([[2., 2.], [.5, 1.]]))
        torch.testing.assert_close(integrated, prediction.integrate(overlap, shared[:, None]))
        per_gene = tensor([[2., 4.], [8., 4.]])
        torch.testing.assert_close(prediction.integrate(overlap, per_gene), tensor([[1.5, 1.5], [.5, .875]]))
        gradient, = torch.autograd.grad(integrated[0].sum(), mass)
        torch.testing.assert_close(gradient, torch.ones_like(mass))
        with self.assertRaisesRegex(ValueError, "support integrals"):
            prediction.integrate(overlap, tensor([2., 4., 1.]))

    def test_large_query_tilt_preserves_finite_mass_and_gradients(self):
        model = CellNativeNicheField(1, torch.tensor([[1., 0.]]), [0], torch.zeros(2, 1))
        shared = torch.ones(1, 1, requires_grad=True)
        query = QueryGenes(torch.tensor([[1e-20]]), torch.tensor([[100.]]))
        baseline = model.from_mixture(shared, torch.ones(1), shared, beta=1.)
        appended = model.from_mixture(shared, torch.ones(1), shared, beta=1., query=query)
        self.assertTrue(torch.equal(appended.cell_mass[:, :2], baseline.cell_mass))
        query_mass = appended.cell_mass[0, 2]
        gradient, = torch.autograd.grad(query_mass, shared)
        expected = (query.atlas.double().log() + 100).exp().float()[0, 0]
        torch.testing.assert_close(query_mass, expected)
        torch.testing.assert_close(gradient[0, 0], 100 * expected)

    def test_p2_within_lineage_ratio_and_e3_append(self):
        beta = tensor([0.9, -0.7])
        original = self.model.from_mixture(self.mixture, self.mass, self.exposure, beta=beta)
        odds = (original.cell_mass[:, 0] / original.cell_mass[:, 1]).log()
        expected = (self.loadings[0] - self.loadings[1]) @ (beta * (self.exposure[0] - self.exposure[1]))
        self.assertLess((odds[0] - odds[1] - expected).abs().item(), 1e-12)

        indices = torch.arange(1, 51, dtype=self.atlas.dtype, device="cpu")
        query = QueryGenes(
            atlas=torch.stack((3 * indices, 2 * indices + 5)),
            loadings=torch.stack((indices / 5, -indices / 7), dim=1),
        )
        appended = self.model.from_mixture(self.mixture, self.mass, self.exposure, beta=beta, query=query)
        self.assertEqual(appended.cell_mass.shape, (2, 53))
        self.assertTrue(torch.equal(appended.cell_mass[:, :3], original.cell_mass))
        self.assertTrue(torch.isfinite(appended.cell_mass).all())

        # The zero-loading fitted gene has the passive, anchor-relative response.
        normalized = self.atlas / self.atlas[:, :2].sum(1, keepdim=True)
        base = self.mixture @ normalized
        tilt = (self.exposure * beta) @ self.loadings.T
        partition = (base[:, :2] * tilt[:, :2].exp()).sum(1)
        passive = self.mass * base[:, 2] / partition
        torch.testing.assert_close(original.cell_mass[:, 2], passive, rtol=0, atol=1e-14)

    def test_masked_pooling_discards_outside_features(self):
        mask = torch.tensor([[True, False, True], [False, True, False]], device="cpu")
        features = tensor([[[1, 2], [0, 0], [3, 4]], [[0, 0], [5, 6], [0, 0]]])
        with torch.no_grad():
            self.model.intrinsic_head.weight.copy_(tensor([[0.1, 0.2], [-0.1, 0.2], [0.1, -0.2]]))
            self.model.intrinsic_head.bias.zero_()
        clean = self.model(features, mask, self.exposure)
        contaminated = features.masked_fill(~mask[..., None], math.nan).requires_grad_()
        masked = self.model(contaminated, mask, self.exposure)
        self.assertTrue(torch.equal(clean.cell_mass, masked.cell_mass))
        masked.cell_mass.sum().backward()
        self.assertTrue(torch.isfinite(contaminated.grad).all())
        self.assertEqual(contaminated.grad[~mask].abs().max().item(), 0)

    def test_p3_exact_baseline_and_trainable_boundary_polarity(self):
        base = self.mixture @ (self.atlas / self.atlas[:, :2].sum(1, keepdim=True))
        baseline = self.mass[:, None] * (base / base[:, :2].sum(1, keepdim=True))
        actual = self.model.from_mixture(self.mixture, self.mass, self.exposure, beta=0)
        self.assertTrue(torch.equal(actual.cell_mass, baseline))

        model = CellNativeNicheField(2, tensor([[1.0, 1.0]]), [0, 1], tensor([[1.0], [-1.0]]))
        contacts = torch.zeros((6, 6), dtype=torch.float64, device="cpu")
        contacts[:2, 4] = tensor([3.0, 2.4])
        contacts[2:4, 5] = tensor([0.6, 0.2])
        operator = PhysicalNicheExposure()
        exposure = operator(
            operator.contact(contacts, tensor([4] * 6))[..., None],
            tensor([[0], [0], [0], [0], [1], [1]]),
            tensor([[1], [1], [1], [1], [0], [0]]),
        )
        mixture = tensor([[1]] * 6)
        mass = tensor([2] * 6)
        area = tensor([1] * 6)
        overlaps = torch.eye(6, dtype=area.dtype, device="cpu")[:4]
        # Construct a target independently by the two-gene logistic identity.
        truth_beta = 0.85
        gene_g = 2 * torch.sigmoid(2 * truth_beta * tensor([0.75, 0.6, 0.15, 0.05]))
        target = torch.stack((gene_g, 2 - gene_g), dim=1)
        initial = model.from_mixture(mixture, mass, exposure).integrate(overlaps, area)
        initial_mse = (initial - target).square().mean().item()

        optimizer = torch.optim.LBFGS([model.beta], line_search_fn="strong_wolfe",
                                      tolerance_grad=1e-12, tolerance_change=1e-15)

        def closure():
            optimizer.zero_grad()
            fine = model.from_mixture(mixture, mass, exposure).integrate(overlaps, area)
            loss = (fine - target).square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(model.beta.grad).all())
            return loss

        closure()
        self.assertGreater(model.beta.grad.abs().item(), 0)
        optimizer.step(closure)
        fitted = model.from_mixture(mixture, mass, exposure).integrate(overlaps, area)
        final_mse = (fitted - target).square().mean().item()
        self.assertLess(final_mse, initial_mse * 1e-8)
        boundary = fitted[:2].mean(0) - fitted[2:].mean(0)
        true_boundary = target[:2].mean(0) - target[2:].mean(0)
        self.assertTrue(torch.equal(boundary.sign(), true_boundary.sign()))
        self.assertTrue(torch.equal(boundary.sign(), tensor([1, -1])))


if __name__ == "__main__":
    unittest.main()
