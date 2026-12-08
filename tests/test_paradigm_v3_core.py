"""MOSAIC operator contracts, independent of the server's high-resolution cache."""

from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import Polygon, box
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from virtualst.models.conditional_gene_router import (
    ConditionalGeneRouter, ObservableSubspace, conditional_contrast_loss,
)
from virtualst.models.conservative_spatial_field import (
    ConservativeSpatialField, NativeTokenPyramid, PixNetStyleDenseHead,
    compute_coarse_observable_subspace,
)
from virtualst.paradigm.observation_and_geometry import ApertureIntegrator, UnifiedObservationLoss
from virtualst.server.geometry_warp import patch_transforms, transform_points
from virtualst.server.highres_token_store import HighResTokenStore


DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def setUpModule():
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_previous_threads)


def fp64(value, device="cpu"):
    return torch.tensor(value, dtype=torch.float64, device=device)


def tiles(n, cls_dims=(3, 2)):
    return tuple(np.zeros((n, *shape), dtype=np.float16) for shape in
                 ((16, 16, 64), (14, 14, 64), (cls_dims[0],), (cls_dims[1],)))


def joint_stencil(integrator, apertures, parents):
    """Construct the reference from actual geometric intersections."""
    intersections, row_ids = [], []
    for q, aperture in enumerate(apertures):
        for r, parent in enumerate(parents):
            intersection = aperture.intersection(parent)
            if intersection.area > 0:
                intersections.append(intersection)
                row_ids.append(q * len(parents) + r)
    stencil = integrator.weights(intersections)
    q, a = stencil.indices()
    qr = torch.as_tensor(row_ids, dtype=torch.long)[q]
    return torch.sparse_coo_tensor(torch.stack((qr, a)), stencil.values(),
                                   (len(apertures) * len(parents), len(integrator.cells))).coalesce()


class TokenStoreTests(unittest.TestCase):
    def test_mmap_windows_match_arrays_and_open_only_optical_npy(self):
        grid = np.array([[2, 3], [2, 1], [2, 2], [1, 2], [3, 2], [4, 2]])
        feature = tiles(len(grid), cls_dims=(1536, 1024))
        for i, a in enumerate(feature):
            a[:] = (i + np.arange(len(grid))).reshape((-1,) + (1,) * (a.ndim - 1))
        files = dict(zip(("midnight_tokens", "phikon_tokens", "midnight_cls", "phikon_cls"), feature))
        for assay in ("xenium", "hd"):
            with self.subTest(assay=assay), TemporaryDirectory() as temp:
                root = Path(temp)
                slide = root / assay
                slide.mkdir()
                width = 55 if assay == "xenium" else 16
                origin = np.array([1.2, 2.3]) if assay == "xenium" else np.full(2, -width / 2)
                physical = patch_transforms(origin + (grid[:, ::-1] + .5) * width, np.eye(2) * width)
                # Reflection, scale, translation and off-diagonal terms in the H&E frame.
                colrow_to_he = np.array([[8., .7, 130.], [.7, -8., 240.], [0., 0., 1.]])
                um_to_he = colrow_to_he @ np.diag([1 / width, 1 / width, 1.])
                he = um_to_he @ physical
                if assay == "xenium":
                    meta = {"he_to_xenium_px": (np.diag([1 / .2125, 1 / .2125, 1.]) @
                                                np.linalg.inv(um_to_he)).tolist(),
                            "xenium_pixel_um": .2125, "origin_xy_um": origin.tolist()}
                else:
                    meta = {"parent_colrow_to_he": colrow_to_he.tolist(), "matrix": "must-not-open.h5"}
                meta.update(name=assay, geometry="assay_frame_v1", feature_dtype="float16", spots=len(grid),
                            footprint_um=width, shapes={k: v.shape for k, v in files.items()},
                            revisions={"midnight": "m", "phikon": "p"}, token_sketch_seed=42)
                payloads = dict(files, grid=grid, xy=transform_points(he, [[.5, .5]])[:, 0], patch_to_he=he)
                for name, array in payloads.items():
                    np.save(slide / f"{name}.npy", array)
                manifest = root / "manifest.json"
                manifest.write_text(json.dumps({"slides": {assay: meta}, "server_feature_root": str(root)}))
                with patch("virtualst.server.highres_token_store.np.load", wraps=np.load) as loader:
                    mmap = HighResTokenStore.from_manifest(manifest, assay)
                    result = mmap.read_window([2])
                    self.assertEqual({call.args[0].stem for call in loader.call_args_list}, set(payloads))
                    self.assertTrue(all(call.kwargs == {"mmap_mode": "r", "allow_pickle": False}
                                        for call in loader.call_args_list))
                self.assertIsInstance(mmap.midnight_spatial, np.memmap)
                arrays = HighResTokenStore.from_arrays(*feature, grid, unit_to_um=physical).read_window([2])
                self.assertEqual(result.grid_rc.shape, (3, 3, 2))
                self.assertEqual(result.tissue_mask.sum(), 5)
                self.assertEqual(result.core_mask.sum(), 1)
                self.assertEqual(result.parent_index_grid[1, 1], 2)
                for name in ("midnight_spatial", "phikon_spatial", "midnight_cls", "phikon_cls",
                             "unit_to_um", "xy_um", "grid_rc", "parent_index_grid"):
                    actual = getattr(result, name)
                    np.testing.assert_array_equal(actual, getattr(arrays, name))
                    self.assertTrue(actual.flags.c_contiguous)
                self.assertIs(result.provenance["rna_opened"], False)
                self.assertEqual(result.provenance["support_source"], "legacy_assay_selected_cache")
                del mmap

    def test_optical_mask_excludes_tiles_including_diagonal_padding(self):
        grid = [[0, 0], [0, 1], [1, 1]]
        store = HighResTokenStore.from_arrays(*tiles(3), grid, footprint_um=16., tissue_mask=[1, 0, 1])
        batch = store.read_window([0])
        self.assertEqual(batch.parent_index_grid.tolist(), [[-1, -1, -1], [-1, 0, -1], [-1, -1, 2]])
        with self.assertRaises(ValueError):
            store.read_window([1])
        model = NativeTokenPyramid(token_width=2, cls_width=1, cls_dims=(3, 2)).double()
        with torch.no_grad():
            delta = model(batch).h_a.clone()
            batch.midnight_spatial[-1, :, :, 0] = 30
            torch.testing.assert_close(model(batch).h_a, delta, rtol=0, atol=0)


class FiniteVolumeTests(unittest.TestCase):
    def test_nested_and_oblique_apertures_with_cross_parent_cells(self):
        tissue = box(0, 0, 128, 64).difference(Polygon([(0, 0), (25, 0), (0, 21)]))
        # Offset the 4 µm mesh so canonical cells straddle 64, 16 and 8 µm boundaries.
        cells = [box(x, y, x + 4, y + 4) for y in range(-1, 64, 4) for x in range(-1, 128, 4)]
        cells = [cell for cell in cells if cell.intersection(tissue).area > 0]
        aperture = ApertureIntegrator(cells, tissue=tissue)
        levels = [[box(x, y, x + width, y + width) for y in range(0, 64, width)
                   for x in range(0, 128, width)] for width in (64, 16, 8)]
        roots, middle, fine = levels
        oblique = ApertureIntegrator.square((64., 32.), 55., angle=.37)
        native = [oblique, ApertureIntegrator.disk((64., 30.), 55.),
                  ApertureIntegrator.square((64., 32.), 220.)]
        area = fp64(aperture.areas)
        self.assertGreater(area.unique().numel(), 2)
        self.assertGreater(int((aperture.weights(roots).to_dense() > 0).all(0).sum()), 0)
        u = torch.arange(len(cells), dtype=torch.float64)
        parents = fp64([[8.2, 0., 11.], [1.7, 4., 0.]])
        budget = .3 * u.sin()
        contrast = torch.stack((u.cos(), .1 * (u / 7).sin(), u.cos() - u.sin()), dim=-1)
        overlap = [aperture.weights(level) for level in levels]
        joint = [joint_stencil(aperture, mid, root) for mid, root in ((middle, roots), (fine, middle), (fine, roots))]
        field = ConservativeSpatialField
        log_mass = field.log_cell_mass(area, budget, contrast)
        q = field.integrate(log_mass.exp(), aperture.weights(native))
        self.assertTrue((q > 0).all())
        torch.testing.assert_close(q[-1], log_mass.exp().sum(0), atol=1e-10, rtol=1e-10)
        mid, refined = field.project_nested(log_mass, parents, overlap[0],
                                            [(overlap[1], joint[0]), (overlap[2], joint[1])])
        direct = field.project(log_mass, parents, overlap[0], joint[2])
        torch.testing.assert_close(refined, direct, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(refined.sum(0), parents.sum(0), atol=1e-10, rtol=1e-10)
        self.assertTrue(torch.equal(field.project(log_mass, parents, overlap[0],
                                                 joint_stencil(aperture, roots, roots)) == 0, parents == 0))
        crossing = field.project(log_mass, parents, overlap[0], joint_stencil(aperture, [oblique], roots))
        crossing_refined = field.project(log_mass, mid, overlap[1], joint_stencil(aperture, [oblique], middle))
        torch.testing.assert_close(crossing_refined, crossing, atol=1e-10, rtol=1e-10)

    def test_fp64_stability_sparse_dense_gradients_and_empty_parent(self):
        field = ConservativeSpatialField
        for device in DEVICES:
            with self.subTest(device=device):
                parents = fp64([[3., 1.2], [4., 7.], [0., 0.]], device)
                support = fp64([[1., .25, 0.], [0., .75, 1.], [0., 0., 0.]], device)
                joint = fp64([[[.4, .2, 0.], [0., .5, .1], [0., 0., 0.]],
                              [[.6, .05, 0.], [0., .25, .9], [0., 0., 0.]]], device)
                logits = fp64([[.2, -.7], [.1, -.11], [-.15, .32]], device).requires_grad_()
                expected = field.project(logits, parents, support, joint)
                density = logits.exp()
                denominator = support @ density
                scale = parents / torch.where(denominator > 0, denominator, 1.)
                manual = torch.einsum("qra,ag,rg->qg", joint, density, scale)
                torch.testing.assert_close(expected, manual, atol=1e-10, rtol=1e-10)
                shifted = field.project(logits + fp64([1000, -1000], device), parents,
                                        support.to_sparse_coo(), joint.to_sparse_coo())
                torch.testing.assert_close(shifted, expected, atol=1e-10, rtol=1e-10)
                torch.testing.assert_close(shifted.sum(0), parents.sum(0), atol=1e-10, rtol=1e-10)
                self.assertTrue(torch.autograd.gradcheck(
                    lambda log: field.project(log, parents, support, joint), (logits,),
                    nondet_tol=1e-12 if device == "cuda" else 0.))
                with self.assertRaisesRegex(ValueError, "nonempty"):
                    field.project(logits, parents + 1, support, joint)
                large = fp64([[1e300]], device)
                small = field.project(fp64([[0.], [-1000.]], device), large,
                                      fp64([[1., 1.]], device), fp64([[0., 1.]], device))
                torch.testing.assert_close(small, (large.log() - 1000.).exp(), atol=0., rtol=1e-10)


def router_fixture(device, *, U=None):
    generator = torch.Generator().manual_seed(2026)
    bank = torch.randn(115, 7, generator=generator, dtype=torch.float64).to(device)
    ids = tuple(f"gene-{i}" for i in range(len(bank)))
    U = torch.eye(5, dtype=torch.float64, device=device)[:, :3] if U is None else U
    state = ObservableSubspace(U, ids[:3], fp64([.2, .3, .5], device), U.new_zeros(U.size(0)),
                               {"source": "synthetic", "revision": "test-v1"})
    router = ConditionalGeneRouter(ids, bank, state, hidden_dim=13).double()
    phi = torch.randn(3, 16, U.size(0), generator=generator, dtype=torch.float64).to(device)
    area = 1 + torch.rand(3, 16, generator=generator, dtype=torch.float64).to(device)
    return router, state, ids, bank, phi, area


class GeneRouterTests(unittest.TestCase):
    def test_exact_E3_insertion_reordering_chunking_and_reload(self):
        torch.manual_seed(2026)
        for device in DEVICES:
            with self.subTest(device=device):
                router, state, ids, bank, phi, area = router_fixture(device)
                router.freeze_reference()
                router.eval()
                with torch.no_grad():
                    query = ids[50:65]
                    baseline = router(phi, area, query)
                    extended = router(phi, area, query + ids[65:])
                    self.assertTrue(torch.equal(extended[..., :len(query)], baseline))
                    self.assertTrue(torch.equal(router(phi, area, query[::-1]).flip(-1), baseline))
                    interleaved = ids[:50] + ids[65:78] + query + ids[78:]
                    self.assertEqual(interleaved.index(query[0]), 63)
                    chunked = torch.cat([router(phi, area, interleaved[i:i + 64])
                                         for i in range(0, len(interleaved), 64)], -1)
                    self.assertTrue(torch.equal(chunked[..., 63:78], baseline))
                    new = torch.cat((bank[50:65], bank[65:] * 1.37), 0)
                    self.assertTrue(torch.equal(router(phi, area, descriptors=new)[..., :15], baseline))
                    file = BytesIO()
                    torch.save(router.state_dict(), file)
                    file.seek(0)
                    clone = ConditionalGeneRouter(ids, bank, state, hidden_dim=13).double()
                    clone.load_state_dict(torch.load(file, map_location=device, weights_only=True))
                    self.assertTrue(torch.equal(clone(phi, area, query), baseline))
                    self.assertTrue(torch.equal(clone.anchor_mean_raw, router.anchor_mean_raw))
                    self.assertFalse(next(clone.parameters()).requires_grad)
                    self.assertEqual(clone.descriptor_metadata, state.descriptor_metadata)
                    anchors = clone(phi, area, state.anchor_ids)
                    self.assertLessEqual(float((anchors @ state.anchor_weights).abs().max()), 1e-10)
                    self.assertLessEqual(float((baseline * area[..., None]).sum(-2).abs().max()), 1e-10)

    def test_cross_ratio_exact_loss_and_two_stage_gradient_isolation(self):
        torch.manual_seed(2026)
        for device in DEVICES:
            with self.subTest(device=device):
                router, state, ids, _, phi, area = router_fixture(device)
                field = ConservativeSpatialField(phi.size(-1)).to(device=device, dtype=torch.float64)
                h = phi[:1].detach().requires_grad_()
                w = area[:1]
                capture = fp64([[1., 2.] * 8], device)
                anchor_counts = torch.arange(16, device=device).view(1, 16)
                optimizer = torch.optim.SGD(field.budget_head.parameters(), lr=.01)
                before = field.budget_head.weight.detach().clone()
                stage1 = field.anchor_budget_loss(h, w, anchor_counts, torch.eye(16, device=device), capture=capture)
                stage1.backward()
                optimizer.step()
                self.assertFalse(torch.equal(before, field.budget_head.weight))
                field.freeze_budget()
                self.assertFalse(field.budget(h).requires_grad)
                self.assertIsNone(field.budget_head.weight.grad)
                clone = ConservativeSpatialField(phi.size(-1)).to(device=device, dtype=torch.float64)
                clone.load_state_dict(field.state_dict())
                self.assertFalse(clone.budget_head.weight.requires_grad)

                contrast = router(phi[0], area[0], ids[:5])
                centered = router(phi[0], area[0], state.anchor_ids)
                self.assertLessEqual(float((centered @ state.anchor_weights).detach().abs().max()), 1e-10)
                pairs, genes = [[0, 1], [2, 3], [4, 5]], [[0, 2], [1, 3], [3, 4]]
                ii = torch.tensor(pairs, device=device)[:, :, None]
                jj = torch.tensor(genes, device=device)[:, None, :]
                blocks = contrast[ii, jj]
                counts = [[[7, 0], [2, 4]], [[1, 5], [3, 6]], [[0, 0], [5, 1]]]
                odds = lambda table: (table[..., 0, 0] - table[..., 0, 1]) - (table[..., 1, 0] - table[..., 1, 1])
                base = odds(blocks)
                log_row = field.budget(h).flatten() + torch.arange(16, device=device) * .9
                log_area = w.log().flatten() - torch.arange(16, device=device).double().square() / 9
                abundance = fp64([-4.8, 2.9, 45.1, -3.3, 21.], device)
                scaled = blocks + (log_row + log_area)[ii] + abundance[jj]
                torch.testing.assert_close(odds(scaled), base, atol=1e-12, rtol=0)
                exact = UnifiedObservationLoss.conditional_odds(counts, log_odds=base)
                train_loss = conditional_contrast_loss(counts, contrast, cell_pairs=pairs, gene_pairs=genes)
                torch.testing.assert_close(train_loss, exact.nll[:2].mean(), atol=1e-12, rtol=0)
                torch.testing.assert_close(conditional_contrast_loss(counts, integrated=scaled.exp()),
                                           train_loss, atol=1e-12, rtol=0)
                grad = torch.autograd.grad(train_loss, contrast, retain_graph=True)[0]
                self.assertTrue(torch.equal(grad[4:6], torch.zeros_like(grad[4:6])))
                train_loss.backward()
                grad = router.hypernetwork[0].weight.grad
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
                self.assertIsNone(field.budget_head.weight.grad)

    def test_coarse_checkerboard_excluded_and_observable_mode_retained(self):
        for device in DEVICES:
            with self.subTest(device=device):
                phi = fp64([[1., 1.], [-1., 1.], [-1., -1.], [1., -1.]], device)
                p = fp64([.25] * 4, device)
                coarse = fp64([[1., 1., 0., 0.], [0., 0., 1., 1.]], device)
                audit = compute_coarse_observable_subspace(coarse.to_sparse_coo(), p, phi, rank=2)
                self.assertEqual(audit.observable_rank, 1)
                self.assertEqual(audit.nullity, 1)
                self.assertTrue(torch.equal(audit.jacobian[:, 0], p.new_zeros(2)))
                null = compute_coarse_observable_subspace(coarse.sum(0)[None], p, phi)
                self.assertEqual(null.observable_rank, 0)
                self.assertTrue(torch.equal(null.jacobian, p.new_zeros((1, 2))))
                router, _, ids, _, _, _ = router_fixture(device, U=audit.U)
                values = router.coefficients(ids[:5])
                self.assertTrue(torch.equal(values[:, 0], p.new_zeros(5)))
                self.assertGreater(float(values[:, 1].detach().abs().sum()), 0.)
                unobservable, _, ids, _, _, _ = router_fixture(device, U=null.U)
                self.assertTrue(torch.equal(unobservable.coefficients(ids[:5]), p.new_zeros((5, 2))))


class OpticsTests(unittest.TestCase):
    def test_orientation_preserved_and_physical_coordinates_respected(self):
        torch.manual_seed(2026)
        feature = tiles(2)
        feature[0][0, :, :8, 0] = 1
        feature[0][0, :, 8:, 0] = -1
        feature[0][1] = feature[0][0, :, ::-1]
        for summary in (np.mean, np.std):
            np.testing.assert_array_equal(summary(feature[0][0], axis=(0, 1)),
                                          summary(feature[0][1], axis=(0, 1)))
        np.testing.assert_array_equal(feature[2][0], feature[2][1])
        store = HighResTokenStore.from_arrays(*feature, [[0, 0], [0, 1]], footprint_um=16.)
        model = NativeTokenPyramid(token_width=4, cls_width=2, cls_dims=(3, 2), use_halo=False).double()
        batch = store.read_window([0, 1], halo_parents=0)
        normal = model(batch)
        self.assertGreater(float((normal.h_a[0] - normal.h_a[1]).detach().abs().max()), 1e-3)
        transform = np.array([[0., -1., 128.], [-1., 0., 12.], [0., 0., 1.]])
        reflected = HighResTokenStore.from_arrays(*feature, store.grid, unit_to_um=transform @ store.unit_to_um)
        expected_xy = transform_points(transform, normal.xy_um.numpy())
        sampled = model(reflected.read_window([0, 1]), xy_um=expected_xy)
        torch.testing.assert_close(sampled.h_a, normal.h_a, atol=1e-12, rtol=1e-12)
        comparator = PixNetStyleDenseHead(model, 3).double()
        q = comparator(batch, torch.ones((1, 32), dtype=torch.float64))
        self.assertEqual(q.shape, (1, 3))
        q.sum().backward()
        self.assertGreater(float(model.midnight[0].weight.grad.abs().sum()), 0.)

    def test_halo_resolves_held_domain_reversal(self):
        torch.manual_seed(2026)

        def data(signs):
            feature = tiles(2 * len(signs))
            grid = []
            for i, sign in enumerate(signs):
                grid.extend(((0, 3 * i), (1, 3 * i)))
                feature[0][2 * i, :, :, 0] = 5 * sign
                feature[0][2 * i + 1, :, :8, 0] = 2
                feature[0][2 * i + 1, :, 8:, 0] = -2
            signs = torch.as_tensor(signs, dtype=torch.float32)
            texture = torch.tensor([1., 1., -1., -1.]).repeat(4)
            target = (2 * signs[:, None] * texture).softmax(1)
            batch = HighResTokenStore.from_arrays(*feature, grid, footprint_um=16.).read_window(
                np.arange(1, len(grid), 2))
            return batch, target

        source, train = data([1] * 9 + [-1] * 3)
        target, held = data([-1] * 4)
        # All cores have identical texture everywhere across domains. Their
        # source-average allocations are the MLE even for unrestricted local logits.
        uniform_nll = float(np.log(16))
        summary_nll = float(-(held * train.mean(0).log()).sum(1).mean())
        model = NativeTokenPyramid(token_width=4, cls_width=2, cls_dims=(3, 2))
        head = nn.Linear(model.out_dim, 1)
        optimizer = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=.024)
        for _ in range(100):
            optimizer.zero_grad()
            logits = head(model(source).h_a).squeeze(-1)
            loss = -(train * F.log_softmax(logits, dim=1)).sum(1).mean()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            held_nll = float(-(held * head(model(target).h_a).squeeze(-1).log_softmax(1)).sum(1).mean())
        self.assertLess(held_nll, min(uniform_nll, summary_nll), (held_nll, uniform_nll, summary_nll))


if __name__ == "__main__":
    unittest.main()
