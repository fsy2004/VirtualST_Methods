"""Fast CPU-only CoPIR and registered WSI regression tests."""
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image as PILImage
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from virtualst.models.copir_field import (
    CoPIR, CopirObjective, Image, SupportBank, attach_dual_lora, encode_lora_batch, pure_teacher,
)
from virtualst.models.copir_lora import LoRALinear, inverse8_attention
from virtualst.models.copir_objective import Episode
from virtualst.server.datasets import load_xenium_paired_slide
from virtualst.server.encoders import FrozenPathologyExtractor, iter_wsi_patches, extract_multi_encoder_slide
from virtualst.server.geometry_warp import (
    polygon_token_areas, transform_points, verify_hd_lattice_orientation, warp_aligned_patch,
)


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(original_threads)


class CoPIRTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(13022)

        def slide(donor):
            n = 18
            z = torch.randn((n, 64), generator=rng).requires_grad_()
            xy = np.column_stack((np.arange(n), np.arange(n) % 5))
            distance = np.linalg.norm(xy[:, None] - xy, axis=-1)
            nn6 = distance.argsort(kind="stable")[:, 1:7]
            counts = torch.poisson(4 * torch.sigmoid(z[:, :4].detach()), generator=rng)
            depth = counts.sum(1) + 200
            anchor = 3 + .1 * z[:, :4].detach()
            image = Image.from_physical_graph(
                z, z.detach(), nn6, z.detach(), anchor, donor, type_ids=np.arange(n) % 4,
            )
            return image, counts, depth

        self.support = {key: [slide(key)] for key in ("A", "B", "C", "E")}
        self.pair = torch.tensor([[0, 1], [2, 3]]), torch.tensor([.45, .55]), torch.full((4,), .5)
        self.query = slide("Q")
        self.query2 = slide("R")
        self.model = CoPIR()
        self.objective = CopirObjective(torch.full((4,), 4.), torch.tensor([True, True, False, False]),
                                        torch.eye(4) * .01, 2.)

    def test_projection_and_bounded_signed_detail(self):
        image, _, _ = self.query
        bank = self.model.make_bank(self.support, self.pair)
        anchor = image.anchor.double()
        projected = self.model(image, bank, gamma=0.)
        output = self.model(image, bank)
        i, j = image.edge.T
        jump = anchor[i] - anchor[j]
        error = ((projected[i] - projected[j]) - jump).abs().max().item()
        self.assertLess(error, 1e-12)
        self.assertGreater((projected - anchor).norm(), 0)
        detail = output - projected
        self.assertGreater(detail.norm(), 0)
        self.assertTrue(((detail[i] - detail[j]).norm(dim=0) <= .25 * jump.norm(dim=0) + 1e-12).all())
        torch.testing.assert_close(self.model.projector(detail, image.group), torch.zeros_like(detail),
                                   rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.model(self.support["A"][0][0], bank)

    def test_full_donor_objective_backpropagates_and_skips_missing_genes(self):
        first = Episode(self.support, "Q", ((*self.query, None),), self.pair)
        image, counts, depth = self.query2
        counts[:, 0] = torch.nan
        counts[:, 1:] = 0  # No defined correlation for this query.
        mask = torch.tensor([False, True, True, True])
        second = Episode(self.support, "R", ((image, counts, depth, mask),), self.pair)
        loss, constraints = self.objective.saddle(self.model, [first, second], torch.zeros(2))
        loss.backward()
        gradients = [p.grad for p in self.model.parameters()] + [
            self.query[0].z.grad, self.support["A"][0][0].z.grad,
        ]
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(constraints).all())
        for grad in gradients:
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(), 0)
        self.assertEqual(sum(p.numel() for p in self.model.parameters()), 521)

    def test_pure_single_umi_deletion_and_mass_conservation(self):
        counts = torch.tensor([[0., 3., 6., 7.], [1., 1., 0., 0.]], dtype=torch.float64)
        pairs, share, _ = self.pair
        clean, excess = pure_teacher(counts, pairs, share.double(), .5)
        torch.testing.assert_close(clean.sum(1), counts.sum(1), rtol=0, atol=1e-14)
        for gene in range(counts.shape[1]):
            removed = counts.clone()
            removed[:, gene] = (removed[:, gene] - 1).clamp_min(0)
            expected, _ = pure_teacher(removed, pairs, share.double(), .5)
            target = (clean[:, gene] - counts[:, gene]).square()
            target += 2 * counts[:, gene] * (clean[:, gene] - expected[:, gene] - 1)
            torch.testing.assert_close(excess[:, gene], target, rtol=0, atol=1e-14)
        identity, risk = pure_teacher(counts, pairs, share, 0.)
        torch.testing.assert_close(identity, counts)
        self.assertEqual(risk.count_nonzero().item(), 0)

    def test_fit_step_calibration_and_frozen_bank_reload(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        dual = torch.zeros(2)
        query = (*self.query, None)
        changed = self.model.refiner.axis.weight.detach().clone()
        result = self.objective.fit_step(
            self.model, optimizer, [Episode(self.support, "Q", (query,), self.pair)], dual,
        )
        self.assertTrue(torch.isfinite(result))
        self.assertGreater((self.model.refiner.axis.weight - changed).norm().item(), 0)
        self.assertTrue(((dual >= 0) & (dual <= 10)).all())
        with torch.no_grad():
            bank = self.model.make_bank(self.support, self.pair)
            chosen, grid = self.objective.select_gates(self.model, bank, {"R": [(*self.query2, None)]})
            self.assertTrue(chosen.feasible)
            self.assertEqual(len(grid), 12)
            payload = BytesIO()
            torch.save(bank.state_dict(), payload)
            payload.seek(0)
            loaded = SupportBank.from_state_dict(torch.load(payload, weights_only=True))
            torch.testing.assert_close(
                self.model(query[0], loaded, chosen.alpha, chosen.gamma),
                self.model(query[0], bank, chosen.alpha, chosen.gamma), rtol=0, atol=0,
            )

    def test_dual_lora_tail_count_bf16_and_gradients(self):
        def encoder(width, depth):
            class Block(nn.Module):
                gradient_checkpointing = False

                def __init__(self):
                    super().__init__()
                    self.attention = nn.Module()
                    self.attention.attention = nn.Module()
                    attn = self.attention.attention
                    attn.query = nn.Linear(width, width, device="meta")
                    attn.value = nn.Linear(width, width, device="meta")
                    attn.key = nn.Linear(width, width, device="meta")
                    self.dropout = nn.Dropout()

            enc = nn.Module()
            enc.config = SimpleNamespace(hidden_size=width)
            enc.encoder = nn.Module()
            enc.encoder.layer = nn.ModuleList([Block() for _ in range(depth)])
            enc.gradient_checkpointing_enable = lambda **kwargs: setattr(enc, "checkpoint_kwargs", kwargs)
            return enc

        midnight, phikon = encoder(1536, 40), encoder(1024, 24)
        params = attach_dual_lora(midnight, phikon, strict_attention=False)
        self.assertEqual(sum(p.numel() for p in params), 589824)
        self.assertTrue(all(p.requires_grad and p.dtype == torch.float32 for p in params))
        for enc, tail in ((midnight, 8), (phikon, 6)):
            self.assertEqual(enc.checkpoint_kwargs["gradient_checkpointing_kwargs"], {"use_reentrant": False})
            for i, block in enumerate(enc.encoder.layer):
                selected = i >= len(enc.encoder.layer) - tail
                self.assertEqual(block.gradient_checkpointing, selected)
                self.assertFalse(block.dropout.training)
                attn = block.attention.attention
                self.assertEqual(isinstance(attn.query, LoRALinear), selected)
                self.assertEqual(isinstance(attn.value, LoRALinear), selected)
                self.assertEqual(attn.key.weight.dtype, torch.bfloat16)
                self.assertFalse(attn.key.weight.requires_grad)
        adapter = LoRALinear(nn.Linear(8, 8, dtype=torch.bfloat16), rank=2)
        x = torch.randn(1, 6, 8, dtype=torch.bfloat16)
        q = adapter(x)
        torch.testing.assert_close(q, adapter.base(x))
        out, _ = inverse8_attention(None, q[:, None], x[:, None], x[:, None])
        out.float().square().sum().backward()
        self.assertGreater(adapter.up.weight.grad.norm().item(), 0)

    def test_lora_rgb_batch_readouts_keep_gradients(self):
        class Encoder(nn.Module):
            def __init__(self, width, side):
                super().__init__()
                self.offset = nn.Parameter(torch.zeros((), dtype=torch.bfloat16))
                self.config = SimpleNamespace(num_register_tokens=1)
                self.width, self.side = width, side

            def forward(self, pixel_values):
                base = pixel_values.mean((1, 2, 3)) + self.offset
                tokens = base[:, None, None].expand(-1, 2 + self.side**2, self.width).clone()
                tokens[:, 1] = 100  # Register is excluded from the spatial readout.
                return SimpleNamespace(last_hidden_state=tokens)

        rgb = torch.full((1, 224, 224, 3), 255, dtype=torch.uint8)
        for name, width, grid, output in (("midnight-12k", 1536, 16, 3072), ("phikon-v2", 1024, 14, 1024)):
            enc = Encoder(width, grid)
            features = encode_lora_batch(enc, rgb, name)
            self.assertEqual(tuple(features.shape), (1, output))
            if name == "midnight-12k":
                torch.testing.assert_close(features, torch.ones_like(features))
            features.mean().backward()
            self.assertGreater(enc.offset.grad.item(), 0)


class AffineTests(unittest.TestCase):
    def test_rotated_reflected_sheared_pixels_and_polygon_areas(self):
        yy, xx = np.indices((80, 97), dtype=np.float64)
        image = np.stack((2 * xx + yy, xx - 2 * yy, -xx + yy), axis=-1)
        uv = np.stack(np.meshgrid((np.arange(7) + .5) / 7, (np.arange(5) + .5) / 5), -1)
        polygon = np.array([[.6, .12], [.79, .12], [.79, .3], [.6, .3]])
        for basis in ([[0, -18], [21, 0]], [[-17, 0], [0, 12]], [[17, 6], [4, 12]], [[1, -18], [-21, 6]]):
            with self.subTest(basis=basis):
                matrix = np.eye(3)
                matrix[:2, :2] = basis
                matrix[:2, 2] = [44.5, 39.25]
                xy = transform_points(matrix, uv.reshape(-1, 2)).reshape(5, 7, 2)
                x, y = xy.transpose(2, 0, 1)
                patch, valid = warp_aligned_patch(image, matrix, (5, 7), return_valid=True)
                self.assertTrue(valid.all())
                np.testing.assert_allclose(patch, np.stack((2*x+y, x-2*y, -x+y), -1), rtol=0, atol=1e-12)
                raw_poly = transform_points(matrix, polygon)
                roundtrip = transform_points(np.linalg.inv(matrix), raw_poly)
                self.assertLess(float(np.abs(roundtrip - polygon).max()), 1e-12)
                weights = polygon_token_areas(raw_poly, matrix, 2) / abs(np.linalg.det(basis))
                self.assertLess(float(np.abs(weights - [0, .19*.18, 0, 0]).max()), 1e-6)

    def test_hd_verifies_measured_basis_and_rejects_wrong_frame(self):
        rc = np.indices((8, 10)).reshape(2, -1).T
        affine = np.array([[1.5, 12., 60.], [14., -1., 45.], [0., 0., 1.]])
        xy = transform_points(affine, rc[:, ::-1])
        for candidate in (affine, None):
            verified = verify_hd_lattice_orientation(rc, xy, candidate)
            np.testing.assert_allclose(verified.colrow_to_he, affine, rtol=0, atol=1e-12)
            self.assertLess(verified.p95_error_px, 1e-12)
            self.assertLess(np.linalg.det(verified.basis_xy), 0)
        with self.assertRaisesRegex(ValueError, "center mismatch"):
            verify_hd_lattice_orientation(rc, xy, affine[:, [1, 0, 2]])
        bad = xy.copy()
        bad[:10, 1] += 20
        with self.assertRaisesRegex(ValueError, "center mismatch"):
            verify_hd_lattice_orientation(rc, bad)

    def test_xenium_loader_to_wsi_and_aligned_cache(self):
        import gzip
        import h5py
        from scipy import sparse

        tmp_root = ROOT / "work" / "tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=tmp_root) as temp:
            root = Path(temp)
            with h5py.File(root / "cell_feature_matrix.h5", "w") as h:
                mat = sparse.csc_matrix([[2, 3, 7]])
                h["matrix/barcodes"] = np.array([b"A", b"B", b"missing"])
                h["matrix/features/name"] = np.array([b"G"])
                for name in ("data", "indices", "indptr", "shape"):
                    h[f"matrix/{name}"] = getattr(mat, name)
            with gzip.open(root / "cells.csv.gz", "wt") as stream:
                stream.write("cell_id,x_centroid,y_centroid\nA,0,0\nB,7,2\nmissing,2,2\n")
            with gzip.open(root / "cell_boundaries.csv.gz", "wt") as stream:
                stream.write("cell_id,vertex_x,vertex_y\nA,0,0\nA,1,0\nA,1,1\nA,0,1\n")
                stream.write("B,6.99,1.99\nB,7.01,1.99\nB,7.01,2.01\nB,6.99,2.01\n")
            he_to_morph = np.array([[0., -1., 38.], [-1., .5, 54.], [0., 0., 1.]])
            np.savetxt(root / "sample_he_imagealignment.csv", he_to_morph, delimiter=",")
            yy, xx = np.indices((80, 97))
            rgb = np.stack((2 * xx + yy // 2, xx + yy, 2 * yy), -1).astype(np.uint8)
            path = root / "he.png"
            PILImage.fromarray(rgb).save(path)
            slide = load_xenium_paired_slide(root, wsi_path=path, xenium_um_per_px=1,
                                             grid_size=2, virtual_spot_um=8)
            affine = slide.patch_to_he[0]
            np.testing.assert_allclose(he_to_morph @ affine, np.diag([8., 8., 1.]), rtol=0, atol=1e-12)
            np.testing.assert_allclose(slide.fine_capture_w[:, :2],
                                       np.diag([1., .02**2]) / (1 + .02**2), rtol=0, atol=1e-12)
            np.testing.assert_array_equal(slide.coarse_counts, [[5]])
            self.assertEqual(slide.polygon_exclusions["missing"], 1)
            self.assertLess(slide.validate_capture_nesting(), 1e-12)
            expected = warp_aligned_patch(rgb, affine, 224)

            def stream():
                yield from iter_wsi_patches(path, slide.coarse_xy_px, patch_to_he=slide.patch_to_he)

            np.testing.assert_array_equal(next(stream())[0], expected)
            extractor = FrozenPathologyExtractor("synthetic-virchow2", sketch_width=4, device="cpu")
            kwargs = dict(cache_dir=root, patch_to_he=slide.patch_to_he, wsi_path=path)
            run = extract_multi_encoder_slide([extractor], "fixture", slide.coarse_xy_px, stream, **kwargs)
            self.assertFalse(run[extractor.spec.name]["cache_hit"])
            self.assertTrue(extractor.try_load_cached("fixture", slide.coarse_xy_px, **kwargs)["cache_hit"])
            reflected = slide.patch_to_he.copy()
            reflected[:, :2, 0] *= -1
            kwargs["patch_to_he"] = reflected
            self.assertIsNone(extractor.try_load_cached("fixture", slide.coarse_xy_px, **kwargs))


if __name__ == "__main__":
    unittest.main()
