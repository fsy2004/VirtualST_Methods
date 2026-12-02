"""Unit and end-to-end tests for the Stage S0 server-ready HELIX (B o A) package."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import h5py
import numpy as np
from PIL import Image
from scipy import sparse
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from virtualst.server.datasets import (
    HestSlide,
    build_cell_polygon_capture,
    build_patient_disjoint_splits,
    build_tissue_matched_prior,
    load_visium_hd_slide,
    make_synthetic_s0_suite,
    map_xenium_um_to_he_pixels,
)
from virtualst.server.encoders import (
    FrozenPathologyExtractor,
    OrthonormalSketcher,
    extract_multi_encoder_slide,
    get_encoder_spec,
    resolve_hardware_profile,
    strip_prefix_and_verify,
)
from virtualst.server.models import (
    ServerHELIX_A,
    ServerHELIX_BA_Field,
    SubSpotAnisotropicRefiner,
    build_spatial_graph,
    calibrate_rates_variable_groups,
    evaluate_s0_gates,
    predict_and_calibrate_streaming,
)


class TestServerEncoders(unittest.TestCase):
    def test_register_token_stripping_uni2h_and_virchow2(self):
        rng = np.random.default_rng(7)
        for name, expected_cls_dim in (
            ("midnight-12k", 3072),
            ("phikon-v2", 1024),
            ("uni2-h", 1536),
            ("virchow2", 2560),
            ("kaiko-vitb16", 768),
        ):
            spec = get_encoder_spec(name)
            cls_true = rng.standard_normal((3, 1, spec.embed_dim)).astype(np.float32)
            spatial_true = rng.standard_normal((3, spec.num_spatial_tokens, spec.embed_dim)).astype(np.float32)
            regs_poison = np.full((3, spec.reg_tokens, spec.embed_dim), 1e6, dtype=np.float32)
            raw = np.concatenate((cls_true, regs_poison, spatial_true), axis=1)

            cls_out, spatial_out = strip_prefix_and_verify(raw, spec)
            self.assertEqual(cls_out.shape, (3, expected_cls_dim))
            self.assertEqual(spatial_out.shape, (3, spec.num_spatial_tokens, spec.embed_dim))
            # Verify sentinel poison values in register slots NEVER leak into CLS or spatial tokens.
            self.assertLess(float(np.max(np.abs(cls_out))), 100.0)
            self.assertLess(float(np.max(np.abs(spatial_out))), 100.0)
            np.testing.assert_allclose(spatial_out, spatial_true, atol=1e-6)
            if spec.concat_mean_patch_to_cls:
                np.testing.assert_allclose(cls_out[:, : spec.embed_dim], cls_true[:, 0, :], atol=1e-6)
                np.testing.assert_allclose(cls_out[:, spec.embed_dim :], spatial_true.mean(axis=1), atol=1e-6)

    def test_strip_prefix_rejects_wrong_token_count(self):
        spec = get_encoder_spec("uni2-h")
        bad = np.ones((2, 257, spec.embed_dim), dtype=np.float32)  # forgot 8 registers!
        with self.assertRaises(ValueError):
            strip_prefix_and_verify(bad, spec)

    def test_orthonormal_sketcher_and_atomic_cache_resume(self):
        sketch = OrthonormalSketcher(1536, width=64, seed=42)
        gram = sketch.axes.T @ sketch.axes
        np.testing.assert_allclose(gram, np.eye(64, dtype=np.float32), atol=1e-5)

        rng = np.random.default_rng(11)
        patches = rng.integers(0, 255, size=(6, 224, 224, 3), dtype=np.uint8)
        xy = rng.uniform(0, 1000, size=(6, 2))
        extractor = FrozenPathologyExtractor("synthetic-debug", sketch_width=64, sketch_seed=42)

        calls = {"n": 0}

        def _iter_patches():
            calls["n"] += 1
            yield patches[:3]
            yield patches[3:]

        with tempfile.TemporaryDirectory() as tmp:
            res1 = extractor.extract_or_load_slide("SLIDE_01", xy, _iter_patches, cache_dir=tmp)
            self.assertFalse(res1["cache_hit"])
            self.assertEqual(calls["n"], 1)
            self.assertEqual(res1["cls"].shape, (6, 1536))
            self.assertEqual(res1["tokens"].shape, (6, 256, 64))
            # Check unit RMS of sketched tokens.
            rms = np.sqrt(np.mean(res1["tokens"].astype(np.float32) ** 2, axis=-1))
            np.testing.assert_allclose(rms, np.ones_like(rms), atol=1e-2)

            # Second load MUST hit cache without invoking patch iterator!
            res2 = extractor.extract_or_load_slide("SLIDE_01", xy, _iter_patches, cache_dir=tmp)
            self.assertTrue(res2["cache_hit"])
            self.assertEqual(calls["n"], 1)
            np.testing.assert_array_equal(res1["tokens"], res2["tokens"])

    def test_hardware_profile_and_single_pass_dual_encoder_extraction(self):
        self.assertEqual(resolve_hardware_profile("auto", vram_gb_override=96.0).name, "rtx_pro6000_96gb")
        self.assertEqual(resolve_hardware_profile("auto", vram_gb_override=40.0).name, "a100_40gb")
        self.assertEqual(resolve_hardware_profile("auto", vram_gb_override=24.0).name, "rtx4090_24gb")
        self.assertEqual(resolve_hardware_profile("auto", vram_gb_override=8.0).name, "local_8gb")

        rng = np.random.default_rng(23)
        patches = rng.integers(0, 255, size=(4, 224, 224, 3), dtype=np.uint8)
        xy = rng.uniform(0, 500, size=(4, 2))
        ext_uni = FrozenPathologyExtractor("synthetic-debug", sketch_width=64, sketch_seed=42)
        ext_vir = FrozenPathologyExtractor("synthetic-virchow2", sketch_width=64, sketch_seed=42)

        calls = {"n": 0}

        def _iter_once():
            calls["n"] += 1
            yield patches

        with tempfile.TemporaryDirectory() as tmp:
            out1 = extract_multi_encoder_slide([ext_uni, ext_vir], "DUAL_01", xy, _iter_once, cache_dir=tmp)
            # BOTH encoders extracted in ONE single WSI read pass!
            self.assertEqual(calls["n"], 1)
            self.assertEqual(out1["synthetic-debug"]["cls"].shape, (4, 1536))
            self.assertEqual(out1["synthetic-virchow2"]["cls"].shape, (4, 2560))
            self.assertEqual(out1["synthetic-virchow2"]["tokens"].shape, (4, 256, 64))

            # Second pass hits both caches -> 0 additional WSI reads!
            out2 = extract_multi_encoder_slide([ext_uni, ext_vir], "DUAL_01", xy, _iter_once, cache_dir=tmp)
            self.assertEqual(calls["n"], 1)
            self.assertTrue(out2["synthetic-debug"]["cache_hit"])
            self.assertTrue(out2["synthetic-virchow2"]["cache_hit"])


class TestServerDatasetsAndConservation(unittest.TestCase):
    def test_visium_hd_disk_loader_and_exact_nesting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bin_um, side in ((16, 4), (8, 8)):
                bdir = root / "binned_outputs" / f"square_{bin_um:03d}um"
                (bdir / "spatial").mkdir(parents=True)
                rc = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), axis=-1).reshape(-1, 2)
                bcs = [f"s_{bin_um:03d}um_{r:05d}_{c:05d}-1" for r, c in rc]
                genes = [f"G{i}" for i in range(6)]
                # Deterministic counts: fine = 2 each, coarse = 8 each (exact 4x nesting).
                val = 8 if bin_um == 16 else 2
                mat = sparse.csc_matrix(np.full((len(genes), len(bcs)), val, dtype=np.int32))
                with h5py.File(bdir / "filtered_feature_bc_matrix.h5", "w") as f:
                    g = f.create_group("matrix")
                    g.create_dataset("barcodes", data=np.array(bcs, dtype="S"))
                    feats = g.create_group("features")
                    feats.create_dataset("name", data=np.array(genes, dtype="S"))
                    g.create_dataset("data", data=mat.data)
                    g.create_dataset("indices", data=mat.indices)
                    g.create_dataset("indptr", data=mat.indptr)
                    g.create_dataset("shape", data=np.array(mat.shape, dtype=np.int64))
                lines = ["barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres"]
                for bc, (r, c) in zip(bcs, rc, strict=True):
                    lines.append(f"{bc},1,{r},{c},{r * bin_um + bin_um / 2.0},{c * bin_um + bin_um / 2.0}")
                (bdir / "spatial" / "tissue_positions.csv").write_text("\n".join(lines), encoding="utf-8")

            slide = load_visium_hd_slide(root, coarse_um=16, fine_um=8, top_n_genes=6, grid_size=16)
            self.assertEqual(slide.coarse_counts.shape, (16, 6))
            self.assertEqual(slide.fine_counts.shape, (64, 6))
            self.assertEqual(slide.super_groups.shape, (4, 4))
            self.assertLess(slide.validate_capture_nesting(), 1e-13)

    def test_visium_hd_synthesizes_complete_64um_parents_from_16um_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bdir = root / "binned_outputs" / "square_016um"
            (bdir / "spatial").mkdir(parents=True)
            rc = np.indices((8, 12)).reshape(2, -1).T
            rc = rc[np.any(rc != (7, 7), axis=1)]  # Incomplete parent at (1, 1).
            barcodes = [f"s_016um_{r:05d}_{c:05d}-1" for r, c in rc]
            counts = np.column_stack((400_000_000 + 100 * rc[:, 0] + rc[:, 1], rc.sum(1)))
            mat = sparse.csc_matrix(counts[::-1].T.astype(np.uint32))
            with h5py.File(bdir / "filtered_feature_bc_matrix.h5", "w") as f:
                g = f.create_group("matrix")
                g.create_dataset("barcodes", data=np.array(barcodes[::-1], dtype="S"))
                g.create_dataset("features/name", data=np.array([b"G0", b"G1"]))
                for name, values in (("data", mat.data), ("indices", mat.indices),
                                     ("indptr", mat.indptr), ("shape", mat.shape)):
                    g.create_dataset(name, data=values)
            pitch = 58.425
            xy = 10 + (rc[:, ::-1] + 0.5) * pitch
            lines = ["barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres"]
            lines.extend(f"{bc},1,{r},{c},{y},{x}" for bc, (r, c), (x, y) in zip(barcodes, rc, xy, strict=True))
            (bdir / "spatial" / "tissue_positions.csv").write_text("\n".join(lines), encoding="utf-8")
            (bdir / "spatial" / "scalefactors_json.json").write_text('{"spot_diameter_fullres": 20}', encoding="utf-8")
            wsi = root / "he.png"
            Image.new("RGB", (485, 480)).save(wsi)  # Excludes both parents with column 2.

            slide = load_visium_hd_slide(root, coarse_um=64, fine_um=16, wsi_path=wsi)
            np.testing.assert_array_equal(slide.coarse_grid, [(0, 0), (0, 1), (1, 0)])
            self.assertAlmostEqual(slide.crop_px, 4 * pitch)
            self.assertEqual(slide.coarse_counts.dtype, np.dtype(np.int64))
            np.testing.assert_array_equal(np.bincount(slide.fine_parent), [16, 16, 16])
            for i, parent in enumerate(slide.coarse_grid):
                raw = np.all(rc // 4 == parent, axis=1)
                members = slide.fine_parent == i
                np.testing.assert_array_equal(slide.coarse_counts[i], counts[raw].sum(axis=0))
                np.testing.assert_array_equal(slide.fine_counts[members], counts[raw])
                np.testing.assert_allclose(slide.coarse_xy[i], xy[raw].mean(axis=0))
                for (dr, dc), weight in zip(rc[raw] % 4, slide.fine_capture_w[members], strict=True):
                    expected = np.zeros((16, 16))
                    expected[4 * dr : 4 * (dr + 1), 4 * dc : 4 * (dc + 1)] = 1 / 256
                    np.testing.assert_array_equal(weight.reshape(16, 16), expected)
            self.assertLess(slide.validate_capture_nesting(), 1e-12)

    def test_variable_cell_polygon_capture_and_fp64_calibration_conservation(self):
        rng = np.random.default_rng(19)
        suite = make_synthetic_s0_suite(seed=19)
        xen = suite["xenium"][0]
        self.assertLess(xen.validate_capture_nesting(), 1e-13)

        rates = np.exp(rng.normal(0.0, 0.5, size=(len(xen.coarse_counts), 256, len(xen.genes))))
        for tau in (0.0, 0.35, 0.72, 1.0):
            cal_fine, err = calibrate_rates_variable_groups(
                rates, xen.coarse_quadrature, xen.fine_parent, xen.fine_capture_w, tau
            )
            self.assertEqual(cal_fine.shape, xen.fine_counts.shape)
            self.assertLess(err, 1e-12)

        # Verify official 10x 3x3 Xenium affine H&E pixel alignment round-trip.
        theta = 0.25
        scale = 1.6  # morph_px per he_px
        a_mat = np.array(
            [
                [scale * np.cos(theta), -scale * np.sin(theta), 120.5],
                [scale * np.sin(theta), scale * np.cos(theta), -45.2],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        true_he = np.array([[100.0, 200.0], [500.0, 350.0]], dtype=np.float64)
        morph = (np.column_stack((true_he, np.ones(2))) @ a_mat.T)[:, :2]
        xy_um = morph * 0.2125
        rec_he, crop_px = map_xenium_um_to_he_pixels(xy_um, a_mat, xenium_um_per_px=0.2125, virtual_spot_um=55.0)
        np.testing.assert_allclose(rec_he, true_he, atol=1e-9)
        self.assertAlmostEqual(crop_px, (55.0 / 0.2125) / scale, places=6)

    def test_hest_strict_patient_disjoint_splits_and_prior(self):
        rng = np.random.default_rng(5)
        slides = []
        # Create 10 patients, some with multiple slides, across 2 studies.
        for p in range(10):
            for rep in range(1 + (p % 2)):
                slides.append(
                    HestSlide(
                        slide_id=f"S_{p}_{rep}",
                        study_id=f"ST{p % 2}",
                        patient_id=f"P{p}",
                        organ="Breast",
                        genes=("G0", "G1", "G2", "G3", "G4"),
                        counts=rng.integers(0, 10, size=(12, 5)),
                        xy=rng.uniform(0, 100, size=(12, 2)),
                    )
                )
        splits = build_patient_disjoint_splits(slides, n_folds=5, seed=42)
        self.assertEqual(len(splits), 5)
        seen_held = set()
        for sp in splits:
            tr = {s.unique_patient_key for s in sp.train_slides}
            he = {s.unique_patient_key for s in sp.held_slides}
            self.assertTrue(tr.isdisjoint(he))
            self.assertTrue(seen_held.isdisjoint(he))
            seen_held.update(he)
        self.assertEqual(len(seen_held), 10)

        # Tissue prior check.
        sc = rng.poisson(5.0, size=(80, 5)).astype(np.float32)
        prior = build_tissue_matched_prior((("G0", "G1", "G2", "G3", "G4"), sc), ("G0", "G1", "G2", "G3", "G4"), n_components=4)
        self.assertEqual(prior.embeddings.shape, (5, 4))
        norms = np.linalg.norm(prior.embeddings, axis=1)
        np.testing.assert_allclose(norms, np.ones(5), atol=1e-5)


class TestServerModelsAndEndToEnd(unittest.TestCase):
    def test_subspot_refiner_starts_at_identity_with_connected_gradients(self):
        generator = torch.Generator().manual_seed(42)
        for side in (14, 16):
            with self.subTest(side=side):
                layer = SubSpotAnisotropicRefiner()
                tokens = torch.randn(2, side**2, 8, generator=generator, requires_grad=True)
                refined = layer(tokens)
                torch.testing.assert_close(refined, tokens, atol=0, rtol=0)
                refined.square().mean().backward()
                torch.testing.assert_close(tokens.grad, 2 * tokens.detach() / tokens.numel())
                self.assertTrue(torch.isfinite(layer.residual_scale.grad))
                self.assertNotEqual(float(layer.residual_scale.grad), 0.0)

                with torch.no_grad():
                    layer.residual_scale.fill_(1.0)
                    edge = torch.ones((2, side, side, 1))
                    edge[0, :, side // 2 :] = 3.0   # Same direction: strong diffusion.
                    edge[1, :, side // 2 :] = -1.0  # Opposing direction: gated boundary.
                    diff = (layer(edge.flatten(1, 2)).reshape_as(edge) - edge).abs()
                    self.assertGreater(diff[0].max(), 50 * diff[1].max())

    def test_server_helix_a_multi_encoder_dims_and_ri_ablation(self):
        suite = make_synthetic_s0_suite(seed=42)
        slide = suite["hest_slides"][0]
        prior = torch.as_tensor(suite["tissue_prior"].embeddings, dtype=torch.float32)
        graph = build_spatial_graph(slide.tokens, slide.xy)
        tokens = torch.as_tensor(slide.tokens, dtype=torch.float32)

        for cls_dim in (1536, 2560):
            cls_t = torch.randn(len(tokens), cls_dim)
            torch.manual_seed(0)
            m_so8 = ServerHELIX_A(prior.shape[1], n_seen=32, cls_dim=cls_dim, identity_maps=False)
            torch.manual_seed(0)
            m_ri = ServerHELIX_A(prior.shape[1], n_seen=32, cls_dim=cls_dim, identity_maps=True)
            self.assertIsNotNone(m_so8.transport.restriction)
            self.assertIsNone(m_ri.transport.restriction)
            # Common weights MUST initialize identically between SO(8) and R=I ablation.
            torch.testing.assert_close(m_so8.encoder.cls.weight, m_ri.encoder.cls.weight)

            masked = torch.zeros(len(tokens), dtype=torch.bool)
            masked[::4] = True
            out, aux = m_so8(tokens, cls_t, graph, prior, masked)
            self.assertEqual(out.log_cpm.shape, (len(tokens), 44))
            loss = out.log_cpm[:, :32].pow(2).mean() + aux
            loss.backward()
            self.assertIsNotNone(m_so8.transport.restriction[0].weight.grad)

    def test_server_helix_ba_all_arms_256_tokens(self):
        suite = make_synthetic_s0_suite(seed=42)
        vhd = suite["visium_hd"][0]
        tokens = torch.as_tensor(vhd.coarse_tokens, dtype=torch.float32)
        cls_t = torch.as_tensor(vhd.coarse_cls, dtype=torch.float32)
        graph = build_spatial_graph(vhd.coarse_tokens, vhd.coarse_xy)
        fourier = torch.randn(len(tokens), 256, 32)
        scale = np.maximum(vhd.coarse_counts.mean(axis=0), 1e-3).astype(np.float32)
        protos = np.full((6, len(vhd.genes)), 1.0 / len(vhd.genes), dtype=np.float32)

        for arm in ServerHELIX_BA_Field.ARMS:
            model = ServerHELIX_BA_Field(arm, scale, cls_dim=1536, token_dim=64, prototypes=protos)
            rates = model(tokens, cls_t, fourier, graph)
            self.assertEqual(rates.shape, (len(tokens), 256, len(vhd.genes)))
            self.assertTrue(torch.isfinite(rates).all())
            rates.mean().backward()

        # Verify exact 2-hop spatial-tile streaming calibration matches full-slide calibration!
        model = ServerHELIX_BA_Field("HELIX_BA_FreeHead", scale, cls_dim=1536, token_dim=64)
        model.eval()
        with torch.no_grad():
            full_rates = model(tokens, cls_t, fourier, graph).double().numpy()
        cal_full, err_full = calibrate_rates_variable_groups(
            full_rates, vhd.coarse_quadrature, vhd.fine_parent, vhd.fine_capture_w, tau=0.45
        )
        cal_stream, err_stream = predict_and_calibrate_streaming(
            model,
            vhd.coarse_tokens,
            vhd.coarse_cls,
            fourier.numpy(),
            graph,
            vhd.coarse_xy,
            vhd.coarse_quadrature,
            vhd.fine_parent,
            vhd.fine_capture_w,
            tau=0.45,
            device=torch.device("cpu"),
            tile_size=16,  # force multiple spatial tiles with 2-hop halos!
        )
        self.assertLess(err_full, 1e-12)
        self.assertLess(err_stream, 1e-12)
        np.testing.assert_allclose(cal_stream, cal_full, rtol=1e-4, atol=1e-4)

    def test_s0_gate_evaluator_pass_and_fail(self):
        passing = {
            "s0_a_visium_hd": {
                "Uniform_Split": {"within_pcc": 0.0, "within_rmse": 0.50, "top8_pcc": 0.0, "capture_err": 0.0},
                "iStar_Style_SumMIL": {"within_pcc": 0.20, "within_rmse": 0.45, "top8_pcc": 0.10, "capture_err": 1e-15},
                "DeepSpot_Style_CoarseAgg": {"within_pcc": 0.21, "within_rmse": 0.44, "top8_pcc": 0.11, "capture_err": 1e-15},
                "HELIX_BA_OrthProto": {"within_pcc": 0.25, "within_rmse": 0.41, "top8_pcc": 0.15, "capture_err": 2e-15},
            },
            "s0_b_xenium": {
                "Uniform_Split": {"within_pcc": 0.0, "within_rmse": 0.60, "top8_pcc": 0.0, "capture_err": 0.0},
                "iStar_Style_SumMIL": {"within_pcc": 0.15, "within_rmse": 0.55, "top8_pcc": 0.09, "capture_err": 1e-15},
                "DeepSpot_Style_CoarseAgg": {"within_pcc": 0.16, "within_rmse": 0.54, "top8_pcc": 0.10, "capture_err": 1e-15},
                "HELIX_BA_FreeHead": {"within_pcc": 0.20, "within_rmse": 0.50, "top8_pcc": 0.14, "capture_err": 3e-15},
            },
            "s0_c_hest": {
                "DeepSpot": {"e2_edge_r": 0.25, "e3_unseen_pcc": 0.08, "e4_mantel_r": 0.24},
                "HELIX_A_IdentityMaps": {"e2_edge_r": 0.26, "e3_unseen_pcc": 0.10, "e4_mantel_r": 0.27},
                "HELIX_A_SO8": {"e2_edge_r": 0.29, "e3_unseen_pcc": 0.12, "e4_mantel_r": 0.30},
            },
        }
        v_pass = evaluate_s0_gates(passing)
        self.assertTrue(v_pass.overall_go_to_s1)

        # Break R=I ablation -> Gate S0-2 MUST fail.
        failing = json.loads(json.dumps(passing))
        failing["s0_c_hest"]["HELIX_A_IdentityMaps"]["e2_edge_r"] = 0.31
        v_fail = evaluate_s0_gates(failing)
        self.assertFalse(v_fail.gate_s0_2_hest_uni2h)
        self.assertFalse(v_fail.overall_go_to_s1)

    def test_preflight_and_s0_synthetic_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            pre_json = Path(tmp) / "preflight.json"
            p1 = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "17_server_s0_preflight.py"),
                 "--skip-hf-network", "--cache-dir", tmp, "--json-out", str(pre_json)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p1.returncode, 0, msg=p1.stderr)
            self.assertTrue(pre_json.exists())

            out_prefix = Path(tmp) / "s0_syn"
            p2 = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "17_server_s0_lockin.py"),
                 "--dry-run-synthetic", "--profile", "local", "--gpu-workers", "2",
                 "--epochs-sr", "3", "--epochs-hest", "3",
                 "--cache-dir", tmp, "--out-prefix", str(out_prefix), "--resume"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p2.returncode, 0, msg=p2.stdout + "\n" + p2.stderr)
            self.assertTrue(out_prefix.with_suffix(".json").exists())
            self.assertTrue(out_prefix.with_suffix(".md").exists())
            payload = json.loads(out_prefix.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(payload["gpu_workers"], 2)
            self.assertIn("s0_a_visium_hd", payload)
            self.assertIn("s0_b_xenium", payload)
            self.assertIn("s0_c_hest", payload)
            self.assertIn("verdict", payload)
            for arm in ("iStar_Style_SumMIL", "DeepSpot_Style_CoarseAgg", "HELIX_BA_FreeHead", "HELIX_BA_OrthProto"):
                self.assertLess(payload["s0_a_visium_hd"][arm]["capture_err"], 1e-12)
                self.assertLess(payload["s0_b_xenium"][arm]["capture_err"], 1e-12)
            for key in ("s0_a_visium_hd", "s0_b_xenium"):
                self.assertEqual(payload[key]["Uniform_Split"]["tau"], 0.0)
                self.assertEqual(payload[key]["Uniform_Split"]["within_rmse"],
                                 payload[key]["DeepSpot_Style_CoarseAgg"]["tau0_within_rmse"])
            for metrics in payload["s0_c_hest"].values():
                self.assertTrue(np.isfinite(list(metrics.values())).all())

            # Verify --resume reloads all cached tasks cleanly without re-running!
            p3 = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "17_server_s0_lockin.py"),
                 "--dry-run-synthetic", "--profile", "local", "--gpu-workers", "2",
                 "--epochs-sr", "3", "--epochs-hest", "3",
                 "--cache-dir", tmp, "--out-prefix", str(out_prefix), "--resume"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p3.returncode, 0, msg=p3.stdout + "\n" + p3.stderr)
            payload_resumed = json.loads(out_prefix.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(payload_resumed["s0_a_visium_hd"], payload["s0_a_visium_hd"])
            self.assertEqual(payload_resumed["s0_c_hest"], payload["s0_c_hest"])


if __name__ == "__main__":
    unittest.main()
