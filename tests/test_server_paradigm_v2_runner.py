"""End-to-end contracts for the cloud runner and the persisted result schema."""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/30_server_paradigm_v2_unified.py"
SPEC = importlib.util.spec_from_file_location("server_paradigm_v2_runner", SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)

REQUIRED = ("numpy", "torch", "scipy", "shapely", "h5py", "anndata", "pandas", "sklearn", "pyarrow", "tifffile")
MISSING = [m for m in REQUIRED if importlib.util.find_spec(m) is None]


def load_report(path):
    def reject_nonfinite(token):
        raise ValueError(f"Invalid JSON numeric literal {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonfinite)


class SourceChecks(unittest.TestCase):
    @unittest.skipIf("numpy" in MISSING, "NumPy required for integer coordinates")
    def test_integer_coordinate_knn_matches_stable_dense_order(self):
        import numpy as np

        grid = np.indices((19, 17)).reshape(2, -1).T
        delta = grid[:, None] - grid
        distances = np.square(delta).sum(2).astype(float)
        np.fill_diagonal(distances, np.inf)
        expected = np.argsort(distances, axis=1, kind="stable")[:, :6]
        with patch.object(runner, "np", np, create=True):
            np.testing.assert_array_equal(runner.knn(grid, 6), expected)

    @unittest.skipIf("numpy" in MISSING, "NumPy required for spatial block scoring")
    def test_parent_scores_pool_observations_within_each_block(self):
        import numpy as np

        with patch.object(runner, "np", np, create=True):
            accumulator = runner.ParentScores(3)
            accumulator.add("Within_PCC", np.array([[.1, .8], [.4, .6], [.9, .2]]),
                            np.array([[True, False], [True, True], [True, False]]), np.array([0, 0, 1]))
            accumulator.add("Within_PCC", np.array([[.3, .9]]), np.array([[True, False]]), np.array([1]))
            self.assertAlmostEqual(accumulator.block_summary(0)["Within_PCC"], 1.1 / 3)
            self.assertAlmostEqual(accumulator.block_summary(1)["Within_PCC"], .6)
            self.assertIsNone(accumulator.block_summary(2)["Within_PCC"])
            self.assertEqual(accumulator.weights["Within_PCC"], 5)

    def test_compile_without_repository_artifacts(self):
        files = (SCRIPT, Path(__file__))
        for file in files:
            with self.subTest(file=file.name):
                source = file.read_text(encoding="utf-8")
                compile(source, str(file), "exec")
                for line in source.splitlines():
                    self.assertEqual(line, line.rstrip())
        if (REPO / ".git").exists():
            proc = subprocess.run(["git", "diff", "--check", "--", *map(str, files)], cwd=REPO,
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_cli_defaults_and_patient_guard(self):
        args = runner.arguments([])
        self.assertEqual((args.stage, args.device, args.seed, args.max_hd_parents), ("preflight", "auto", 2026, 0))
        self.assertEqual(args.work_root, REPO / "work/tmp")
        self.assertEqual(args.data_root, REPO.parent)
        runner.assert_disjoint(["patient-1"], ["patient-2"])
        with self.assertRaisesRegex(ValueError, "Patient leakage"):
            runner.assert_disjoint(["patient-1", "patient-2"], ["patient-2"])

    def test_preflight_fails_cleanly_for_unavailable_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            command = [sys.executable, "-B", str(SCRIPT), "--device", "cpu",
                       "--output-dir", str(output), "--work-root", str(root / "missing"),
                       "--data-root", str(root)]
            proc = subprocess.run(command, cwd=REPO, capture_output=True, text=True, encoding="utf-8",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=30)
            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            probe = load_report(output / "preflight.json")
            self.assertEqual(probe["status"], "failed")
            self.assertTrue(any(not issue["optional"] for issue in probe["issues"]))
            self.assertNotIn("Traceback", proc.stderr)
            self.assertTrue((output / "REPORT.md").is_file())
            self.assertEqual(load_report(output / "benchmark.json")["stages"], {})

    @unittest.skipIf(any(dep in MISSING for dep in ("numpy", "scipy")), "NumPy and SciPy required")
    def test_paired_comparison_and_report(self):
        pairs = {}
        for n, delta in enumerate((1., 2., -3., 4., float("nan"))):
            pairs[str(n)] = {runner.SPOT_FIELD: {"total_mse": 10 + delta, "ARI": .5, "NMI": None},
                             "DualFM_Ridge": {"total_mse": 10., "ARI": .5, "NMI": .6}}
        pairs["missing"] = {"DualFM_Ridge": {"total_mse": 11.}}
        stats = runner.paired_comparison(pairs, runner.SPOT_FIELD, "DualFM_Ridge",
                                         ("total_mse", "ARI", "NMI"), {"total_mse"}, 17, 200)
        row = stats["total_mse"]
        self.assertEqual((row["mean_delta"], row["wins"], row["ties"], row["losses"], row["n"]),
                         (1., 1, 0, 3, 4))
        self.assertLessEqual(row["ci95"][0], row["mean_delta"])
        self.assertGreaterEqual(row["ci95"][1], row["mean_delta"])
        self.assertEqual(row["p_value"], .625)
        self.assertEqual((stats["ARI"]["ties"], stats["ARI"]["ci95"], stats["ARI"]["p_value"]), (5, [0., 0.], None))
        self.assertEqual((stats["NMI"]["n"], stats["NMI"]["ci95"], stats["NMI"]["p_value"]), (0, None, None))
        reversed_order = dict(reversed(list(pairs.items())))
        self.assertEqual(stats, runner.paired_comparison(reversed_order, runner.SPOT_FIELD, "DualFM_Ridge",
                         ("total_mse", "ARI", "NMI"), {"total_mse"}, 17, 200))
        rendered = runner.render_report({"status": "complete", "elapsed_s": 0.,
            "provenance": {"commit": "fixture", "seed": 17, "synthetic": True}, "preflight": {"issues": []},
            "stages": {"spot_pareto": {"elapsed_s": 0., "cohorts": {"P08": {
                "donors": 5, "macro": {}, "same_split_archive": {}, "pareto_front": [],
                "paired_stats": {"DualFM_Ridge": stats}}}}}})
        self.assertIn("| Baseline | Metric | Mean Δ | 95% CI | Wilcoxon p | Wins/N | Ties | Losses |", rendered)
        self.assertIn("| 0.625 | 1/4 | 0 | 3 |", rendered)


@unittest.skipIf(MISSING, "Missing runner dependencies: " + ", ".join(MISSING))
class RunnerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runner.imports()

    def test_real_seed42_folds_and_archive_index_base(self):
        from virtualst.baselines.models import grouped_folds

        # Duplicate section identities for each patient to ensure the fold uses the group.
        patients = [s for row in load_report(REPO / "results/server_copir_dualfm_v2.json")["folds"]
                    for s in row["held_patients"]]
        slides = [SimpleNamespace(patient=donor, name=f"{donor}_{index}")
                  for donor in patients for index in range(2)]
        records = [{"fold": i, "train_patients": fit, "held_patients": held}
                   for i, (fit, held) in enumerate(grouped_folds(patients, 5, 42), 1)]
        parts = runner.partition_spots(slides, records)
        checked = []
        for fit, held in parts:
            self.assertTrue({s.patient for s in fit}.isdisjoint({s.patient for s in held}))
            checked.extend(s.name for s in held)
        self.assertCountEqual(checked, [s.name for s in slides])
        archive = load_report(REPO / "results/server_copir_dualfm_v2.json")
        self.assertEqual(parts, runner.partition_spots(slides, archive["folds"], first_fold=0))
        job2 = load_report(REPO / "results/server_dualfm_multiscale_v1.json")
        self.assertEqual(parts, runner.partition_spots(slides, job2["folds"]))
        self.assertEqual([row["panel"] for row in archive["folds"]], [row["panel"] for row in job2["folds"]])
        self.assertEqual(archive["external_refit"]["panel"], job2["external_refit"]["panel"])
        self.assertTrue(set(job2["scores"]["STNet"]["macro"]).issubset(runner.REFERENCES))
        broken = [dict(row) for row in records]
        broken[0]["train_patients"] = [*broken[0]["train_patients"], broken[0]["held_patients"][0]]
        with self.assertRaisesRegex(ValueError, "split differs"):
            runner.partition_spots(slides, broken)

    def test_spot_destaining_and_integer_coordinate_regression(self):
        np, torch = runner.np, runner.torch
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = runner.arguments(["--smoke-synthetic", "--work-root", str(root)])
            runner.make_synthetic(args, ("spot_pareto",))
            work = root / "dualfm_multiscale"
            slides, optical = {}, {}
            for cohort in ("STNet", "P08", "Meylan"):
                names = ("STfixture0", "STfixture1", "STfixture2") if cohort == "STNet" else runner.EXTERNAL[cohort][:1]
                for name in names:
                    slide, _ = runner.spot_slide(work, cohort, name, smoke=True)
                    slides[name] = slide
                    optical[name] = runner.spot_features(slide, args)
                    if cohort != "STNet":
                        self.assertEqual(slide.xy.dtype, np.int64)
                        np.testing.assert_array_equal(runner.knn(slide.xy, 6), runner.knn(slide.xy.astype(float), 6))
            query = slides[runner.EXTERNAL["Meylan"][0]]
            summaries = []
            for encoder in runner.ENCODERS:
                cache = np.load(work / "features" / query.cohort / query.name / f"{encoder}.npy")
                summaries.extend(block.reshape(len(cache), -1) for block in
                                 (cache[:, :, :, 0], cache[:, :, :, 1:17].mean(axis=3), cache[:, :, :, 17]))
                if encoder == "midnight":
                    np.testing.assert_array_equal(optical[query.name][1], cache[:, 0, 1, 0].astype(np.float32))
            features = optical[query.name][0]
            self.assertEqual((features.dtype, features.device.type), (torch.float16, "cpu"))
            np.testing.assert_array_equal(features.numpy(), np.concatenate(summaries, axis=1))
            fit = [slides[f"STfixture{i}"] for i in range(3)]
            queries = [slides[runner.EXTERNAL[c][0]] for c in ("P08", "Meylan")]
            all_slides = [*fit, *queries]
            means = runner.spot_feature_means(all_slides, optical, "cpu")
            data = runner.source_graphs(fit, queries, optical, means)
            xs, weights = runner.spot_pca(fit, queries, data, max_dim=5, seed=19)
            changed = dict(optical)
            for slide in queries:
                raw, morph = optical[slide.name]
                changed[slide.name] = (raw.float() + torch.linspace(-2., 2., raw.shape[1]),
                                       morph + np.linspace(-2., 2., morph.shape[1], dtype=np.float32))
            changed_means = runner.spot_feature_means(all_slides, changed, "cpu")
            shifted = runner.source_graphs(fit, queries, changed, changed_means)
            xs_changed, _ = runner.spot_pca(fit, queries, shifted, max_dim=5, seed=19)
            for slide in fit:
                torch.testing.assert_close(xs[slide.name], xs_changed[slide.name], atol=0, rtol=0)
            torch.testing.assert_close(data.scale, shifted.scale, atol=0, rtol=0)
            for slide in queries:
                n = slide.name
                self.assertFalse(torch.allclose(means[n], changed_means[n]))
                self.assertEqual(xs[n].shape[1], 5)
                torch.testing.assert_close(xs[n], xs_changed[n], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(data.kernels[n].to_dense(), shifted.kernels[n].to_dense())
                for component in ("within", "low", "high"):
                    a = torch.cat([z for _, z in data.blocks(n, component)], dim=1)
                    b = torch.cat([z for _, z in shifted.blocks(n, component)], dim=1)
                    self.assertEqual(a.shape[1], optical[n][0].shape[1])
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
            source = torch.cat([xs[s.name] for s in fit])
            torch.testing.assert_close((source * weights).sum(0) / weights.sum(), source.new_zeros(5), atol=1e-6, rtol=0)
            torch.testing.assert_close((source.square() * weights).sum(0) / weights.sum(), source.new_ones(5))

    def test_full_width_rkhs_matches_dense_gram_and_exactly_nests_dualfm_ridge(self):
        np, torch = runner.np, runner.torch
        rng = torch.Generator().manual_seed(2026)
        width = runner.FEATURE_CHUNK + 3
        fit = [SimpleNamespace(name=f"s{i}", patient=donor, physical=np.array([[0, 0], [1, 0], [0, 1]]))
               for i, donor in enumerate(("a", "a", "b"))]
        q = SimpleNamespace(name="q", patient="q", physical=fit[0].physical)
        optical = {s.name: (torch.randn(3, width, generator=rng).half(),
                            torch.randn(3, 4, generator=rng).numpy()) for s in (*fit, q)}
        means = runner.spot_feature_means([*fit, q], optical, "cpu")
        data = runner.source_graphs(fit, [q], optical, means)
        y = {s.name: torch.rand(3, 2, generator=rng) for s in fit}
        within = runner.within_targets(fit, y)
        weights = [(mass / 3) ** .5 for mass in (.25, .25, .5)]
        rhs = torch.cat([within[s.name].double() * w for s, w in zip(fit, weights)])
        grams, crosses = {}, {}
        for component in ("within", "low", "high"):
            rows = {s.name: torch.cat([z for _, z in data.blocks(s.name, component)], dim=1)
                    for s in (*fit, q)}
            weighted_x = torch.cat([(rows[s.name] * w).half().double() for s, w in zip(fit, weights)])
            grams[component] = weighted_x @ weighted_x.T / width
            crosses[component] = rows[q.name].half().double() @ weighted_x.T / width
        ridge_key = (.01, 0., 0.)
        settings = (ridge_key, (.1, 0., 0.), (.01, .5, .5), (.1, 1., .5))
        with patch.object(runner, "channel_average_gram", wraps=runner.channel_average_gram) as gram_fn:
            path, _ = runner.multiscale_path(fit, [q], data, within, settings)
        self.assertEqual(gram_fn.call_count, 6)  # Three train Grams and three query Grams.
        for alpha, low, high in settings:
            gram = grams["within"] + low * grams["low"] + high * grams["high"]
            cross = crosses["within"] + low * crosses["low"] + high * crosses["high"]
            expected = cross @ torch.linalg.solve(gram + alpha * torch.eye(len(gram), dtype=gram.dtype), rhs)
            torch.testing.assert_close(path[alpha, low, high][q.name].double(), expected, atol=1e-6, rtol=0)
        ridge, _ = runner.multiscale_path(fit, [q], data, within, (ridge_key,))
        mean, shifts = runner.spot_level_path(fit, [q], means, y, (.01,))
        level = mean + shifts[.01][q.name]
        torch.testing.assert_close(level + ridge[ridge_key][q.name], level + path[ridge_key][q.name],
                                   atol=1e-6, rtol=0)

    def test_e3_matched_46080_width_and_descriptor_control(self):
        np, torch = runner.np, runner.torch
        rng = torch.Generator().manual_seed(41)
        coords = np.array([[0., 0.], [0., 100.], [100., 0.], [100., 100.]])
        fit = [SimpleNamespace(name=n, patient=n, physical=coords) for n in ("a", "b")]
        q = SimpleNamespace(name="q", patient="q", physical=coords)
        optical = {s.name: (torch.randn(4, 46080, generator=rng).half(),
                            torch.randn(4, 5, generator=rng).numpy()) for s in (*fit, q)}
        means = runner.spot_feature_means([*fit, q], optical, "cpu")
        data = runner.source_graphs(fit, [q], optical, means)
        descriptor = torch.randn(9, 3, generator=rng)
        seen = np.arange(len(descriptor)) % 2 == 0
        targets = {s.name: torch.rand(4, int(seen.sum()), generator=rng) for s in fit}
        linear, field = (.01, 0., 0.), (.01, .5, .5)
        with (patch.object(runner, "spot_pca", side_effect=AssertionError("PCA used by E3 RKHS")),
              patch.object(runner, "rkhs_rows", wraps=runner.rkhs_rows) as packing):
            mean, programs, projection, _ = runner.e3_rkhs_paths(fit, [q], data, targets, descriptor[seen], (linear, field))
        self.assertEqual(len(data.scale), 46080)
        self.assertEqual([call.args[2] for call in packing.call_args_list], ["within", "low", "high"] * 2)
        for call in packing.call_args_list:
            self.assertIs(call.args[1], data)
        centered = {n: y @ projection.T for n, y in runner.within_targets(fit, targets).items()}
        ridge, _ = runner.multiscale_path(fit, [q], data, centered, (linear,))
        torch.testing.assert_close(programs[linear][q.name], ridge[linear][q.name], atol=0, rtol=0)
        shuffled, permutation = runner.shuffled_e3_descriptors(descriptor, seen, seed=42)
        self.assertCountEqual(permutation, np.flatnonzero(~seen))
        self.assertNotEqual(permutation, np.flatnonzero(~seen).tolist())
        self.assertEqual(permutation, runner.shuffled_e3_descriptors(descriptor, seen, seed=42)[1])
        torch.testing.assert_close(shuffled[seen], descriptor[seen], atol=0, rtol=0)
        torch.testing.assert_close(shuffled[~seen], descriptor[permutation], atol=0, rtol=0)
        original = runner.query_e3_program(programs[field][q.name], mean, descriptor)
        control = runner.query_e3_program(programs[field][q.name], mean, shuffled)
        torch.testing.assert_close(control[:, seen], original[:, seen], atol=0, rtol=0)
        torch.testing.assert_close(control[:, ~seen], original[:, permutation], atol=1e-6, rtol=0)

    def test_e3_readout_is_invariant_across_gene_block_boundary(self):
        torch = runner.torch
        rng = torch.Generator().manual_seed(2026)
        within = torch.randn(12, 7, generator=rng)
        bias = torch.randn(7, generator=rng)
        descriptor = torch.randn(113, 7, generator=rng)
        pred = runner.query_e3_program(within, bias, descriptor[:63])
        expanded = runner.query_e3_program(within, bias, descriptor)
        torch.testing.assert_close(pred, expanded[:, :63], atol=0, rtol=0)

    def test_highres_full_width_and_allocation_calibration_match_prediction(self):
        np, torch = runner.np, runner.torch
        rng = np.random.default_rng(7)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            summaries = []
            for encoder, width in zip(runner.ENCODERS, runner.WIDTHS):
                cls = rng.normal(size=(4, width)).astype(np.float16)
                tokens = rng.normal(size=(4, 2, 2, 64)).astype(np.float16)
                np.save(path / f"{encoder}_cls.npy", cls)
                np.save(path / f"{encoder}_tokens.npy", tokens)
                spatial = tokens.astype(np.float32).reshape(4, 4, 64)
                summaries.extend([cls, spatial.mean(1), spatial.std(1)])
            features = runner.highres_features(SimpleNamespace(path=path, name="test"), "cpu")
        self.assertEqual((features.shape, features.dtype), ((4, 2816), torch.float32))
        np.testing.assert_array_equal(features.numpy(), np.concatenate(summaries, axis=1))
        x = features[:, :8].reshape(2, 2, 8).contiguous()
        u = x.new_tensor([[.2, -.4], [.1, .2], [-.3, .5]])
        root = x.new_tensor([.8, 1., .9]), x.new_full((8, 3), .05)
        models = runner.allocation_models(8, 3, u, x.device, xenium=False)
        candidate = models[runner.ALLOCATION_FIELD]
        anchors = torch.ones(len(u), dtype=torch.bool)
        counts = x.new_tensor([[[2, 1, 7], [0, 3, 1]], [[1, 2, 2], [1, 0, 3]]]).double()
        with torch.no_grad():
            candidate.budget_head[-1].weight.fill_(.1)
            # Make the seen-gene contribution observable so parity includes it.
            seen_parameters = list(candidate.seen_residual_head.parameters())
            seen_parameters[-2].fill_(.02)
            seen_index = torch.arange(len(u))
            base_area = torch.ones(x.shape[:2], dtype=torch.float64)
            effective_area = base_area * candidate.budget_head(x).squeeze(-1).double().exp()
            for use_prior in (False, True):
                prior = runner.optical_prior(root, x) if use_prior else None
                logits = candidate.compute_raw_logits(x, u, anchors, local_prior_logits=prior,
                                                      seen_gene_index=seen_index)
                for temp, relax in ((0., 0.), (0., 1.), (.25, .25), (.5, 0.), (.75, .5), (1., 1.)):
                    estimates, mass, local = runner.highres_predictions(
                        models, root, x, u, temp, relax, use_optical_prior=use_prior)
                    if use_prior:
                        torch.testing.assert_close(local, prior)
                    else:
                        self.assertIsNone(local)
                    _, _, nll = runner.pg.alpha_balanced_field.calibrate_allocation_hyperparams(
                        counts, mass, logits, effective_area, anchors, temp_grid=(temp,),
                        relaxation_grid=(relax,), scale_area_with_temp=True)
                    pred = estimates[runner.ALLOCATION_FIELD]
                    torch.testing.assert_close(pred.sum(1), mass)
                    probabilities = (pred / mass[:, None]).mT
                    multinomial = torch.distributions.Multinomial(probs=probabilities, validate_args=False)
                    measured = -multinomial.log_prob(counts.mT).sum(1).mean()
                    self.assertLess(abs(nll - measured.item()), 1e-12)

            # Xenium calibration pools different observed sibling counts in a single grid search.
            children = np.array([[0, 1], [2, 3]])
            pixels = x.flatten(0, 1)
            groups = [(pixels, children, counts, np.array([True, False])),
                      (pixels, children[:, :1], counts[:, :1], np.array([False, True]))]
            t, r, nll, parents = runner.calibrate_highres(
                candidate, root, u, groups, 0., 1., False, (0., .5, 1.), (0., .5, 1.))
            self.assertEqual(parents, 2)
            predictions, mass, _ = runner.highres_predictions(models, root, x[1:], u, t, r)
            probs = (predictions[runner.ALLOCATION_FIELD] / mass[:, None]).mT
            multinomial = torch.distributions.Multinomial(probs=probs, validate_args=False)
            measured = -multinomial.log_prob(counts[1:].mT).sum().item() / parents
            self.assertLess(abs(nll - measured), 1e-12)

    def test_native_index_and_coarse_counts_have_identical_mass(self):
        np = runner.np
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.h5"
            genes = ["ENSG01", "ENSG02", "ENSG03"]
            values = np.arange(24).reshape(8, 3)
            runner.write_tenx(path, np.arange(8).astype(str), genes, values)
            native = SimpleNamespace(matrix=path, indices=np.repeat(np.arange(4), 2), genes=np.asarray(genes))
            panel = ["ENSG03", "absent", "ENSG01"]
            fine, availability = runner.native_panel_counts(native, panel, np.arange(4), 4)
            coarse, _ = runner.native_panel_counts(native, panel, np.array([0, 0, 1, 1]), 2)
            np.testing.assert_array_equal(coarse, fine.reshape(2, 2, 3).sum(1))
            np.testing.assert_array_equal(availability, [True, False, True])
            np.testing.assert_array_equal(coarse[:, [0, 2]], values.reshape(2, 4, 3).sum(1)[:, [2, 0]])
        grid = np.indices((8, 8)).reshape(2, -1).T
        grid = grid[np.random.default_rng(7).permutation(len(grid))]
        roots, children = runner.groups_on_grid(grid, complete=True)[16]
        np.testing.assert_array_equal(grid[children] // 4, np.broadcast_to(roots[:, None], (4, 16, 2)))

    def test_optional_11mm_omission_preserves_other_cohorts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = runner.arguments(["--stage", "highres_p1", "--device", "cpu", "--smoke-synthetic",
                                     "--work-root", str(root / "work/tmp"), "--data-root", str(root)])
            runner.make_synthetic(args, ("highres_p1",))
            receipt = runner.read_json(args.work_root / "job3/highres/visium_hd_11mm_tma/receipt.json")
            runner.data_path(args, receipt["matrix"]).unlink()
            report, state = runner.preflight(args, ("highres_p1",))
            self.assertEqual(set(state.highres), set(runner.HD[:-1] + runner.XENIUM))
            self.assertEqual(len(report["issues"]), 1, report)
            self.assertTrue(report["issues"][0]["optional"])
            self.assertIn("filtered_feature_bc_matrix.h5", report["issues"][0]["error"])

    def numeric(self, mapping, keys):
        for key in keys:
            self.assertIsInstance(mapping[key], (float, int), (key, mapping))
            self.assertTrue(math.isfinite(mapping[key]), (key, mapping))

    def assert_smoke(self, device):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "result"
            env = dict(os.environ)
            env.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            command = [sys.executable, "-B", str(SCRIPT), "--stage", "all", "--smoke-synthetic",
                       "--device", device, "--output-dir", str(output)]
            proc = subprocess.run(command, cwd=REPO, capture_output=True, text=True, encoding="utf-8",
                                  env={**env, "PYTHONIOENCODING": "utf-8"}, timeout=120)
            report_path = output / "benchmark.json"
            message = proc.stdout + proc.stderr
            if report_path.exists():
                diagnosis = load_report(report_path)
                message += repr({k: row.get("errors") for k, row in diagnosis["stages"].items()})
            self.assertEqual(proc.returncode, 0, message)
            report = load_report(report_path)
            self.assertEqual(report["status"], "complete", message)
            self.assertEqual(report["preflight"]["status"], "complete")
            self.assertEqual(report["preflight"]["issues"], [])
            self.assertEqual(report["preflight"]["device"], "cpu" if device == "cpu" else "cuda:0")
            self.assertEqual(set(report["stages"]), set(runner.STAGES))
            for stage, receipt in report["stages"].items():
                self.assertEqual(receipt["status"], "complete", receipt.get("errors"))
                self.assertEqual(receipt, load_report(output / f"{stage}.json"))
                self.numeric(receipt, ["elapsed_s"])
                if device == "cuda":
                    self.assertGreater(receipt["hardware"]["end"]["peak_allocated_bytes"], 0)

            pareto = report["stages"]["spot_pareto"]
            self.assertEqual(set(pareto["cohorts"]), set(runner.COHORTS))
            self.assertEqual(len(pareto["partitions"]), 6)
            for row in pareto["cohorts"].values():
                self.assertTrue(row["pareto_front"])
                self.assertEqual(set(row["macro"]), {"DualFM_Ridge", "DualFM_RidgeSmooth", "DualFM_MLP",
                                                     "Paradigm_v2.4_MultiScaleRKHS"})
                self.assertEqual(set(row["paired_stats"]), {"DualFM_Ridge", "DualFM_RidgeSmooth", "DualFM_MLP"})
                for comparison in row["paired_stats"].values():
                    self.assertEqual(set(comparison), set(runner.SPOT_PAIRED_METRICS))
                    self.assertEqual(comparison["total_mse"]["n"], row["donors"])
                for values in row["macro"].values():
                    self.numeric(values, ["total_mse", "top250_hvg_pcc", "graph_ssim", "SVR", "BGR",
                                          "signed_edge_r", "ARI", "NMI"])
            for row in pareto["partitions"].values():
                self.assertTrue(set(row["fit_patients"]).isdisjoint(row["query_patients"]))
                for key in ("ridge_penalty", "level_ridge_penalty"):
                    self.assertIn(row["selected"]["DualFM_Ridge"][key], runner.SMOKE_DUAL_GRID)
                self.assertEqual(len(row["inner_cv"][runner.SPOT_FIELD]), 12)
                field = row["selected"]["Paradigm_v2.4_MultiScaleRKHS"]
                self.numeric(field, ["alpha", "beta_low", "beta_high", "shift_retention"])
                self.assertTrue(field["eligible"])

            e3 = report["stages"]["e3_cross_organ"]
            self.assertTrue(set(e3["seen_genes"]).isdisjoint(e3["held_genes"]))
            self.assertEqual(len(e3["held_genes"]), round(.3 * len(e3["panel"])))
            self.assertEqual(set(e3["cohorts"]), set(runner.COHORTS))
            self.assertCountEqual([e3["panel"][i] for i in e3["descriptor_control"]["source_panel_indices"]],
                                  e3["held_genes"])
            for row in e3["partitions"].values():
                self.assertEqual(len(row["inner_cv"][runner.E3_FIELD]), 4)
                self.assertEqual(len(row["inner_cv"][runner.E3_LINEAR]), 2)
                for arm in (runner.E3_FIELD, runner.E3_LINEAR):
                    self.assertEqual(row["selected"][arm]["descriptor_ridge"], 2.)
                self.assertEqual(row["sampling"]["arm"], runner.E3_FIELD)
                self.assertGreater(row["sampling"]["informative_population"], 0)
                self.assertGreater(row["sampling"]["uniform_estimator_variance"], 0)
                self.assertLessEqual(row["sampling"]["informative_estimator_variance"],
                                     row["sampling"]["uniform_estimator_variance"])
                for cohort in row["cohorts"].values():
                    self.assertEqual(cohort["invariants"]["arm"], "Paradigm_v2.4_MultiScaleE3")
                    self.assertEqual(cohort["invariants"]["e3_insertion_max_delta"], 0.0)
                    for key in ("cross_ratio_max_delta", "probe_cross_ratio_max_delta", "depth_cross_ratio_max_delta"):
                        self.assertLess(cohort["invariants"][key], 1e-12)
                    self.assertTrue(set(row["fit_patients"]).isdisjoint(cohort["query_patients"]))
                    for slide in cohort["conditions"]["shifted"]:
                        self.assertGreaterEqual(slide["zero_fraction"], .84 - 1e-15)
            for conditions in e3["cohorts"].values():
                self.assertEqual(set(conditions), {"native", "shifted"})
                for group in conditions.values():
                    self.assertEqual(set(group["macro"]), {"LinearRidgeGenePrior", "Alpha_v1_Bilinear",
                                                             "Alpha_v1_Nonlinear", "Paradigm_v2.4_MultiScaleE3",
                                                             "ShuffledDescriptor_Control"})
                    self.assertEqual(set(group["paired_stats"]), {"LinearRidgeGenePrior", "Alpha_v1_Nonlinear",
                                                                  "ShuffledDescriptor_Control"})
                    for comparison in group["paired_stats"].values():
                        self.assertEqual(set(comparison), set(runner.E3_PAIRED_METRICS))
                        self.assertEqual(comparison["total_mse"]["n"], group["donors"])
                    for values in group["macro"].values():
                        self.numeric(values, ["total_mse", "top250_hvg_pcc", "graph_ssim"])

            highres = report["stages"]["highres_p1"]
            self.assertEqual(set(highres["cohorts"]), set(runner.HD[1:] + runner.XENIUM[1:]))
            self.assertEqual(highres["held_donor_macro"]["Regime_A"]["donors"], 1)
            self.assertEqual(highres["cohorts"][runner.XENIUM[1]]["source_relationship"], "technical_replicate")
            self.assertEqual(len(highres["joint_registration"]["profiled_fisher_by_donor"]), 2)
            for source in highres["sources"].values():
                self.assertIn(source["ridge_penalty"], (10., 100.))
            for calibration, use_prior in ((highres["sources"]["HD"]["Regime_A"], True),
                                           (highres["sources"]["HD"]["Regime_B"], False),
                                           (highres["sources"]["Xenium"], False)):
                self.assertEqual(calibration["training_epochs"], 1)
                self.assertIs(calibration["uses_optical_prior"], use_prior)
                self.assertIn(calibration["temperature"], (0., .5, 1.))
                self.assertIn(calibration["row_relaxation"], (0., .5, 1.))
                self.numeric(calibration, ["source_validation_nll"])
            for name, row in highres["cohorts"].items():
                self.assertEqual(set(row["regimes"]), {"Xenium"} if name in runner.XENIUM else {"Regime_A", "Regime_B"})
                for group in row["regimes"].values():
                    self.assertGreater(group["scored_parents"], 0)
                    comparisons = {"Alpha_v1"} if name in runner.XENIUM else {"Alpha_v1_FixedBudget"}
                    self.assertEqual(set(group["scores"]), comparisons | {"Alpha_v2.3_Unified", "Uniform_Split",
                                                                          "DirectChildMLP", "UnbalancedDirectSoftmax"})
                    self.assertEqual(set(group["paired_stats"]), comparisons | {"DirectChildMLP", "UnbalancedDirectSoftmax"})
                    self.assertEqual(group["scored_parents"],
                                     sum(block["scored_parents"] for block in group["spatial_blocks"].values()))
                    for baseline, comparison in group["paired_stats"].items():
                        blocks = {key: block["scores"] for key, block in group["spatial_blocks"].items()}
                        expected = runner.paired_comparison(blocks, runner.ALLOCATION_FIELD, baseline,
                                                            runner.HIGHRES_PAIRED_METRICS, {"Multinomial_NLL"},
                                                            report["provenance"]["seed"], 200)
                        self.assertEqual(comparison, expected)
                    for values in group["scores"].values():
                        self.numeric(values, ["Within_PCC", "Polarity", "Multinomial_NLL", "Graph_SSIM",
                                              "SVR", "Parent_MSE", "Parent_PCC", "Max_Conservation_Err"])
                        self.assertLess(values["Max_Conservation_Err"], 1e-5)
            rendered = (output / "REPORT.md").read_text(encoding="utf-8")
            for marker in ("# Paradigm v2.4", "Assumptions & Choices", "spot_pareto", "e3_cross_organ",
                           "highres_p1", "Regime_A", "Regime_B", "Max_Conservation_Err", "registration audit",
                           "Temperature", "Row relaxation", "Inner source-donor selections", "Wilcoxon p",
                           "4×4 parent-lattice blocks"):
                self.assertIn(marker, rendered)
            self.assertFalse(list(output.glob("*.tmp")))

    def test_cli_all_smoke_cpu(self):
        self.assert_smoke("cpu")

    def test_cli_all_smoke_cuda(self):
        if not runner.torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        self.assert_smoke("cuda")


if __name__ == "__main__":
    unittest.main()
