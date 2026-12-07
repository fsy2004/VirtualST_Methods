"""End-to-end contracts for the cloud runner and the persisted result schema."""
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import py_compile
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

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
    def test_compile_without_repository_artifacts(self):
        files = (SCRIPT, Path(__file__))
        with TemporaryDirectory() as tmp:
            for file in files:
                with self.subTest(file=file.name):
                    ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
                    py_compile.compile(str(file), cfile=str(Path(tmp) / (file.stem + ".pyc")), doraise=True)
                    for line in file.read_text(encoding="utf-8").splitlines():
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

    def test_spot_summaries_and_source_only_pca_with_integer_coordinates(self):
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
            xs, _, weights = runner.source_graphs(fit, [query], optical, "cpu", max_pca_dim=5, seed=19)
            changed = {**optical, query.name: (features + 100., optical[query.name][1])}
            xs_changed, _, _ = runner.source_graphs(fit, [query], changed, "cpu", max_pca_dim=5, seed=19)
            for slide in fit:
                torch.testing.assert_close(xs[slide.name], xs_changed[slide.name], atol=0., rtol=0.)
            self.assertFalse(torch.allclose(xs[query.name], xs_changed[query.name]))
            self.assertEqual(xs[query.name].shape[1], 5)
            source = torch.cat([xs[slide.name] for slide in fit])
            torch.testing.assert_close((source * weights).sum(0) / weights.sum(), source.new_zeros(5), atol=1e-6, rtol=0.)
            torch.testing.assert_close((source.square() * weights).sum(0) / weights.sum(), source.new_ones(5))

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
            candidate.budget_head.weight.fill_(.1)
            prior = runner.optical_prior(root, x)
            logits = candidate.query_scorer(candidate.child_program(x), u, anchors).double() + prior
            area = runner.pg.prior_child_area_from_logits(prior) * candidate.budget_head(x).squeeze(-1).double().exp()
            for temp, relax in ((.5, 0.), (.5, .5), (1., 1.)):
                estimates, mass, _ = runner.highres_predictions(models, root, x, u, temp, relax)
                _, _, nll = runner.pg.alpha_balanced_field.calibrate_allocation_hyperparams(
                    counts, mass, logits, area, anchors, temp_grid=(temp,), relaxation_grid=(relax,))
                pred = estimates[runner.ALLOCATION_FIELD]
                torch.testing.assert_close(pred.sum(1), mass)
                probabilities = (pred / mass[:, None]).mT
                multinomial = torch.distributions.Multinomial(probs=probabilities, validate_args=False)
                measured = -multinomial.log_prob(counts.mT).sum(1).mean()
                self.assertAlmostEqual(nll, measured.item(), places=10)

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
                                                     "Paradigm_v2.2_Bilateral"})
                for values in row["macro"].values():
                    self.numeric(values, ["total_mse", "top250_hvg_pcc", "graph_ssim", "SVR", "BGR",
                                          "signed_edge_r", "ARI", "NMI"])
            for row in pareto["partitions"].values():
                self.assertTrue(set(row["fit_patients"]).isdisjoint(row["query_patients"]))
                self.assertEqual(row["selected"]["DualFM_Ridge"]["ridge_penalty"], 10.)
                self.numeric(row["selected"]["Paradigm_v2.2_Bilateral"], ["ridge_low", "ridge_high"])

            e3 = report["stages"]["e3_cross_organ"]
            self.assertTrue(set(e3["seen_genes"]).isdisjoint(e3["held_genes"]))
            self.assertEqual(len(e3["held_genes"]), round(.3 * len(e3["panel"])))
            self.assertEqual(set(e3["cohorts"]), set(runner.COHORTS))
            for row in e3["partitions"].values():
                self.assertGreater(row["sampling"]["informative_population"], 0)
                self.assertGreater(row["sampling"]["uniform_estimator_variance"], 0)
                self.assertLessEqual(row["sampling"]["informative_estimator_variance"],
                                     row["sampling"]["uniform_estimator_variance"])
                for cohort in row["cohorts"].values():
                    self.assertEqual(cohort["invariants"]["arm"], "Paradigm_v2.2_BilateralE3")
                    self.assertEqual(cohort["invariants"]["e3_insertion_max_delta"], 0.0)
                    self.assertLess(cohort["invariants"]["cross_ratio_max_delta"], 1e-12)
                    self.assertTrue(set(row["fit_patients"]).isdisjoint(cohort["query_patients"]))
                    for slide in cohort["conditions"]["shifted"]:
                        self.assertGreaterEqual(slide["zero_fraction"], .84 - 1e-15)
            for conditions in e3["cohorts"].values():
                self.assertEqual(set(conditions), {"native", "shifted"})
                for group in conditions.values():
                    self.assertEqual(set(group["macro"]), {"LinearRidgeGenePrior", "Alpha_v1_Bilinear",
                                                            "Alpha_v1_Nonlinear", "Paradigm_v2.2_BilateralE3"})
                    for values in group["macro"].values():
                        self.numeric(values, ["total_mse", "top250_hvg_pcc", "graph_ssim"])

            highres = report["stages"]["highres_p1"]
            self.assertEqual(set(highres["cohorts"]), set(runner.HD[1:] + runner.XENIUM[1:]))
            self.assertEqual(highres["held_donor_macro"]["Regime_A"]["donors"], 1)
            self.assertEqual(highres["cohorts"][runner.XENIUM[1]]["source_relationship"], "technical_replicate")
            self.assertEqual(len(highres["joint_registration"]["profiled_fisher_by_donor"]), 2)
            for source in highres["sources"].values():
                self.assertIn(source["ridge_penalty"], (10., 100.))
            for calibration in (highres["sources"]["HD"]["Regime_A"], highres["sources"]["HD"]["Regime_B"],
                                highres["sources"]["Xenium"]):
                self.assertIn(calibration["temperature"], (0., .5, 1.))
                self.assertIn(calibration["row_relaxation"], (0., .5, 1.))
                self.numeric(calibration, ["source_validation_nll"])
            for name, row in highres["cohorts"].items():
                self.assertEqual(set(row["regimes"]), {"Xenium"} if name in runner.XENIUM else {"Regime_A", "Regime_B"})
                for group in row["regimes"].values():
                    self.assertGreater(group["scored_parents"], 0)
                    comparisons = {"Alpha_v1"} if name in runner.XENIUM else {"Alpha_v1_FixedBudget"}
                    self.assertEqual(set(group["scores"]), comparisons | {"Alpha_v2.2_SemiRelaxed", "Uniform_Split",
                                                                          "DirectChildMLP", "UnbalancedDirectSoftmax"})
                    for values in group["scores"].values():
                        self.numeric(values, ["Within_PCC", "Polarity", "Multinomial_NLL", "Graph_SSIM",
                                              "SVR", "Parent_MSE", "Parent_PCC", "Max_Conservation_Err"])
                        self.assertLess(values["Max_Conservation_Err"], 1e-5)
            rendered = (output / "REPORT.md").read_text(encoding="utf-8")
            for marker in ("# Paradigm v2.2", "Assumptions & Choices", "spot_pareto", "e3_cross_organ",
                           "highres_p1", "Regime_A", "Regime_B", "Max_Conservation_Err", "registration audit",
                           "Temperature", "Row relaxation"):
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
