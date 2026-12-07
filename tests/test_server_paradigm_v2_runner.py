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
        broken = [dict(row) for row in records]
        broken[0]["train_patients"] = [*broken[0]["train_patients"], broken[0]["held_patients"][0]]
        with self.assertRaisesRegex(ValueError, "split differs"):
            runner.partition_spots(slides, broken)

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
                                                     "Paradigm_v2.1_Bilateral"})
                for values in row["macro"].values():
                    self.numeric(values, ["total_mse", "top250_hvg_pcc", "graph_ssim", "SVR", "BGR",
                                          "signed_edge_r", "ARI", "NMI"])
            for row in pareto["partitions"].values():
                self.assertTrue(set(row["fit_patients"]).isdisjoint(row["query_patients"]))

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
                    self.assertEqual(cohort["invariants"]["e3_insertion_max_delta"], 0.0)
                    self.assertLess(cohort["invariants"]["cross_ratio_max_delta"], 1e-12)
                    self.assertTrue(set(row["fit_patients"]).isdisjoint(cohort["query_patients"]))
                    for slide in cohort["conditions"]["shifted"]:
                        self.assertGreaterEqual(slide["zero_fraction"], .84 - 1e-15)
            for conditions in e3["cohorts"].values():
                self.assertEqual(set(conditions), {"native", "shifted"})
                for group in conditions.values():
                    self.assertEqual(set(group["macro"]), {"LinearRidgeGenePrior", "Alpha_v1_Bilinear",
                                                            "Alpha_v1_Nonlinear", "Paradigm_v2.1_BilateralE3"})
                    for values in group["macro"].values():
                        self.numeric(values, ["total_mse", "top250_hvg_pcc", "graph_ssim"])

            highres = report["stages"]["highres_p1"]
            self.assertEqual(set(highres["cohorts"]), set(runner.HD[1:] + runner.XENIUM[1:]))
            self.assertEqual(highres["held_donor_macro"]["Regime_A"]["donors"], 1)
            self.assertEqual(highres["cohorts"][runner.XENIUM[1]]["source_relationship"], "technical_replicate")
            self.assertEqual(len(highres["joint_registration"]["profiled_fisher_by_donor"]), 2)
            for name, row in highres["cohorts"].items():
                self.assertEqual(set(row["regimes"]), {"Xenium"} if name in runner.XENIUM else {"Regime_A", "Regime_B"})
                for group in row["regimes"].values():
                    self.assertGreater(group["scored_parents"], 0)
                    for values in group["scores"].values():
                        self.numeric(values, ["Within_PCC", "Polarity", "Multinomial_NLL", "Graph_SSIM",
                                              "SVR", "Parent_MSE", "Parent_PCC", "Max_Conservation_Err"])
                        self.assertLess(values["Max_Conservation_Err"], 1e-5)
            rendered = (output / "REPORT.md").read_text(encoding="utf-8")
            for marker in ("# Paradigm v2.1", "Assumptions & Choices", "spot_pareto", "e3_cross_organ",
                           "highres_p1", "Regime_A", "Regime_B", "Max_Conservation_Err", "registration audit"):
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
