"""End-to-end CPU and optional CUDA tests of the supplemental CLI."""

import csv
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "scripts/31_server_paradigm_v2_4_supplemental.py"
S1 = "s1_p1_p2_joint_e3"
S2 = "s2_real_xenium_beta_v2"
S3 = "s3_ablation_matrix"
S4 = "s4_biology_and_fig_exports"
TABLES = (
    "table_s1_p1p2_joint_e3.csv", "table_s2_xenium_beta_v2.csv", "table_s3_p1_ablation.csv",
    "table_s3_p3_ladder.csv", "table_s4_moran_i.csv",
)
MARKER_ARMS = ("Alpha_v2.3_Unified", "UnbalancedDirectSoftmax", "Alpha_v1", "Uniform_Split")
DEPENDENCIES = ("numpy", "torch", "scipy", "shapely", "h5py", "anndata", "pandas", "sklearn", "pyarrow", "tifffile")


class SupplementalSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        missing = [name for name in DEPENDENCIES if importlib.util.find_spec(name) is None]
        if missing:
            raise unittest.SkipTest(f"Server dependencies unavailable: {', '.join(missing)}")

    def exercise(self, device):
        import numpy as np

        with TemporaryDirectory(prefix=f"supplemental-{device}-") as folder:
            output = Path(folder) / "results"
            env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            run = subprocess.run(
                [sys.executable, "-B", str(RUNNER), "--stage", "all", "--smoke-synthetic",
                 "--device", device, "--output-dir", str(output), "--v24-results-dir", str(output / "absent")],
                cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=360)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            benchmark = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
            self.assertEqual(benchmark["status"], "complete")
            self.assertEqual(benchmark["errors"], {})
            self.assertEqual(benchmark["provenance"]["device"], "cuda:0" if device == "cuda" else "cpu")
            self.assertTrue(benchmark["provenance"]["synthetic"])
            stages = benchmark["stages"]
            self.assertEqual(set(stages), {S1, S2, S3, S4})
            for name, stage in stages.items():
                self.assertEqual(stage["status"], "complete", (name, stage["errors"]))
                self.assertEqual(stage["errors"], {})
                self.assertEqual(stage, json.loads((output / f"{name}.json").read_text(encoding="utf-8")))
            rendered = (output / "SUPPLEMENTAL_REPORT.md").read_text(encoding="utf-8")
            for name in stages:
                self.assertIn(f"## {name}", rendered)
            self.assertIn("## Assumptions & Choices", rendered)
            self.assertEqual(stages[S1]["max_abs_diff"], 0.)
            self.assertEqual(len(stages[S1]["runs"]), 8)
            for run in stages[S1]["runs"]:
                self.assertEqual(run["max_abs_diff"], 0.)
                self.assertEqual(len(run["source"]["panel"]), 12)
                self.assertEqual(len(run["source"]["seen"]), 8)
                self.assertEqual(len(run["source"]["unseen"]), 4)
                self.assertEqual(run["unseen_e3"]["UnbalancedDirectSoftmax"], "structurally_unsupported")
                self.assertNotIn("UnbalancedDirectSoftmax", run["groups"]["Unseen_E3"]["scores"])
                self.assertTrue(run["groups"]["Unseen_E3"]["paired_wilcoxon"])
            self.assertEqual(set(stages[S2]["sections"]), {"xenium_breast_rep2", "xenium_lung"})
            for section in stages[S2]["sections"].values():
                self.assertEqual(section["counts"]["shape"], [64, 8])
                self.assertEqual(len(section["scores"]), 4)
                self.assertGreater(section["edges"], 0)
                self.assertLess(section["audits"]["fragmentation"]["max_abs_mass_error"], 1e-12)
                self.assertEqual(section["audits"]["fragmentation"]["same_origin_self_edges"], 0)
                self.assertEqual(section["audits"]["insertion"]["max_abs_diff"], 0.)
                self.assertEqual(section["audits"]["insertion"]["query_genes"], 50)
                self.assertLess(section["audits"]["warp"]["affine_artifact_overlap"], 1e-10)
            self.assertEqual(len(stages[S3]["p1"]), 3)
            self.assertEqual(set(stages[S3]["p3"]["cohorts"]), {"STNet", "P08", "HER2ST", "Meylan"})
            for cohort in stages[S3]["p3"]["cohorts"].values():
                self.assertEqual(len(cohort["macro"]), 5)
            for cohort in stages[S4]["moran"].values():
                self.assertEqual(len(cohort["paired_wilcoxon"]), 3)

            for name in TABLES:
                with (output / "tables" / name).open(encoding="utf-8", newline="") as file:
                    self.assertGreater(len(list(csv.DictReader(file))), 1, name)
            marker_dir = output / "fig_exports"
            with (marker_dir / "marker_summary.csv").open(encoding="utf-8", newline="") as file:
                marker_rows = list(csv.DictReader(file))
            self.assertEqual(len(marker_rows), 12)
            for section in ("visium_hd_crc", "xenium_lung"):
                with np.load(marker_dir / f"{section}_markers.npz", allow_pickle=False) as data:
                    truth = data["ground_truth"]
                    self.assertEqual(truth.shape[1], 6)
                    self.assertGreater(len(truth), 0)
                    self.assertEqual(data["coords_um"].shape, (len(truth), 2))
                    self.assertEqual(data["parent_ids"].shape, (len(truth),))
                    self.assertEqual(len(set(data["gene_symbols"])), 6)
                    for arm in MARKER_ARMS:
                        self.assertEqual(data[arm].shape, truth.shape, arm)
                        self.assertTrue(np.isfinite(data[arm]).all(), arm)
                        for parent in np.unique(data["parent_ids"]):
                            rows = data["parent_ids"] == parent
                            np.testing.assert_allclose(data[arm][rows].sum(0), data["Uniform_Split"][rows].sum(0),
                                                       rtol=0, atol=1e-9)

    def test_all_cpu(self):
        self.exercise("cpu")

    def test_all_cuda(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.exercise("cuda")


if __name__ == "__main__":
    unittest.main()
