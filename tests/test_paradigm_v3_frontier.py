"""One fast CPU run through all three Wave 2 stages."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/34_server_paradigm_v3_frontier.py"


class FrontierSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = ROOT / "work/tmp"
        work.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="frontier-test-", dir=work)
        cls.addClassCleanup(temporary.cleanup)
        cls.output = Path(temporary.name) / "output"
        result = subprocess.run(
            [sys.executable, "-B", str(RUNNER), "--stage", "all", "--device", "cpu",
             "--smoke-synthetic", "--work-root", temporary.name,
             "--output-dir", str(cls.output)], cwd=ROOT, capture_output=True,
            text=True, encoding="utf-8", timeout=30,
        )
        if result.returncode:
            raise AssertionError(f"Frontier CLI failed:\n{result.stdout}\n{result.stderr}")

    def rows(self, path):
        with (self.output / path).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_native_8um_and_multilevel_conservation(self):
        rows = self.rows("tables/table_v3_native_8um.csv")
        self.assertEqual(len(rows), 2 * 3 * 6)
        self.assertEqual({(r["parent_um"], r["child_um"], r["children_per_parent"]) for r in rows},
                         {("64", "16", "16"), ("64", "8", "64"), ("16", "8", "4")})
        for row in rows:
            self.assertLessEqual(float(row["multilevel_conservation_error"]), 1e-10)
            self.assertLessEqual(float(row["root_mass_relative_error"]), 1e-10)
            self.assertTrue(row["Within_PCC"] and row["Multinomial_NLL"] and row["Graph_SSIM"])
        bands = self.rows("tables/table_v3_8um_octave.csv")
        self.assertEqual(len(bands), 2 * 6 * 5)
        self.assertEqual({r["band"] for r in bands},
                         {"8-16um", "16-32um", "32-64um", "64-128um", "128-256um"})

    def test_e3_share_insertion_and_conditional_nll(self):
        rows = self.rows("tables/table_v3_highres_e3.csv")
        regimes = {(r["slide"], r["regime"], r["query_size"]) for r in rows}
        expected = {(slide, regime, str(size))
                    for slide in ("visium_hd_crc", "oliveira_p2", "visium_hd_11mm_tma")
                    for regime in ("Regime_A", "Regime_B") for size in (50, 150, 300)}
        self.assertEqual({r for r in regimes if r[1] != "Xenium"}, expected)
        self.assertEqual({r[0] for r in regimes if r[1] == "Xenium"},
                         {"xenium_breast_rep2", "xenium_lung"})
        self.assertEqual(len(rows), 5 * len(regimes))
        for key in regimes:
            comparison = {r["arm"]: r for r in rows
                          if (r["slide"], r["regime"], r["query_size"]) == key}
            candidate = comparison["Paradigm_v3_CalibratedRouter"]
            shared = comparison["SharedBudgetOnly"]
            with self.subTest(query=key):
                self.assertEqual(candidate["insertion_torch_equal"], "True")
                self.assertEqual(float(candidate["insertion_delta"]), 0.)
                self.assertLessEqual(float(candidate["Conditional_NLL"]),
                                     float(shared["Conditional_NLL"]) + .05)
                self.assertGreater(int(candidate["measured_held_genes"]), 1)

    def test_roi_maps_and_gene_mask_provenance(self):
        import numpy as np

        rows = self.rows("fig_exports/fig_roi_summary.csv")
        self.assertEqual({(r["slide"], r["resolution_um"]) for r in rows}, {
            ("visium_hd_crc", "8"), ("visium_hd_crc", "16"),
            ("oliveira_p2", "8"), ("oliveira_p2", "16"), ("xenium_lung", "13.75"),
        })
        for name in {r["archive"] for r in rows}:
            with np.load(self.output / "fig_exports" / name, allow_pickle=False) as roi:
                self.assertEqual(roi["gene_symbols"].shape, (4,))
                self.assertTrue(roi["observed_support"].any())
                for arm in ("Uniform_Split", "DirectSoftmax", "PixNetStyleDenseHead",
                            "Paradigm_v3_NoHalo", "Paradigm_v3_Full"):
                    self.assertEqual(roi[arm].shape, roi["ground_truth"].shape)
        summary = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["evidence_mode"], "synthetic_contract")
        for roles in summary["e3_gene_roles"].values():
            self.assertFalse(set(roles["seen"]) & set(roles["held"]))
            self.assertFalse(set(roles["basis_training_genes"]) & set(roles["pseudo_unseen"]))


if __name__ == "__main__":
    unittest.main()
