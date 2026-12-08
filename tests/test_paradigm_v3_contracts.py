
"""Integrated command-line contracts for the MOSAIC workflow."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/33_server_paradigm_v3.py"


class ParadigmV3Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = ROOT / "work/tmp"
        work.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="v3-contract-", dir=work)
        cls.addClassCleanup(temporary.cleanup)
        cls.output = Path(temporary.name) / "output"
        process = subprocess.run(
            [sys.executable, "-B", str(RUNNER), "--smoke-synthetic",
             "--two-process-audit", "--output-dir", str(cls.output)],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        if process.returncode:
            raise AssertionError(f"Runner exited {process.returncode}\n{process.stdout}\n{process.stderr}")
        cls.summary = cls.read_json("summary.json")

    @classmethod
    def read_json(cls, name):
        return json.loads((cls.output / name).read_text(encoding="utf-8"))

    @classmethod
    def table(cls, name):
        with (cls.output / "tables" / f"table_v3_{name}.csv").open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def test_complete_report_tables_and_optical_only_process(self):
        self.assertEqual(self.summary["status"], "complete")
        self.assertEqual(self.summary["evidence_mode"], "synthetic_contract")
        self.assertTrue((self.output / "REPORT.md").is_file())
        for table in ("p1_highres", "open_e3", "spot_octave", "cell_niche", "octave_bands"):
            with self.subTest(table=table):
                self.assertTrue(self.table(table))
        self.assertTrue(list((self.output / "fig_exports").glob("*.csv")))
        audit = self.read_json("zero_rna_leakage_audit.json")
        self.assertEqual(audit["rna_files_opened_in_predict"], 0)
        self.assertEqual(audit["blocked_attempts"], [])
        self.assertGreater(audit["optical_files_opened"], 0)
        self.assertNotEqual(audit["fit_score_pid"], audit["predict_pid"])
        self.assertEqual(set(audit["stages"]), {"v3_highres_p1", "v3_open_e3"})

    def test_bitwise_e3_insertion_on_all_expansions_and_backbones(self):
        rows = self.table("open_e3")
        candidate = [row for row in rows if row["arm"] == "Paradigm_v3_ConditionalRouter"]
        self.assertEqual({int(row["query_size"]) for row in candidate}, {100, 250, 500})
        self.assertEqual({row["backbone"] for row in candidate},
                         {"Midnight_Only", "Phikon_Only", "DualFM"})
        for row in candidate:
            with self.subTest(slide=row["slide"], backbone=row["backbone"], size=row["query_size"]):
                self.assertEqual(row["insertion_torch_equal"], "True")
                self.assertEqual(float(row["insertion_delta"]), 0.0)
                self.assertGreater(int(row["measured_genes"]), 1)

    def test_protected_spot_level_on_p08(self):
        rows = [row for row in self.table("spot_octave")
                if row["cohort"] == "P08" and row["arm"] == "ProtectedSpotLevel"]
        self.assertTrue(rows)
        for row in rows:
            self.assertLessEqual(abs(float(row["delta_bias_mse"])), 1e-10)
        self.assertEqual({row["partition"] for row in self.table("spot_octave")
                          if row["cohort"] == "STNet"}, {f"fold{i}" for i in range(1, 6)})

    def test_cell_niche_rewire_has_changed_exposure_and_fixed_degree(self):
        rows = [row for row in self.table("cell_niche") if row["arm"] == "CellMaskNiche_LocalRewired"]
        self.assertTrue(rows)
        for row in rows:
            self.assertGreaterEqual(float(row["rewire_changed_fraction"]), 0.25)
            self.assertGreater(float(row["delta_exposure_rms"]), 0.)
            self.assertEqual(int(row["degree_l1_drift"]), 0)

    def test_highres_comparisons_share_parent_mass(self):
        rows = [row for row in self.table("p1_highres") if row["block"] == "all"]
        self.assertTrue(rows)
        self.assertEqual({row["regime"] for row in rows}, {"Regime_A", "Regime_B", "Xenium"})
        self.assertEqual(len({row["arm"] for row in rows}), 6)
        for row in rows:
            self.assertLessEqual(float(row["max_parent_mass_relative_error"]), 1e-10)


if __name__ == "__main__":
    unittest.main()
