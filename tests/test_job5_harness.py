"""CPU-only tests for Job 5 replay, visibility, ranking and the CLI."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from dataclasses import fields, replace
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / "work/tmp"
CLI = ROOT / "scripts/29_server_job5_gacha_tournament.py"
sys.path.insert(0, str(ROOT / "src"))

from virtualst.baselines.models import neighbors
from virtualst.eval.v4_metrics import METRICS
from virtualst.tournament.harness import (
    ARM_REGISTRY, EXPRESSION, OBJECTIVES, PANEL_ONLY, PATHOLOGY, S1, S3, SMOOTH, SUPER,
    CandidateArm, HESlide, MemoryBudget, ResidentFeatureBank, SharedInputMutation, batch_elo,
    check_ledgers, check_score_parity, paired_comparison, pareto_front, read_json, register_arm,
    replay_job3, score_arm, seal_arm, stable_neighbors,
)


def setUpModule():
    torch.set_num_threads(2)
    SCRATCH.mkdir(parents=True, exist_ok=True)


class Job5HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        job2 = read_json(ROOT / "results/server_dualfm_multiscale_v1.json")
        cls.job3 = read_json(ROOT / "results/server_copir_dualfm_v2.json")
        cls.saved = check_ledgers(job2, cls.job3)
        fixture = runpy.run_path(str(CLI))["synthetic_inputs"]
        with threadpool_limits(limits=2):
            cls.fixture, cls.inventory = fixture()

    def test_he_fields_and_fit_scope(self):
        self.assertEqual(tuple(f.name for f in fields(HESlide)),
                         ("xy_um", "neighbors", "midnight", "phikon", "z", "s1", "s3"))
        part = self.fixture[0]
        self.assertFalse(hasattr(part.query[0].he, "__dict__"))
        for forbidden in ("y", "depth", "assay", "patient", "cohort", "slide_id", "ids"):
            self.assertFalse(hasattr(part.query[0].he, forbidden))
        for s in part.fit.slides:
            self.assertIsNone(s.he.s1)
            self.assertIsNone(s.he.s3)
        example = part.fit.slides[0]
        poisoned = replace(example, he=replace(example.he, s1=example.y.clone()))
        with self.assertRaisesRegex(ValueError, "in-fit anchors"):
            replace(part.fit, slides=(poisoned, *part.fit.slides[1:]))
        with self.assertRaisesRegex(ValueError, "overlapping fit and held donors"):
            replace(part, query=self.fixture[1].query)

    def test_sealing_independent_of_scoring_truth(self):
        part = self.fixture[-1]
        q = part.query[0]
        changed_plan = replace(q.score, truth=q.score.truth[::-1].copy())
        changed = replace(part, query=(replace(q, score=changed_plan),))
        budget = MemoryBudget("cpu")
        native, _ = seal_arm([part], S3, budget)
        permuted, _ = seal_arm([changed], S3, budget)
        key = q.score.row["slide"]
        np.testing.assert_array_equal(native[key], permuted[key])
        self.assertFalse(native[key].flags.writeable)
        self.assertFalse(np.shares_memory(native[key], q.he.s3.numpy()))
        first = score_arm([part], S3, native)[q.cohort][0]
        second = score_arm([changed], S3, permuted)[q.cohort][0]
        self.assertEqual(first["predicted_spots"] - first["spots"], 1)
        self.assertEqual(len(first["assayed_hvgs"]), 249)
        self.assertNotEqual(first["scores"][S3]["total_mse"], second["scores"][S3]["total_mse"])
        self.assertIsNone(first["scores"][S3][PATHOLOGY])

    def test_registry_and_shared_mutation_detection(self):
        name = "test_illegal_mutation"

        @register_arm(name, version="test", stratum=PANEL_ONLY, recipe="Test guard")
        class MutatingArm(CandidateArm):
            def fit_fold(self, fit):
                pass

            def predict_slide(self, he):
                return he.s1.add_(1)

        self.addCleanup(ARM_REGISTRY.pop, name)
        part = self.fixture[0]
        q = part.query[0]
        cloned = replace(part, query=(replace(q, he=replace(q.he, s1=q.he.s1.clone())),))
        with self.assertRaisesRegex(SharedInputMutation, "modified shared inputs"):
            seal_arm([cloned], name, MemoryBudget("cpu"))

    def test_all_real_slide_records_recompute_job3_exactly(self):
        patients, macro, paired = replay_job3(self.job3)
        self.assertEqual(sum(map(len, self.saved.values())), 83)
        self.assertEqual(sum(r["predicted_spots"] for rows in self.saved.values() for r in rows), 80_193)
        self.assertEqual(sum(r["spots"] for rows in self.saved.values() for r in rows), 80_178)
        for cohort, saved in self.job3["scores"].items():
            with self.subTest(cohort=cohort):
                self.assertEqual(patients[cohort], saved["patients"])
                self.assertEqual(macro[cohort], saved["macro"])
                self.assertEqual(paired[cohort], saved["paired_vs_s1"][S3])
                extended = paired_comparison(patients[cohort], S3, S1)["metrics"]
                for key in METRICS:
                    obs = {k: v for k, v in extended[key].items() if k != "donors"}
                    self.assertEqual(obs, paired[cohort][key])
        self.assertEqual(check_score_parity(self.saved, self.saved, S1)["max_abs_metric_difference"], 0)
        altered = dict(self.saved)
        rows = altered["STNet"] = list(altered["STNet"])
        row = rows[0]
        scores = {**row["scores"], S1: {**row["scores"][S1], "moran_abs_err": None}}
        rows[0] = {**row, "scores": scores}
        with self.assertRaisesRegex(ValueError, "moran_abs_err"):
            check_score_parity(altered, self.saved, S1)

    def test_resident_feature_order_and_legacy_neighbors(self):
        xy = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [2., 0.], [2., 1.], [3., 0.]])
        np.testing.assert_array_equal(stable_neighbors(xy, 6, block=2), neighbors(xy, 6))
        with TemporaryDirectory(dir=SCRATCH) as folder:
            root = Path(folder)
            slide = SimpleNamespace(cohort="fixture", name="section", patient="donor", mpp=.5,
                                    ids=np.array([str(i) for i in range(len(xy))]), xy=xy)
            path = root / slide.cohort / slide.name
            path.mkdir(parents=True)
            np.save(path / "ids.npy", slide.ids)
            np.save(path / "xy.npy", xy)
            arrays = {}
            for enc, width in (("midnight", 1536), ("phikon", 1024)):
                a = np.empty((len(xy), 3, 2, 18, width), dtype=np.float16)
                a[:] = np.arange(3 * 2 * 18).reshape(1, 3, 2, 18, 1) + xy[:, :1, None, None, None]
                a += 150 if enc == "phikon" else 0
                np.save(path / f"{enc}.npy", a)
                arrays[enc] = a
            size = sum((path / f"{k}.npy").stat().st_size for k in arrays)
            receipt = dict(cohort=slide.cohort, slide=slide.name, patient=slide.patient, spots=len(xy),
                           revisions=dict(midnight="fixture_m", phikon="fixture_p"), mpp=.5,
                           fov_um=[112, 336, 560], bytes=size)
            (path / "receipt.json").write_text(json.dumps(receipt), encoding="utf-8")
            bank = ResidentFeatureBank([slide], root, dict(slides=[receipt], bytes=size), MemoryBudget("cpu"), 2)
            flat = bank.dual(slide.name)
            for view, expected in zip(bank.encoder_views(slide.name), arrays.values()):
                self.assertEqual(view.untyped_storage().data_ptr(), flat.untyped_storage().data_ptr())
                np.testing.assert_array_equal(view.numpy(), expected)
            self.assertEqual(bank.files_opened, 5)
            self.assertEqual(bank.disk_bytes, size)
            self.assertEqual(bank.tensor_bytes, sum(a.nbytes for a in arrays.values()))
            self.assertEqual(bank.h2d_bytes, 0)

    def test_pareto_and_elo(self):
        values = {a: dict.fromkeys(OBJECTIVES, .5) for a in ("A", "B", "C", "D", "E")}
        values["B"]["total_mse"] = .6
        values["C"]["total_mse"], values["C"]["signed_edge_r"] = .2, .1
        values["D"]["signed_edge_r"] = None
        values["E"]["top250_hvg_pcc"] += 1e-9
        result = pareto_front(values)
        self.assertEqual(result["front"], ["A", "C", "E"])
        self.assertEqual(result["dominators"]["B"], ["A", "E"])
        self.assertEqual(result["ineligible"], ["D"])

        key = "top250_hvg_pcc"
        p = {str(i): {"A": {key: .9}, "B": {key: .1}} for i in range(9)}
        q = {"one": {"A": {key: .1}, "B": {key: .9}}}
        tied = batch_elo({"many": p, "few": q}, ["B", "A", "missing"])
        self.assertEqual(tied["games"][0]["outcome"], .5)
        self.assertEqual([row["rank"] for row in tied["ratings"]], [1, 1])
        self.assertEqual(tied["ineligible"], ["missing"])
        result = batch_elo({"one_cohort": p}, ["B", "A"])
        expected = 1500.
        for _ in range(32):
            expected += 32 * (1 - 1 / (1 + 10 ** ((3000 - 2 * expected) / 400)))
        self.assertEqual(result["ratings"][0]["arm"], "A")
        self.assertAlmostEqual(result["ratings"][0]["rating"], expected, places=10)
        self.assertAlmostEqual(sum(row["rating"] for row in result["ratings"]), 3000)

    def test_cli_six_donor_cpu_integration_and_external_registration(self):
        with TemporaryDirectory(dir=SCRATCH) as folder:
            directory = Path(folder)
            prefix = directory / "leaderboard"
            plugin = directory / "job5_test_plugin.py"
            plugin.write_text(
                "from virtualst.tournament.harness import register_arm, CandidateArm, PANEL_ONLY\n"
                "for i in range(12):\n"
                "    @register_arm(f'fixture_plugin_{i:02d}', version='1', stratum=PANEL_ONLY, recipe='test')\n"
                "    class Exported(CandidateArm):\n"
                "        def fit_fold(self, fit): pass\n"
                "        def predict_slide(self, he): return he.s1\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(CLI), "--dry-run-synthetic", "--arms", "all", "--arm-module",
                 plugin.stem, "--output-prefix", str(prefix), "--cpu-threads", "2"],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "PYTHONDONTWRITEBYTECODE": "1",
                     "PYTHONPATH": str(directory)},
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = read_json(prefix.with_suffix(".json"))
            self.assertEqual((report["status"], report["mode"]), ("complete", "synthetic_cpu"))
            self.assertEqual(report["hardware"]["cache_device"], "cpu")
            self.assertEqual(len(report["completed_arms"]), 16)
            self.assertTrue({S1, S3, SMOOTH, SUPER} <= set(report["completed_arms"]))
            self.assertEqual(len(report["partitions"]), 6)
            self.assertEqual(sum(map(len, report["patients"].values())), 6)
            for cohort, rows in report["slides"].items():
                for row in rows:
                    self.assertEqual(set(row["scores"][S1]), set(METRICS) | {EXPRESSION, PATHOLOGY})
                self.assertEqual(report["paired_vs_s1"][cohort][S3]["status"], "complete")
                self.assertEqual(report["paired_vs_superridge"][cohort][S3]["status"], "complete")
            md = prefix.with_suffix(".md").read_text(encoding="utf-8")
            self.assertIn(report["run_id"], md)
            self.assertIn("HVG250 PCC Elo", md)


if __name__ == "__main__":
    unittest.main()
