"""Six registered small IO mock callbacks; no learner fit or real input.

Run this file once with unittest, never a broader suite. Fixtures are confined
to work/aligned_relation_data_v1, <=12 distinct container files and <=1 MiB.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from src.m1_aligned_relation_data_v1 import (AlignedRelationData, DataContractError, PayloadNotReleased,
    SECTIONS, TARGET, ROW_CONFIG, BASELINE_SOURCES, roles, software_versions, canonical_sha,
    validate_contract, payload_pins, IMAGE_KEYS, TRUTH_KEYS)

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/aligned_relation_data_v1"


def pin(path):
    b = path.read_bytes()
    return {"path": path.relative_to(ROOT).as_posix(), "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False), encoding="utf-8")


class SixIOMockCallbacks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        WORK.mkdir(parents=True, exist_ok=True)
        cls.ids = ("q3", "q1", "q2", "q4")
        cls.grid = np.array([[0, 0], [1, 0], [2, 0], [8, 8]])
        cls.g = {"spot_ids": list(cls.ids), "grid_xy": cls.grid.tolist(), "pixel_xy": cls.grid.tolist(),
                 "compartments": ["invasive cancer", "invasive cancer", "connective tissue", "other"],
                 "count_row_present": [True, True, True, False], "cardinal_edges": [[0, 1], [1, 2]]}
        write_json(WORK / "geometry.json", cls.g)
        reordered = deepcopy(cls.g)
        reordered["spot_ids"][0:2] = list(reversed(reordered["spot_ids"][0:2]))
        write_json(WORK / "geometry_bad_order.json", reordered)
        x = np.zeros((4, 768), np.float32)
        x[:, :4] = np.arange(16).reshape(4, 4)
        np.savez_compressed(WORK / "encoder.npz", embeddings=x, spot_ids=np.array(cls.ids),
                            grid_xy=cls.grid, pixel_xy=cls.grid.astype(float))
        np.savez_compressed(WORK / "encoder_missing_key.npz", embeddings=x, spot_ids=np.array(cls.ids), grid_xy=cls.grid)
        (WORK / "counts.tsv").write_text("ID\tCD3D\tTRAC\tOTHER\tLAST\nq2\t1\t0\t0\t0\nq1\t1\t1\t2\t3\nq3\t1\t0\t3\t7\n", encoding="utf-8")
        (WORK / "counts_duplicate.tsv").write_text("ID\tCD3D\tTRAC\tOTHER\tLAST\nq3\t1\t0\t3\t7\nq3\t1\t0\t3\t7\n", encoding="utf-8")
        np.savez_compressed(WORK / "row.npz", field=np.array([.1, .2, .3, .4]), unclipped_field=np.array([.1, .2, .3, .4]))
        write_json(WORK / "row.json", {"diagnostics": {"status": "CONVERGED"}})
        a = np.array([1., -1., 0., 0.])
        z = 5000. * np.array([1., 2.]) / np.array([11., 7.])
        v = 5000.**2 * np.array([1., 2.]) * np.array([10., 5.]) / (np.array([11., 7.])**2 * np.array([10., 6.]))
        op_sha = hashlib.sha256(a.astype("<f8").tobytes()).hexdigest()
        cls.obs = {"available": True, "reason": None, "relative_depth_gradient": float(a[:2] @ z),
                   "conditional_independent_sampling_variance_estimate": float(a[:2]**2 @ v),
                   "count_source_sha256": pin(WORK / "counts.tsv")["sha256"],
                   "published_feature_catalog_size": 4, "operator_sha256": op_sha}
        write_json(WORK / "measurement.json", {p: cls.obs for p in SECTIONS})
        cls.contract = {"schema": 1, "kind": "ALIGNED_RELATION_DATA_CONTRACT_V1", "synthetic": True,
            "sections": list(SECTIONS), "roles": roles(), "software_versions": software_versions(), "target": deepcopy(TARGET),
            "source_locks": {p: "0" * 64 for p in BASELINE_SOURCES},
            "baseline_source_config": {"key": ROW_CONFIG, "policy": ["ROW_RESIDUAL", .5, .01]},
            "inputs": {p: {"native_N": 4, "catalog_size": 4, "encoder": pin(WORK / "encoder.npz"),
                "geometry": pin(WORK / "geometry.json"), "rna": pin(WORK / "counts.tsv"),
                "operator_sha256": op_sha, "observation": deepcopy(cls.obs)} for p in SECTIONS},
            "row": {p: {"fitting": roles()[i]["outer"], "recipient": p, "npz": pin(WORK / "row.npz"),
                "json": pin(WORK / "row.json"), "source_config_key": ROW_CONFIG,
                "source_order_lineage": "PINNED_ORIGINAL_ENCODER_GEOMETRY_ORDER"} for i, p in enumerate(SECTIONS)},
            "measurement": pin(WORK / "measurement.json")}

    def provider(self, contract=None):
        c = deepcopy(contract if contract is not None else self.contract)
        kind = "ALIGNED_RELATION_SYNTHETIC_IO_RELEASE_V1"
        card = {"kind": kind, "payload_release": True, "data_contract_sha256": canonical_sha(c),
                "software_versions": software_versions(), "input_locks": {p: v["sha256"] for p, v in payload_pins(c).items()},
                "source_locks": {"src/m1_aligned_relation_data_v1.py": pin(ROOT / "src/m1_aligned_relation_data_v1.py")["sha256"]}}
        write_json(WORK / "card.json", card)
        return AlignedRelationData(ROOT, c, {"kind": kind, "card": pin(WORK / "card.json")})

    def test_01_gate_roles_and_versions(self):
        p = AlignedRelationData(ROOT, self.contract)
        with self.assertRaises(PayloadNotReleased): p.image("A1")
        self.assertEqual(p.stats()["counters"], {})
        for bad in (("A1",), tuple(reversed(roles()[0]["inner"])), "A1"):
            with self.assertRaises(DataContractError): p.fit_truth(bad)
        c = deepcopy(self.contract)
        c["software_versions"]["numpy"] = "different"
        with self.assertRaises(DataContractError): validate_contract(c, ROOT)
        c = deepcopy(self.contract)
        c["roles"][0]["tuner"] = "C1"
        with self.assertRaises(DataContractError): validate_contract(c, ROOT)
        c = deepcopy(self.contract)
        c["row"]["A1"]["fitting"] = roles()[0]["inner"]
        with self.assertRaises(DataContractError): validate_contract(c, ROOT)

    def test_02_image_order_metadata_and_separation(self):
        p = self.provider()
        im = p.image("A1")
        self.assertEqual(frozenset(im), IMAGE_KEYS)
        self.assertEqual(im["native_ids"], self.ids)
        self.assertEqual(im["embeddings"].shape, (4, 768))
        np.testing.assert_array_equal(im["he_metadata"], [[1, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        self.assertFalse(im["embeddings"].flags.writeable)
        self.assertFalse(im["he_metadata"].flags.writeable)
        self.assertFalse(any(k in im for k in ("valid", "y_fraction", "operator", "library_totals", "count_present")))
        self.assertEqual(p.stats()["counters"].get("truth_requests", 0), 0)

    def test_03_whole_catalog_target_validity_and_cost(self):
        p = self.provider()
        t = p.evaluation_truth("A1")
        self.assertEqual(frozenset(t), TRUTH_KEYS)
        expected = np.array([(5000. * 1 / 11) / 5000., (5000. * 2 / 7) / 5000., np.nan, np.nan])
        np.testing.assert_array_equal(t["y_fraction"], expected)
        np.testing.assert_array_equal(t["valid"], [True, True, False, False])
        self.assertEqual(t["native_ids"], self.ids)
        c = p.stats()["counters"]
        self.assertEqual(c["csv_header_columns"], 4)
        self.assertEqual(c["csv_rows"], 3)
        self.assertEqual(c["csv_cells_parsed"], 12)
        self.assertEqual(c["csv_denominator_cells_summed"], 12)
        self.assertEqual(c["reader_bytes"], sum(pin(WORK / n)["bytes"] for n in
            ("card.json", "geometry.json", "encoder.npz", "counts.tsv", "measurement.json")))
        self.assertEqual(p.report("A1")["observation"], self.obs)

    def test_04_explicit_F_tuner_evaluator_cache_provenance(self):
        p = self.provider()
        F = tuple(roles()[0]["inner"])
        truths = p.fit_truth(F)
        self.assertEqual(tuple(truths), F)
        self.assertEqual(p.tuner_truth("A1")["patient"], "B1")
        self.assertEqual(p.evaluation_truth("A1")["patient"], "A1")
        outer = tuple(roles()[0]["outer"])
        self.assertEqual(tuple(p.fit_truth(outer)), outer)
        c = p.stats()["counters"]
        self.assertEqual(c["truth_patients_decoded"], 8)
        self.assertEqual(c["truth_cache_hits"], 7)
        accesses = [r for r in p.stats()["events"] if r["kind"] == "truth_access"]
        self.assertEqual({r["purpose"] for r in accesses}, {"F_fit", "tuner", "outer_evaluation"})
        self.assertTrue(all(r["patient"] in r["F_fit"] for r in accesses if r["purpose"] == "F_fit"))

    def test_05_reader_failures_no_retry_and_schema(self):
        c = deepcopy(self.contract)
        c["inputs"]["A1"]["geometry"] = pin(WORK / "geometry_bad_order.json")
        p = self.provider(c)
        with self.assertRaises(DataContractError): p.image("A1")
        c = deepcopy(self.contract)
        c["inputs"]["A1"]["catalog_size"] = 5
        c["inputs"]["A1"]["observation"]["published_feature_catalog_size"] = 5
        p = self.provider(c)
        with self.assertRaises(DataContractError): p.evaluation_truth("A1")
        c = deepcopy(self.contract)
        c["inputs"]["A1"]["encoder"] = pin(WORK / "encoder_missing_key.npz")
        p = self.provider(c)
        with self.assertRaises(DataContractError): p.image("A1")
        attempts = p.stats()["counters"]["reader_open_attempts"]
        with self.assertRaises(DataContractError): p._npz(c["inputs"]["A1"]["encoder"], ("pixel_xy",))
        self.assertEqual(p.stats()["counters"]["reader_open_attempts"], attempts)
        c = deepcopy(self.contract)
        c["inputs"]["A1"]["rna"] = pin(WORK / "counts_duplicate.tsv")
        c["inputs"]["A1"]["observation"]["count_source_sha256"] = c["inputs"]["A1"]["rna"]["sha256"]
        p = self.provider(c)
        with self.assertRaises(DataContractError): p.evaluation_truth("A1")
        self.assertIn(c["inputs"]["A1"]["rna"]["path"], p.stats()["failed_sources"])

    def test_06_ROW_reuse_and_opaque_source_fault(self):
        p = self.provider()
        p.evaluation_truth("A1")
        np.testing.assert_array_equal(p.row_field("A1"), [.1, .2, .3, .4])
        self.assertEqual(p.stats()["counters"]["row_outer_fields_loaded"], 1)
        c = deepcopy(self.contract)
        c["inputs"]["A1"]["encoder"]["sha256"] = "f" * 64
        p = self.provider(c)
        with self.assertRaises(DataContractError): p.image("A1")
        self.assertEqual(p.stats()["counters"]["reader_failures"], 1)
        files = [x for x in WORK.iterdir() if x.is_file() and x.suffix in (".tsv", ".npz", ".json")]
        self.assertLessEqual(len(files), 12)
        self.assertLessEqual(sum(x.stat().st_size for x in files), 1024 * 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)
