"""Small source-bound fixtures for the R0 driver; no encoder or real fit."""

from __future__ import annotations

import csv
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from src import run_r0_stnet as driver
from src import stnet_input
from src.r0_readout import SectionRecord


GENES = tuple(f"ENSG{i:011d}" for i in range(8))
SPOTS = tuple((f"{row}x{col}", 116.0 + 10 * col, 116.0 + 10 * row,
               row, col) for row in range(8) for col in range(8))


def replace_namespace(value, **changes):
    return SimpleNamespace(**{**vars(value), **changes})


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _descriptor(root: Path, section: str, patient: str, role: str, path: Path) -> dict:
    return {"section": section, "source_patient_label": patient, "role": role,
            "filename": path.name, "bytes": path.stat().st_size, "sha256": _sha(path),
            "destination": path.relative_to(root).as_posix()}


def _fixture(root: Path) -> tuple[Path, dict]:
    (root / "src").mkdir()
    source_root = Path(__file__).resolve().parents[1]
    for filename in ("frozen_kaiko_encoder.py", "stnet_input.py"):
        shutil.copy2(source_root / "src" / filename, root / "src" / filename)
    raw = root / "data" / "STNet" / "mendeley_v5"
    raw.mkdir(parents=True)
    weight = root / "data" / "encoders" / "kaiko" / "weight.pth"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"synthetic frozen weight identity")
    license_path = weight.parent / "LICENSE.original.txt"
    license_path.write_text("test license identity", encoding="utf-8")
    resource = root / "manifests" / "encoder_resource.json"
    _json(resource, {"schema": "synthetic complete extraction resource", "model": "frozen"})
    protocol = root / "protocols" / "R0_STNET_DESCRIPTIVE.md"
    protocol.parent.mkdir()
    protocol.write_text("Synthetic frozen protocol fixture", encoding="utf-8")
    section_data = []
    descriptors = []
    for i in range(10):
        patient = f"P{i:02d}"
        section = f"{patient}_C1"
        counts = raw / f"{section}_stdata.tsv.gz"
        with gzip.open(counts, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t")
            writer.writerow(["", *GENES])
            for j, (spot, *_rest) in enumerate(SPOTS):
                writer.writerow([spot, *([j % 3 + 1] * len(GENES))])
        image = raw / f"{section}.jpg"
        Image.new("RGB", (320, 320), (25, 50, 75)).save(image)
        coords = raw / f"{section}.csv.gz"
        with gzip.open(coords, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["", "X", "Y"])
            for spot, x, y, *_rest in SPOTS:
                writer.writerow([spot, x, y])
        files = [_descriptor(root, section, patient, "count_matrix", counts),
                 _descriptor(root, section, patient, "histology_image", image),
                 _descriptor(root, section, patient, "spot_coordinates", coords)]
        descriptors.extend(files)
        section_data.append((section, patient, files))
    catalog = root / "manifests" / "public_data_b11.json"
    _json(catalog, {"schema_version": 1, "sections": 10, "core_files": descriptors})
    catalog_sha = _sha(catalog)
    encoder_sha = _sha(root / "src" / "frozen_kaiko_encoder.py")
    adapter_sha = _sha(root / "src" / "stnet_input.py")
    model = {"weight_path": weight.relative_to(root).as_posix(),
             "weight_local_sha256": _sha(weight), "license_sha256": _sha(license_path),
             "release_tag": "fixture"}
    preprocessing = {"image": "224 RGB round-half-even", "resize": None}
    source_bindings = {"encoder_code_sha256": encoder_sha,
                       "adapter_code_sha256": adapter_sha,
                       "resource_manifest_sha256": _sha(resource),
                       "input_manifest_sha256": catalog_sha,
                       "catalog_manifest_sha256": catalog_sha}
    qc_sections, receipt_sections, artifacts = [], [], []
    masks = [float(16 * mask.bit_count()) for mask in range(16)]
    for section, patient, files in section_data:
        ids = [item[0] for item in SPOTS]
        overlay = f"{section}-overlay.png"
        crops = [f"{section}-crop-{j}.png" for j in range(5)]
        for name in (overlay, *crops):
            Image.new("RGB", (2, 2), (80, 90, 100)).save(root / name)
        qc_sections.append({"section": section, "patient": patient,
            "review_status": "pass_coarse_structural_plausibility", "reviewer": "fixture",
            "reviewed_at_utc": "2026-09-24T00:00:00Z", "overlay_path": overlay,
            "review_crop_paths": crops,
            "retained_spot_ids": ids, "excluded_coordinate_ids": [], "excluded_count_ids": [],
            "region_mask_area_px2": masks, "estimated_mpp": 20.0,
            "region_mask_spot_counts": [16 * mask.bit_count() for mask in range(16)],
            "region_mask_nominal_area_um2": [area * 400.0 for area in masks]})
        provenance = {"schema": "virtualst.frozen_kaiko_embeddings.v1",
            "section": section, "source_patient_label": patient,
            "input_manifest_sha256": catalog_sha, "catalog_manifest_sha256": catalog_sha,
            "source_files": [{k: d[k] for k in ("role", "sha256", "bytes", "destination")}
                             for d in files],
            "model_weight_local_sha256": model["weight_local_sha256"],
            "encoder_code_sha256": encoder_sha, "adapter_code_sha256": adapter_sha,
            "preprocessing": preprocessing}
        npz = root / "data" / "derived" / "encoder" / f"{section}.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz, schema=np.asarray("virtualst.frozen_kaiko_embeddings.v1"),
            section_id=np.asarray(section), patient_id=np.asarray(patient),
            spot_ids=np.asarray(ids, dtype=np.str_),
            xy=np.asarray([(x, y) for _, x, y, *_ in SPOTS], dtype=np.float64),
            center_xy=np.asarray([(round(x), round(y)) for _, x, y, *_ in SPOTS], dtype=np.int64),
            grid_row_col=np.asarray([(row, col) for *_, row, col in SPOTS], dtype=np.int64),
            embeddings=np.zeros((64, 768), dtype=np.float32),
            provenance_json=np.asarray(json.dumps(provenance)))
        receipt_sections.append({"section": section, "patient_id": patient,
            "status": "complete", "spot_count": 64, "gene_count": len(GENES),
            "gene_id_sha256": driver._hash_ids(GENES),
            "source_files": provenance["source_files"],
            "output": npz.relative_to(root).as_posix(), "output_sha256": _sha(npz)})
        artifacts.append({"section": section, "embedding_path": npz.relative_to(root).as_posix(),
                          "embedding_sha256": _sha(npz),
                          "encoder_receipt_path": "experiments/encoder_complete.json",
                          "resource_manifest_path": resource.relative_to(root).as_posix(),
                          "resource_manifest_sha256": _sha(resource)})
    receipt = root / "experiments" / "encoder_complete.json"
    _json(receipt, {"schema": "virtualst.frozen_kaiko_extraction_receipt.v1",
        "status": "complete", "model": model, "preprocessing": preprocessing,
        "source_bindings": source_bindings, "sections": receipt_sections})
    for artifact in artifacts:
        artifact["encoder_receipt_sha256"] = _sha(receipt)
    qc = root / "manifests" / "r0_cohort_qc.json"
    _json(qc, {"schema": driver.QC_SCHEMA, "sections": qc_sections})
    config = {"schema": driver.CONFIG_SCHEMA, "seed": driver.SEED,
        "max_readout_cpu_seconds": 1800,
        "max_derived_output_bytes": driver.MAX_DERIVED_BYTES,
        "max_count_cache_bytes": driver.MAX_COUNT_CACHE_BYTES,
        "min_available_memory_bytes": 0, "max_rss_bytes": 8 * 1024**3,
        "catalog_manifest_path": catalog.relative_to(root).as_posix(),
        "catalog_manifest_sha256": catalog_sha, "protocol_sha256": _sha(protocol),
        "cohort_qc_path": qc.relative_to(root).as_posix(), "cohort_qc_sha256": _sha(qc),
        "encoder_artifacts": artifacts,
        "count_cache_dir": "data/derived/R0_counts",
        "output_dir": "data/derived/R0_STNET/fixture_run",
        "summary_path": "experiments/R0_STNET/fixture_summary.json"}
    config_path = root / "manifests" / "r0_run.json"
    _json(config_path, config)
    return config_path, config


class DriverFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config_path, self.config = _fixture(self.root)

    def _save_config(self) -> None:
        _json(self.config_path, self.config)

    def test_preflight_freezes_headers_roles_and_embedding_identity(self) -> None:
        prepared = driver.prepare_run(self.config_path, repository_root=self.root)
        freeze = driver.frozen_plan(prepared)
        self.assertEqual(len(prepared.plans), 10)
        self.assertEqual(prepared.common_gene_ids, GENES)
        self.assertEqual(len(prepared.roles), 5)
        self.assertEqual(sum(len(role.evaluation) for role in prepared.roles), 10)
        self.assertEqual(freeze["common_gene_header_sha256"], driver._hash_ids(GENES))
        self.assertEqual(prepared.count_cache_lower_payload_bytes, 10 * 64 * 8 * 4)
        self.assertEqual(prepared.count_cache_upper_bound_bytes,
                         10 * (64 * 8 * 8 + driver.COUNT_CACHE_OVERHEAD_PER_SECTION))
        self.assertFalse(prepared.output_dir.exists())

    def test_preflight_rejects_npz_hash_and_receipt_provenance_drift(self) -> None:
        item = self.config["encoder_artifacts"][0]
        item["embedding_sha256"] = "0" * 64
        self._save_config()
        with self.assertRaisesRegex(ValueError, "embedding file differs|SHA-256"):
            driver.prepare_run(self.config_path, repository_root=self.root)
        item["embedding_sha256"] = next(x for x in json.loads((self.root / "experiments" /
            "encoder_complete.json").read_text())["sections"] if x["section"] == item["section"])["output_sha256"]
        item["encoder_receipt_sha256"] = "f" * 64
        self._save_config()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            driver.prepare_run(self.config_path, repository_root=self.root)

    def test_qc_selection_refusal_and_existing_output_refusal(self) -> None:
        qc_path = self.root / self.config["cohort_qc_path"]
        qc = json.loads(qc_path.read_text())
        qc["sections"].pop()
        _json(qc_path, qc)
        self.config["cohort_qc_sha256"] = _sha(qc_path)
        self._save_config()
        with self.assertRaisesRegex(ValueError, "enumerate every B11 section"):
            driver.prepare_run(self.config_path, repository_root=self.root)
        qc_path, self.config = _fixture_again(self.root, self.config_path)
        prepared = driver.prepare_run(self.config_path, repository_root=self.root)
        prepared.output_dir.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            driver.prepare_run(self.config_path, repository_root=self.root)

    def test_count_cache_is_memmap_and_refuses_tampered_reuse(self) -> None:
        prepared = driver.prepare_run(self.config_path, repository_root=self.root)
        plan = prepared.plans[0]
        source = stnet_input.load_section(prepared.catalog_path, plan.section,
            repository_root=self.root, catalog_manifest_path=prepared.catalog_path)
        cached = driver._cache_counts(prepared, plan, source)
        self.assertIsInstance(cached, np.memmap)
        self.assertEqual(cached.dtype, np.dtype("uint32"))
        self.assertTrue(np.array_equal(cached, source.counts))
        self.assertTrue(np.array_equal(driver._cache_counts(prepared, plan, source), cached))
        path = prepared.count_cache_dir / plan.section / "counts.npy"
        with path.open("r+b") as handle:
            handle.seek(-1, 2)
            handle.write(b"x")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            driver._cache_counts(prepared, plan, source)

    def test_count_cache_promotes_values_above_uint32_without_wraparound(self) -> None:
        prepared = driver.prepare_run(self.config_path, repository_root=self.root)
        plan = prepared.plans[0]
        source = stnet_input.load_section(prepared.catalog_path, plan.section,
            repository_root=self.root, catalog_manifest_path=prepared.catalog_path)
        high = source.counts.copy()
        high[0, 0] = np.iinfo(np.uint32).max + 1
        synthetic_source = replace(source, counts=high)
        cached = driver._cache_counts(prepared, plan, synthetic_source)
        self.assertEqual(cached.dtype, np.dtype("int64"))
        self.assertEqual(int(cached[0, 0]), np.iinfo(np.uint32).max + 1)

    def test_count_cache_budget_rejects_before_allocation_and_counts_partial_files(self) -> None:
        self.config["max_count_cache_bytes"] = 1000
        self._save_config()
        with self.assertRaisesRegex(OSError, "upper estimate exceeds"):
            driver.prepare_run(self.config_path, repository_root=self.root)
        self.config["max_count_cache_bytes"] = driver.MAX_COUNT_CACHE_BYTES
        self._save_config()
        prepared = driver.prepare_run(self.config_path, repository_root=self.root)
        plan = prepared.plans[0]
        source = stnet_input.load_section(prepared.catalog_path, plan.section,
            repository_root=self.root, catalog_manifest_path=prepared.catalog_path)
        prepared.count_cache_dir.mkdir(parents=True)
        partial = prepared.count_cache_dir / "interrupted.tmp"
        partial.write_bytes(b"x" * 128)
        self.assertEqual(driver._cache_disk_bytes(prepared.count_cache_dir), 128)
        tiny = replace(prepared, config={**prepared.config, "max_count_cache_bytes": 1024})
        with self.assertRaisesRegex(OSError, "before allocation"):
            driver._cache_counts(tiny, plan, source)
        self.assertFalse((prepared.count_cache_dir / plan.section).exists())

    def test_only_missing_complete_residual_is_soft_availability(self) -> None:
        roles = SimpleNamespace(fold=0, residual=("P0", "P1"))
        def output(patient, section, array):
            return SimpleNamespace(fold=0, role="residual", arm="local_plus_section_mean",
                patient_id=patient, section_id=section, gene_ids=GENES,
                regional_error_standardized=array)
        full = np.zeros((4, 8))
        absent = full.copy()
        absent[0, 0] = np.nan
        good = output("P0", "S0", full)
        missing = output("P1", "S1", absent)
        fold = SimpleNamespace(roles=roles, selected_gene_ids=GENES, outputs=(good, missing))
        self.assertEqual(driver._missing_complete_residual_patients(fold,
            "local_plus_section_mean"), ({"patient_id": "P1", "section_ids": ["S1"],
                                          "complete_section_count": 0},))
        corrupted = absent.copy()
        corrupted[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "infinity"):
            driver._missing_complete_residual_patients(replace_namespace(fold,
                outputs=(good, output("P1", "S1", corrupted))), "local_plus_section_mean")
        with self.assertRaisesRegex(ValueError, "structural role/fold/gene mismatch"):
            driver._missing_complete_residual_patients(replace_namespace(fold,
                outputs=(good, replace_namespace(missing, gene_ids=GENES[::-1]))),
                "local_plus_section_mean")

    def test_failed_attempt_keeps_pre_fit_freeze_and_failed_receipt(self) -> None:
        prepared = driver.prepare_run(self.config_path, repository_root=self.root)
        with patch.object(driver.stnet_input, "load_section", side_effect=MemoryError("fixture limit")):
            with self.assertRaisesRegex(MemoryError, "fixture limit"):
                driver.execute_run(prepared)
        receipt = json.loads((prepared.output_dir / "receipt.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["failure_type"], "MemoryError")
        self.assertTrue((prepared.output_dir / "frozen_pre_fit.json").is_file())
        self.assertFalse(prepared.summary_path.exists())

    def test_patient_geometry_gate_requires_matching_pair_in_each_variant(self) -> None:
        shapes = ("propagated_diagonal_regional", "propagated_half_shrinkage")
        def result(pair_in_second_shape: bool):
            base = SimpleNamespace(section_id="S", gene_id="G",
                bad_targets=(1,), correct_targets=(2,))
            other = SimpleNamespace(section_id="S", gene_id="G",
                bad_targets=(1,), correct_targets=(3,))
            audits = [SimpleNamespace(cost_fraction=1.0, shape_name=shape,
                patient_id="P", inversions=(base if j == 0 or pair_in_second_shape else other,),
                feasible_matched_pair_count=1, inversion_count=1)
                for j, shape in enumerate(shapes)]
            return SimpleNamespace(inversion_audits=audits, patient_t={}, selections=())
        keys = ("local_plus_section_mean__raw", "local_plus_section_mean__bias_only",
                "local_plus_section_mean_smoothed__raw")
        outputs = {key: result(True) for key in keys}
        self.assertEqual(driver._geometry_summary(outputs, ("P",))[
            "patients_with_shared_pair_in_all_three_variants"], ["P"])
        outputs[keys[1]] = result(False)
        self.assertEqual(driver._geometry_summary(outputs, ("P",))[
            "patients_with_shared_pair_in_all_three_variants"], [])
        outputs.pop(keys[1])
        unavailable = {keys[1]: {"missing_residual_patients": [{"patient_id": "R"}]}}
        summary = driver._geometry_summary(outputs, ("P",), unavailable=unavailable)
        self.assertEqual(summary["patients_with_shared_pair_in_all_three_variants"], [])
        self.assertEqual(summary[keys[1]]["status"], "unavailable_missing_complete_residual")

    def test_fixed_decision_gate_uses_patient_mean_and_three_fold_conjunction(self) -> None:
        endpoint = {str(fold): {"evaluation_patients": {},
            "fold_mean_within_patient_he_high_minus_low_threshold_error":
                0.1 if fold < 3 else -0.1} for fold in range(5)}
        for index in range(10):
            endpoint[str(index // 2)]["evaluation_patients"][f"P{index}"] = {
                "contrast_mae_improvement_vs_mean_control": -2.0 if index == 9 else 0.1}
        geometry = {str(fold): {"patients_with_shared_pair_in_all_three_variants":
                   [f"P{2*fold}", f"P{2*fold+1}"] if fold < 3 else []}
                   for fold in range(5)}
        failed = driver._decision_gate_summary(endpoint, geometry)
        self.assertFalse(failed["descriptive_entry_gate_met"])
        self.assertEqual(failed["qualifying_patient_count"], 6)
        self.assertEqual(failed["qualifying_fold_count"], 3)
        self.assertLess(failed["patient_mean_mae_improvement"], 0)
        endpoint["4"]["evaluation_patients"]["P9"]["contrast_mae_improvement_vs_mean_control"] = 0.1
        self.assertTrue(driver._decision_gate_summary(endpoint, geometry)["descriptive_entry_gate_met"])

    def test_patient_endpoint_excludes_unknown_truth_and_balances_genes(self) -> None:
        region = np.repeat(np.arange(4), 8)
        xy = np.column_stack((region.astype(float), np.arange(32, dtype=float)))
        features = np.column_stack((region.astype(float), np.zeros(32))).astype(np.float32)
        def record(patient: str):
            return SectionRecord(f"{patient}_S", patient,
                tuple(f"{patient}_{i}" for i in range(32)), GENES, xy, features,
                np.ones((32, 8), dtype=np.uint32), "fixture_encoder")
        fit_record, eval_record = record("fit"), record("eval")
        fit_output = SimpleNamespace(arm="local_plus_section_mean", role="mean_fit",
            patient_id="fit", section_id=fit_record.section_id, region_index=region)
        observed = np.ones((3, 8))
        observed[2, 0] = np.nan
        prediction = np.ones((3, 8))
        prediction[2, 1] = 2.0
        failure = np.zeros((3, 8))
        failure[2, 0] = np.nan
        failure[2, 1] = 1.0
        shared = dict(role="evaluation", patient_id="eval", section_id=eval_record.section_id,
                      region_index=region, gene_ids=GENES, observed_contrast=observed)
        main = SimpleNamespace(**shared, arm="local_plus_section_mean",
            predicted_contrast=prediction, claim_direction=np.ones((3, 8), dtype=int),
            claim_failure=failure)
        control = SimpleNamespace(**shared, arm="mean_control",
                                  predicted_contrast=np.zeros((3, 8)))
        local = SimpleNamespace(**shared, arm="local_only",
                                predicted_contrast=np.ones((3, 8)))
        fold = SimpleNamespace(roles=SimpleNamespace(fold=0, mean_fit=("fit",),
            evaluation=("eval",)), feature_mean_meanfit=np.zeros(4),
            feature_sd_meanfit=np.ones(4), outputs=(fit_output, main, control, local))
        summary = driver._endpoint_summary(SimpleNamespace(folds=(fold,)),
                                           (fit_record, eval_record))
        patient = summary["0"]["evaluation_patients"]["eval"]
        self.assertEqual(patient["sections"][0]["valid_observed_contrast_count"], 23)
        self.assertEqual(patient["sections"][0]["unknown_observed_contrast_count"], 1)
        self.assertAlmostEqual(patient["contrast_mae_equal_section"], 1 / 24)
        self.assertAlmostEqual(patient["mean_control_contrast_mae_equal_section"], 1.0)
        self.assertAlmostEqual(patient["he_high_minus_low_threshold_error"], 1 / 7)


def _fixture_again(root: Path, config_path: Path) -> tuple[Path, dict]:
    # Restore only the QC ledger after a rejection; no derived run exists yet.
    qc_path = root / "manifests" / "r0_cohort_qc.json"
    qc = json.loads(qc_path.read_text())
    section = "P09_C1"
    qc["sections"].append({"section": section, "patient": "P09",
        "review_status": "pass_coarse_structural_plausibility", "reviewer": "fixture",
        "reviewed_at_utc": "2026-09-24T00:00:00Z", "overlay_path": f"{section}-overlay.png",
        "review_crop_paths": [f"{section}-crop-{j}.png" for j in range(5)],
        "retained_spot_ids": [item[0] for item in SPOTS],
        "excluded_coordinate_ids": [], "excluded_count_ids": [],
        "region_mask_area_px2": [float(16 * mask.bit_count()) for mask in range(16)],
        "estimated_mpp": 20.0,
        "region_mask_spot_counts": [16 * mask.bit_count() for mask in range(16)],
        "region_mask_nominal_area_um2": [float(6400 * mask.bit_count()) for mask in range(16)]})
    _json(qc_path, qc)
    config = json.loads(config_path.read_text())
    config["cohort_qc_sha256"] = _sha(qc_path)
    _json(config_path, config)
    return qc_path, config


if __name__ == "__main__":
    unittest.main()
