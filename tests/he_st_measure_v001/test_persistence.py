"""H-only snapshot round trips and bounded/no-target-state rejection checks."""

import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch

from virtualst.he_st_measure_v001.contract import ImageInputs, TrainingRecord
from virtualst.he_st_measure_v001.model import MeasureModel
from virtualst.he_st_measure_v001.operator import SupportOperator
from virtualst.he_st_measure_v001.persistence import NativeMeanModel, MAX_STATE_BYTES


PRIMITIVE_COUNTS = {"measure_model_initializations": 0, "direct_encoder_initializations": 0,
                    "profile_initializer_writes": 0, "amplitude_initializer_writes": 0,
                    "state_initialization_copies": 0, "optimizer_calls": 0, "learning_updates": 0,
                    "invalid_state_mutations_for_rejection_checks": 0}
CHECK_ROOT = Path(__file__).resolve().parents[2] / "work/method_construction_20261016/he_st_measure_v001/model_checks"


def image_inputs(*, genes=("g1", "g2", "g3"), convention="synthetic_image_bag_v001", query=False):
    pixels = np.arange(36, dtype=np.float64).reshape(3, 3, 2, 2) / 35.0
    if query:
        pixels = 1.0 - pixels
    operator = SupportOperator.from_dense(
        np.array([[0.25, 0.75, 0.0], [0.0, 0.4, 0.6]]) if not query else np.array([[0.4, 0.2, 0.4]]),
        convention=convention)
    return ImageInputs(pixels, operator, genes, "source_query" if query else "source_fit",
                       "section_query" if query else "section_fit", "image_query" if query else "image_fit")


def new_snapshot(**kwargs):
    PRIMITIVE_COUNTS["measure_model_initializations"] += 1
    model = MeasureModel(**kwargs)
    image = image_inputs()
    return model, image, NativeMeanModel.from_model(model, image)


def read_metadata(directory):
    return json.loads((directory / "metadata.json").read_text(encoding="utf-8"))


def write_metadata(directory, metadata):
    (directory / "metadata.json").write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        CHECK_ROOT.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="unit_", dir=CHECK_ROOT)
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)

    def test_exact_model_snapshot_reload_and_new_h_only_query(self):
        model, image, snapshot = new_snapshot()
        with torch.no_grad():
            expected = model(torch.from_numpy(image.pixels.copy()), image.operator).numpy()
        np.testing.assert_array_equal(snapshot.predict(image), expected)
        saved = snapshot.save(self.directory)
        self.assertEqual(saved, self.directory / "metadata.json")
        reloaded = NativeMeanModel.load(self.directory)
        np.testing.assert_array_equal(reloaded.predict(image), expected)
        query = image_inputs(query=True)
        np.testing.assert_array_equal(reloaded.predict(query), snapshot.predict(query))
        self.assertEqual(reloaded.predict(query).shape, (1, 3))
        self.assertNotEqual(query.identity, image.identity)
        self.assertEqual(reloaded.metadata["fit_ancestry"]["source_group"], "source_fit")
        self.assertEqual(reloaded.metadata["image_schema"]["gene_ids"], ["g1", "g2", "g3"])
        self.assertEqual({path.name for path in self.directory.iterdir()}, {"metadata.json", "state.npz"})

    def test_snapshot_prediction_and_nested_metadata_are_immutable(self):
        model, image, snapshot = new_snapshot()
        original = snapshot.predict(image)
        with self.assertRaises(ValueError):
            original.setflags(write=True)
        with self.assertRaises(ValueError):
            snapshot._state[0][1].setflags(write=True)
        metadata = snapshot.metadata
        metadata["image_schema"]["gene_ids"][0] = "foreign"
        model.set_amplitude_bias(2.0)
        PRIMITIVE_COUNTS["amplitude_initializer_writes"] += 1
        np.testing.assert_array_equal(snapshot.predict(image), original)
        self.assertEqual(snapshot.metadata["image_schema"]["gene_ids"][0], "g1")

    def test_pooled_snapshot_uses_identical_functional_forward(self):
        model, image, snapshot = new_snapshot(pooling="destructive_spatial_mean")
        with torch.no_grad():
            expected = model(torch.from_numpy(image.pixels.copy()), image.operator).numpy()
        np.testing.assert_array_equal(snapshot.predict(image), expected)

    def test_gene_order_convention_and_foreign_object_rejected(self):
        _, image, snapshot = new_snapshot()
        with self.assertRaises(ValueError):
            snapshot.predict(image_inputs(genes=("g2", "g1", "g3")))
        with self.assertRaises(ValueError):
            snapshot.predict(image_inputs(convention="foreign_capture"))
        with self.assertRaises(TypeError):
            snapshot.predict({"pixels": image.pixels, "counts": np.ones((2, 3))})
        training = TrainingRecord(image, np.ones((2, 3), dtype=np.float64), np.ones((2, 3), dtype=np.bool_),
                                  np.ones(2, dtype=np.float64), truth_input_id="expected_law_source")
        with self.assertRaises(TypeError):
            snapshot.predict(training)
        with self.assertRaises(TypeError):
            NativeMeanModel.from_model(object(), image)

    def test_count_state_nonfinite_and_failed_fit_report_rejected(self):
        model, image, _ = new_snapshot()
        for report in ({"counts": [[1, 2, 3]]}, {"cost": {"depth": [2.0]}},
                       {"initialization": np.ones(3)}, {"objective_final": float("nan")},
                       {"status": "NUMERICAL_FAILURE"}, {"deployable": False}):
            with self.assertRaises((ValueError, TypeError)):
                NativeMeanModel.from_model(model, image, report)
        with torch.no_grad():
            model.gate_head.weight[0, 0] = float("inf")
        PRIMITIVE_COUNTS["invalid_state_mutations_for_rejection_checks"] += 1
        with self.assertRaises(ValueError):
            NativeMeanModel.from_model(model, image)

    def test_finite_logits_with_underflowed_gate_rejected(self):
        model, image, _ = new_snapshot()
        with torch.no_grad():
            model.gate_head.bias.copy_(torch.tensor([-10000.0, 10000.0], dtype=torch.float64))
        PRIMITIVE_COUNTS["invalid_state_mutations_for_rejection_checks"] += 1
        with self.assertRaises(ValueError):
            model.components(torch.from_numpy(image.pixels.copy()))
        with self.assertRaises(ValueError):
            NativeMeanModel.from_model(model, image)

    def test_tensor_archive_hash_and_unknown_metadata_rejected(self):
        _, _, snapshot = new_snapshot()
        snapshot.save(self.directory)
        original = (self.directory / "state.npz").read_bytes()
        (self.directory / "state.npz").write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with self.assertRaises(ValueError):
            NativeMeanModel.load(self.directory)
        (self.directory / "state.npz").write_bytes(original)
        metadata = read_metadata(self.directory)
        metadata["target_counts"] = [[1.0]]
        write_metadata(self.directory, metadata)
        with self.assertRaises(ValueError):
            NativeMeanModel.load(self.directory)

    def test_oversize_and_architecture_shape_rejected_before_tensor_allocation(self):
        _, _, snapshot = new_snapshot()
        snapshot.save(self.directory)
        metadata = read_metadata(self.directory)
        metadata["archive"]["bytes"] = MAX_STATE_BYTES + 1
        write_metadata(self.directory, metadata)
        with self.assertRaises(ValueError):
            NativeMeanModel.load(self.directory)
        metadata["archive"]["bytes"] = (self.directory / "state.npz").stat().st_size
        metadata["architecture"]["hidden"] = 100000000
        write_metadata(self.directory, metadata)
        with self.assertRaises(ValueError):
            NativeMeanModel.load(self.directory)

    def test_extra_archive_member_rejected_even_with_rehashed_manifest(self):
        _, _, snapshot = new_snapshot()
        snapshot.save(self.directory)
        metadata = read_metadata(self.directory)
        archive_path = self.directory / "state.npz"
        with zipfile.ZipFile(archive_path, "a", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("foreign_count_state.npy", b"not accepted")
        raw = archive_path.read_bytes()
        metadata["archive"]["bytes"] = len(raw)
        metadata["archive"]["sha256"] = hashlib.sha256(raw).hexdigest()
        write_metadata(self.directory, metadata)
        with self.assertRaises(ValueError):
            NativeMeanModel.load(self.directory)

    def test_duplicate_json_key_rejected(self):
        _, _, snapshot = new_snapshot()
        snapshot.save(self.directory)
        path = self.directory / "metadata.json"
        original = path.read_text(encoding="utf-8")
        path.write_text('{"schema":"foreign",' + original[1:], encoding="utf-8")
        with self.assertRaises(ValueError):
            NativeMeanModel.load(self.directory)

    def test_object_header_rejected_even_with_rehashed_manifest(self):
        _, _, snapshot = new_snapshot()
        snapshot.save(self.directory)
        metadata = read_metadata(self.directory)
        original = (self.directory / "state.npz").read_bytes()
        with zipfile.ZipFile(io.BytesIO(original)) as archive:
            parts = {entry.filename: archive.read(entry) for entry in archive.infolist()}
        first = metadata["archive"]["tensors"][0]
        buffer = io.BytesIO()
        # Header-only malicious member: no pickle is created or executed.
        np.lib.format.write_array_header_1_0(buffer, {"descr": "|O", "fortran_order": False,
                                                    "shape": tuple(first["shape"])})
        parts[first["member"]] = buffer.getvalue()
        first["npy_bytes"] = len(buffer.getvalue())
        first["sha256"] = hashlib.sha256(buffer.getvalue()).hexdigest()
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_STORED) as archive:
            for name, content in parts.items():
                archive.writestr(name, content)
        replacement = payload.getvalue()
        (self.directory / "state.npz").write_bytes(replacement)
        metadata["archive"]["bytes"] = len(replacement)
        metadata["archive"]["sha256"] = hashlib.sha256(replacement).hexdigest()
        write_metadata(self.directory, metadata)
        with self.assertRaises(ValueError):
            NativeMeanModel.load(self.directory)

    def test_reject_overwrite_and_fit_info_survives_reload(self):
        model, image, _ = new_snapshot()
        report = {"status": "MAX_STEPS", "deployable": True, "options": {"max_outer": 0},
                  "cost": {"optimizer_calls": 0}, "source_boundary": {"fit_ids": ["source_fit"]},
                  "initialization": {"selected_rows": [0, 1]}, "evidence_kind": "unfit_unit_check"}
        snapshot = NativeMeanModel.from_model(model, image, report)
        snapshot.save(self.directory)
        self.assertEqual(NativeMeanModel.load(self.directory).metadata["fit_info"], report)
        with self.assertRaises(FileExistsError):
            snapshot.save(self.directory)


if __name__ == "__main__":
    unittest.main()
