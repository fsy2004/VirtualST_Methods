"""NEW constructed persistence checks; no fit, selection, or scientific data."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np
import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.fused_native_v001.model import FusionModel
from virtualst.fused_native_v001.reference import ReferenceBank
from virtualst.fused_native_v001 import persistence as p


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _npy(array, version=(1, 0)):
    handle = io.BytesIO()
    np.lib.format.write_array(handle, array, version=version, allow_pickle=True)
    return handle.getvalue()


class PersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        base = Path(os.environ.get("VIRTUALST_PERSISTENCE_TEST_WORK",
                    Path(__file__).resolve().parents[2] / "work/method_construction_20261016/fused_native_v001/persistence_v014/standalone_cases"))
        base.mkdir(parents=True, exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="cases_", dir=base))

    def fixture(self):
        cases = []
        for index in range(2):
            cases.append(AtomicCase(
                f"case{index}", f"patient{index}",
                torch.tensor([[1., .2, .3], [.2, 1., .4]], dtype=torch.float32),
                torch.tensor([0, 1]), torch.tensor([0, 1]), torch.ones(2, dtype=torch.float64), 2,
                torch.tensor([[index + 1., 0.], [2., index + 3.]], dtype=torch.float64),
                torch.ones((2, 2), dtype=torch.bool), feature_identity="H-recipe-v1"))
        bank = ReferenceBank.from_cases(cases, ["gB", "gA"])
        model = FusionModel(3, ["gB", "gA"], hidden=4, shared_rank=2, latent_dim=2,
                            dtype=torch.float32)
        model.expected_feature_identity = "H-recipe-v1"
        model.reference_enabled = True
        model.joint_training_enabled = True
        directory = self.root / f"artifact_{len(list(self.root.iterdir())):04d}"
        p.save_h_only(model, bank, directory, ancestry={"card_id": "invented", "selected_control_index": 0})
        return model, bank, directory, cases

    def meta(self, directory):
        return json.loads((directory / "metadata.json").read_bytes())

    def write_meta(self, directory, metadata):
        (directory / "metadata.json").write_bytes(_encoded(metadata))

    def repack(self, directory, *, replace=None, extra=None, compression=zipfile.ZIP_STORED, duplicate=None, encrypted=False):
        metadata = self.meta(directory)
        with zipfile.ZipFile(directory / "state.npz") as archive:
            contents = [(item.filename, archive.read(item)) for item in archive.infolist()]
        if replace:
            contents = [(name, replace.get(name, payload)) for name, payload in contents]
            for name, payload in replace.items():
                if name in metadata["arrays"]:
                    record = metadata["arrays"][name]
                    record["bytes"] = len(payload)
                    record["sha256"] = _sha(payload)
                    # Object/format tests intentionally need only a matching file hash;
                    # raw data consistency is checked after the complete header pass.
                    if payload[:6] == b"\x93NUMPY":
                        version = payload[6:8]
                        width = 2 if version == b"\x01\x00" else 4
                        start = 8 + width + int.from_bytes(payload[8:8 + width], "little")
                        record["data_sha256"] = _sha(payload[start:])
                    if name.startswith("bank."):
                        metadata["bank"]["tensors"][name[5:-4]]["sha256"] = record["data_sha256"]
            body = {key: value for key, value in metadata["bank"].items() if key != "identity"}
            metadata["bank"]["identity"] = _sha(_encoded(body))
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=compression) as archive:
            for name, payload in contents:
                archive.writestr(name, payload)
            if extra:
                for name, payload in extra:
                    archive.writestr(name, payload)
            if duplicate:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    archive.writestr(duplicate, dict(contents)[duplicate])
        payload = bytearray(stream.getvalue())
        if encrypted:
            # Mark all local/central headers as encrypted without running encryption.
            for signature, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
                start = 0
                while (start := payload.find(signature, start)) >= 0:
                    payload[start + offset] |= 1
                    start += 4
        payload = bytes(payload)
        (directory / "state.npz").write_bytes(payload)
        metadata["archive"] = {"name": "state.npz", "bytes": len(payload), "sha256": _sha(payload)}
        self.write_meta(directory, metadata)

    def rejected_before_construction(self, directory):
        with patch.object(p.FusionModel, "__init__", side_effect=AssertionError("model constructed")) as model_init, \
             patch.object(p.ReferenceBank, "__init__", side_effect=AssertionError("bank constructed")) as bank_init, \
             patch.object(p.torch, "from_numpy", side_effect=AssertionError("tensor allocated")) as from_numpy:
            with self.assertRaises((ValueError, OSError, zipfile.BadZipFile)):
                p.load_h_only(directory)
            model_init.assert_not_called()
            bank_init.assert_not_called()
            from_numpy.assert_not_called()

    def test_mixed_dtypes_roundtrip_and_explicit_model_cast(self):
        model, bank, directory, cases = self.fixture()
        fresh = AtomicCase("new", "new-patient", cases[0].features + .125,
                           cases[0].row, cases[0].col, cases[0].weight, 2,
                           feature_identity="H-recipe-v1")
        before = model.predict_mean(fresh, bank)
        loaded, restored, metadata = p.load_h_only(directory)
        self.assertFalse(loaded.training)
        self.assertEqual(restored.identity, bank.identity)
        self.assertEqual(restored.base_keys.dtype, torch.float32)
        self.assertEqual(restored.values.dtype, torch.float64)
        self.assertTrue(loaded.reference_enabled)
        self.assertTrue(loaded.joint_training_enabled)
        torch.testing.assert_close(loaded.predict_mean(fresh, restored), before, rtol=0, atol=0)
        cast, cast_bank, _ = p.load_h_only(directory, dtype=torch.float64)
        self.assertEqual(cast.mean_bias.dtype, torch.float64)
        self.assertEqual(cast_bank.identity, bank.identity)
        self.assertEqual(cast_bank.base_keys.dtype, torch.float32)
        for patient in bank.fitted_patient_ids:
            torch.testing.assert_close(cast_bank.view(patient).values, bank.view(patient).values, rtol=0, atol=0)
        self.assertEqual(set(metadata["source_pins"]), set(p.SOURCE_FILES))
        self.assertEqual(metadata["config"]["reference_quality_features"], ["max_cosine", "normalized_entropy"])

    def test_saved_false_flags_evilbank_and_H_only_basis(self):
        model, bank, _, cases = self.fixture()
        model.reference_enabled = False
        model.joint_training_enabled = False
        directory = self.root / f"false_{len(list(self.root.iterdir())):04d}"
        p.save_h_only(model, bank, directory)
        loaded, _, metadata = p.load_h_only(directory)
        class EvilBank:
            def __getattribute__(self, name):
                raise AssertionError("disabled reference bank was accessed")
        class HOnly:
            features = cases[0].features + .27
            feature_identity = "H-recipe-v1"
            patient_id = "fresh"
            aggregate = cases[0].aggregate
            def __getattr__(self, name):
                if name in ("targets", "observed", "posterior"):
                    raise AssertionError("query RNA accessed")
                raise AttributeError(name)
        query = HOnly()
        torch.testing.assert_close(loaded.predict_mean(query, EvilBank()), loaded.predict_mean(query, None))
        query.feature_identity = "wrong-basis"
        with self.assertRaisesRegex(ValueError, "feature_identity"):
            loaded.predict_mean(query, EvilBank())
        self.assertEqual(metadata["flags"], {"reference_enabled": False, "joint_training_enabled": False})

    def test_source_config_flags_and_manifest_tampering(self):
        edits = [
            lambda m: m["source_pins"]["model.py"].update(sha256="0" * 64),
            lambda m: m["source_pins"]["model.py"].update(bytes=1),
            lambda m: m["source_pins"].update({"unexpected.py": {"bytes": 0, "sha256": "0" * 64}}),
            lambda m: m["config"].update(input_dim=2**40),
            lambda m: m["config"].update(hidden=True),
            lambda m: m["config"].update(reference_quality_features=["max_cosine"]),
            lambda m: m["config"].update(unexpected=1),
            lambda m: m["flags"].update(reference_enabled=1),
            lambda m: m["arrays"]["model.mean_bias.npy"].update(shape=[3]),
            lambda m: m["arrays"]["model.mean_bias.npy"].update(sha256="0" * 64),
            lambda m: m["bank"].update(identity="0" * 64),
            lambda m: m.update(expected_feature_identity=None),
            lambda m: m["arrays"]["model.reference_gate.bias.npy"].update(shape=[True]),
        ]
        for index, edit in enumerate(edits):
            with self.subTest(edit=index):
                _, _, directory, _ = self.fixture()
                metadata = self.meta(directory)
                edit(metadata)
                # Exercise dimensional/architecture checks even with recomputed config hash.
                if index in (3, 4, 5, 6):
                    metadata["config_sha256"] = _sha(_encoded(metadata["config"]))
                self.write_meta(directory, metadata)
                self.rejected_before_construction(directory)

    def test_json_duplicate_nonfinite_ancestry_and_size_bounds(self):
        for kind in ("duplicate", "nonfinite", "size", "ancestry"):
            with self.subTest(kind=kind):
                _, _, directory, _ = self.fixture()
                path = directory / "metadata.json"
                if kind == "duplicate":
                    path.write_bytes(b'{"schema":"duplicate",' + path.read_bytes()[1:])
                elif kind == "nonfinite":
                    path.write_bytes(path.read_bytes().replace(b'"ancestry":{', b'"bad":NaN,"ancestry":{', 1))
                elif kind == "size":
                    path.write_bytes(b" " * (p.MAX_METADATA_BYTES + 1))
                else:
                    metadata = self.meta(directory)
                    metadata["ancestry"] = {"nested": [[[[[[[[[[0]]]]]]]]]]}
                    self.write_meta(directory, metadata)
                self.rejected_before_construction(directory)

    def test_archive_hash_size_extra_duplicate_traversal_compression_encryption(self):
        for kind in ("hash", "size", "extra", "duplicate", "traversal", "compressed", "encrypted", "directory_extra", "directory_count"):
            with self.subTest(kind=kind):
                _, _, directory, _ = self.fixture()
                if kind == "hash":
                    path = directory / "state.npz"
                    data = bytearray(path.read_bytes()); data[50] ^= 1; path.write_bytes(data)
                elif kind == "size":
                    with (directory / "state.npz").open("r+b") as handle:
                        handle.truncate(p.MAX_ARCHIVE_BYTES + 1)
                elif kind in ("extra", "traversal"):
                    self.repack(directory, extra=[("extra.npy" if kind == "extra" else "../escape.npy", _npy(np.zeros(1)))])
                elif kind == "duplicate":
                    self.repack(directory, duplicate="model.mean_bias.npy")
                elif kind == "compressed":
                    self.repack(directory, compression=zipfile.ZIP_DEFLATED)
                elif kind == "encrypted":
                    self.repack(directory, encrypted=True)
                elif kind == "directory_extra":
                    (directory / "undeclared.txt").write_text("extra")
                else:
                    path = directory / "state.npz"
                    data = bytearray(path.read_bytes())
                    struct.pack_into("<HH", data, len(data) - 22 + 8, 257, 257)
                    path.write_bytes(data)
                    metadata = self.meta(directory)
                    metadata["archive"].update(sha256=_sha(data), bytes=len(data))
                    self.write_meta(directory, metadata)
                if kind == "directory_count":
                    with patch.object(p.zipfile, "ZipFile", side_effect=AssertionError("unbounded ZIP parser called")) as parser:
                        self.rejected_before_construction(directory)
                        parser.assert_not_called()
                else:
                    self.rejected_before_construction(directory)

    def test_npy_nonfinite_object_shape_fortran_version_header_and_dtype(self):
        for kind in ("nonfinite", "object", "shape", "fortran", "version3", "header", "header_type", "dtype", "v2"):
            with self.subTest(kind=kind):
                _, _, directory, _ = self.fixture()
                member = "model.image_adapter.weight.npy"
                array = np.zeros((4, 3), dtype=np.float32)
                if kind == "nonfinite":
                    array[0, 0] = np.inf
                elif kind == "object":
                    array = np.zeros((4, 3), dtype=object)
                elif kind == "shape":
                    array = np.zeros((3, 4), dtype=np.float32)
                elif kind == "fortran":
                    array = np.asfortranarray(array)
                elif kind == "dtype":
                    array = np.zeros((4, 3), dtype=np.int32)
                payload = _npy(array, version=(3, 0) if kind == "version3" else (2, 0) if kind == "v2" else (1, 0))
                if kind == "header":
                    payload = payload[:8] + struct.pack("<H", p.MAX_HEADER_BYTES + 1) + payload[10:]
                elif kind == "header_type":
                    member = "model.reference_gate.bias.npy"
                    header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (True,), }\n"
                    payload = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + bytes(4)
                self.repack(directory, replace={member: payload})
                if kind == "v2":
                    loaded, _, _ = p.load_h_only(directory)
                    self.assertEqual(tuple(loaded.image_adapter.weight.shape), (4, 3))
                else:
                    self.rejected_before_construction(directory)

    def test_all_headers_checked_before_array_payload_allocation(self):
        _, _, directory, _ = self.fixture()
        self.repack(directory, replace={"model.shared_programs.weight.npy": _npy(np.zeros((2, 3), dtype=np.float32))})
        with patch.object(p.np, "frombuffer", side_effect=AssertionError("array allocated")) as allocate:
            self.rejected_before_construction(directory)
            allocate.assert_not_called()

    def test_symlink_guards_and_exclusive_directory(self):
        model, bank, directory, _ = self.fixture()
        with self.assertRaises(FileExistsError):
            p.save_h_only(model, bank, directory)
        target = directory / "metadata.json"
        link = self.root / f"link_{len(list(self.root.iterdir())):04d}"
        try:
            link.symlink_to(directory, target_is_directory=True)
        except OSError:
            # Windows often denies creating symlinks without Developer Mode.
            # Simulate only the OS link predicate, keeping the parser guard real.
            original = Path.is_symlink
            with patch.object(Path, "is_symlink", lambda self: self == target or original(self)):
                self.rejected_before_construction(directory)
        else:
            self.rejected_before_construction(link)

    def test_save_rejects_nonjson_and_unsafe_flags_without_constructing(self):
        model, bank, _, _ = self.fixture()
        for ancestry in ({"callback": lambda x: x}, {"bad": float("nan")}, {"large": "a" * 8193}):
            with self.assertRaises(ValueError):
                p.save_h_only(model, bank, self.root / "must_not_exist", ancestry=ancestry)
        model.reference_enabled = 1
        with self.assertRaises(ValueError):
            p.save_h_only(model, bank, self.root / "must_not_exist")
        self.assertFalse((self.root / "must_not_exist").exists())


if __name__ == "__main__":
    unittest.main()
