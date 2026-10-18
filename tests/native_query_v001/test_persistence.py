"""Constructed-only native-query deployment boundary checks.

No fit, real image reader, actual base weight, or scientific result is involved.
The single child process independently reconstructs NEW H-only views after save.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

import numpy as np
import torch

from fixture import BASE_REFERENCE, backbone_factory, make_batch, make_preprocessing
from virtualst.native_query_v001.contracts import canonical
from virtualst.native_query_v001.encoder import NativeImageEncoder
from virtualst.native_query_v001.model import NativeQueryModel, QueryConfig, prediction_state_spec
from virtualst.native_query_v001.persistence import load_h_only, save_h_only


def _sha(payload):
    return sha256(payload).hexdigest()


def _write_metadata(directory, metadata):
    metadata["identity"] = _sha(canonical({key: value for key, value in metadata.items()
                                         if key != "identity"}))
    (directory / "metadata.json").write_bytes(canonical(metadata))


def _npy_payload(array):
    stream = io.BytesIO()
    # The object test contains ordinary strings, never an executable object.
    np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=array.dtype.hasobject)
    return stream.getvalue()


def _npy_data(payload):
    stream = io.BytesIO(payload)
    version = np.lib.format.read_magic(stream)
    reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
              else np.lib.format.read_array_header_2_0)
    reader(stream)
    return payload[stream.tell():]


class PersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="native_query_persistence_")
        cls.root = Path(cls.temporary.name)
        cls.artifact = cls.root / "deployment"
        preprocessing = make_preprocessing()
        encoder = NativeImageEncoder(backbone_factory(deepcopy(BASE_REFERENCE)),
                                     base_reference=deepcopy(BASE_REFERENCE), device="cpu")
        cls.model = NativeQueryModel(encoder, preprocessing,
                                    config=QueryConfig(width=4, heads=1, seed=17))
        # Distinguish saved learned state from a newly initialized model/base.
        # These are direct constructed assignments, not optimizer/fitting steps.
        with torch.no_grad():
            for index, parameter in enumerate(cls.model.new_parameters()):
                parameter.add_(0.0001 * (index + 1))
            for index, parameter in enumerate(cls.model.image_parameters()):
                parameter.add_(0.002 * (index + 1))
        cls.model.training_state = {"optimizer": "excluded", "targets": "excluded"}
        cls.model.training_targets = torch.full((2, len(preprocessing.gene_ids)), 77.0)
        cls.model.prefix_cache_payload = {"images": "excluded"}
        cls.metadata = save_h_only(cls.model, cls.artifact,
            ancestry={"kind": "constructed_only", "fit_receipt_id": "no_fit"})
        cls.original_files = {path.name: path.read_bytes() for path in cls.artifact.iterdir()}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _copy(self, name):
        destination = self.root / name
        shutil.copytree(self.artifact, destination)
        return destination, deepcopy(self.metadata)

    def _members(self, directory):
        with zipfile.ZipFile(directory / "state.npz") as archive:
            return [(member.filename, archive.read(member)) for member in archive.infolist()]

    def _rewrite_archive(self, directory, metadata, members):
        stream = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED,
                                 allowZip64=False) as archive:
                for name, payload in members:
                    archive.writestr(name, payload)
        payload = stream.getvalue()
        (directory / "state.npz").write_bytes(payload)
        metadata["archive"].update(bytes=len(payload), sha256=_sha(payload))
        _write_metadata(directory, metadata)

    def _replace_array(self, directory, metadata, name, payload, *, update_hashes=True):
        members = [(key, payload if key == name else value)
                   for key, value in self._members(directory)]
        if update_hashes:
            metadata["arrays"][name].update(bytes=len(payload), sha256=_sha(payload),
                                             data_sha256=_sha(_npy_data(payload)))
        self._rewrite_archive(directory, metadata, members)

    def _reject_before_factory(self, directory):
        calls = []

        def forbidden_factory(reference):
            calls.append(reference)
            raise AssertionError("Corrupt state reached the backbone factory")

        with self.assertRaises(ValueError):
            load_h_only(directory, backbone_factory=forbidden_factory)
        self.assertEqual(calls, [])

    def test_exact_nonencoder_and_selected_tail_state_and_spec(self):
        architecture = self.metadata["architecture"]
        specification = {"head." + name + ".npy": record
                         for name, record in prediction_state_spec(architecture).items()}
        specification.update({"image." + name + ".npy": record
                              for name, record in architecture["encoder"]["selected_state_spec"].items()})
        state = {"head." + name + ".npy": value.detach().cpu().numpy()
                 for name, value in self.model.state_dict().items() if not name.startswith("encoder.")}
        state.update({"image." + name + ".npy": value.numpy()
                      for name, value in self.model.encoder.selected_state_dict().items()})
        self.assertEqual(set(state), set(specification))
        self.assertEqual(set(self.metadata["arrays"]), set(specification))
        self.assertEqual(set(self.original_files), {"metadata.json", "state.npz"})
        with zipfile.ZipFile(self.artifact / "state.npz") as archive:
            self.assertEqual(set(archive.namelist()), set(specification))
            for member in archive.infolist():
                with self.subTest(name=member.filename):
                    self.assertEqual(member.compress_type, zipfile.ZIP_STORED)
                    array = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
                    self.assertEqual(list(array.shape), specification[member.filename]["shape"])
                    self.assertEqual(str(array.dtype), specification[member.filename]["dtype"])
                    np.testing.assert_array_equal(array, state[member.filename])
        self.assertTrue(all(name.startswith(("image.blocks.11.", "image.norm."))
                            for name in state if name.startswith("image.")))
        self.assertEqual(self.metadata["preprocessing"]["identity"], self.model.preprocessing.identity)
        self.assertFalse(any("training_state" in key or "training_targets" in key
                             or "prefix_cache" in key for key in specification))
        self.assertNotIn("optimizer", self.metadata)
        self.assertNotIn("targets", self.metadata)
        self.assertIn("src/virtualst/native_query_v001/training.py", self.metadata["source_pins"])

        calls, frozen_at_factory = [], {}

        def factory(reference):
            calls.append(deepcopy(reference))
            backbone = backbone_factory(reference)
            for name, value in list(backbone.named_parameters()) + list(backbone.named_buffers()):
                if not name.startswith(("blocks.11.", "norm.")):
                    frozen_at_factory[name] = (value, value._version)
            return backbone

        loaded, metadata = load_h_only(self.artifact, backbone_factory=factory)
        self.assertEqual(calls, [BASE_REFERENCE])
        self.assertTrue(frozen_at_factory)
        for name, (value, original_version) in frozen_at_factory.items():
            with self.subTest(frozen_version=name):
                self.assertEqual(value._version, original_version)
        self.assertEqual(metadata, self.metadata)
        self.assertEqual(loaded.architecture(), architecture)
        expected_state = self.model.state_dict()
        actual_state = loaded.state_dict()
        self.assertEqual(set(actual_state), set(expected_state))
        for name, expected in expected_state.items():
            with self.subTest(reloaded=name):
                self.assertEqual(actual_state[name].dtype, expected.dtype)
                self.assertTrue(torch.equal(actual_state[name], expected))
        self.assertFalse(hasattr(loaded, "training_state"))
        self.assertFalse(hasattr(loaded, "training_targets"))
        self.assertFalse(hasattr(loaded, "prefix_cache_payload"))
        self.assertFalse(loaded.training)

    def test_fresh_process_new_h_and_requested_gene_order(self):
        new_h = make_batch(case_id="new_H", patient_id="new_patient", n=2, offset=0.31)
        requested = tuple(reversed(self.model.gene_ids))
        self.assertGreater(len(requested), 1)
        full = self.model.predict_mean(new_h)
        expected = self.model.predict_mean(new_h, gene_ids=requested).cpu().numpy()
        np.testing.assert_array_equal(expected, full.flip(1).cpu().numpy())
        output = self.root / "fresh_new_h_prediction.npy"
        repository = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        paths = [str(repository / "src"), str(Path(__file__).resolve().parent)]
        if environment.get("PYTHONPATH"):
            paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        child = r"""
import sys
import numpy as np
import torch
from fixture import BASE_REFERENCE, backbone_factory, make_batch
from virtualst.native_query_v001.persistence import load_h_only
torch.set_num_threads(1)
calls = []
def factory(reference):
    assert reference == BASE_REFERENCE
    calls.append(reference)
    return backbone_factory(reference)
model, metadata = load_h_only(sys.argv[1], backbone_factory=factory)
assert len(calls) == 1
assert not hasattr(model, "training_state")
batch = make_batch(case_id="new_H", patient_id="new_patient", n=2, offset=0.31)
requested = tuple(reversed(model.gene_ids))
prediction = model.predict_mean(batch, gene_ids=requested)
assert prediction.dtype == torch.float64
np.save(sys.argv[2], prediction.detach().cpu().numpy(), allow_pickle=False)
"""
        result = subprocess.run([sys.executable, "-c", child, str(self.artifact), str(output)],
                                cwd=repository, env=environment, capture_output=True,
                                text=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8000:])
        observed = np.load(output, allow_pickle=False)
        self.assertEqual(observed.dtype, np.dtype("float64"))
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)

    def test_existing_destination_and_forbidden_ancestry(self):
        with self.assertRaises(FileExistsError):
            save_h_only(self.model, self.artifact)
        self.assertEqual({path.name: path.read_bytes() for path in self.artifact.iterdir()},
                         self.original_files)
        for key in ("counts", "optimizer", "prefix_cache"):
            with self.subTest(key=key):
                destination = self.root / ("forbidden_" + key)
                with self.assertRaises(ValueError):
                    save_h_only(self.model, destination, ancestry={"nested": {key: "forbidden"}})
                self.assertFalse(destination.exists())

    def test_duplicate_json_and_metadata_identity_rejected_before_factory(self):
        directory, _ = self._copy("duplicate_json")
        encoded = (directory / "metadata.json").read_bytes()
        # Duplicate an existing top-level key without changing the original one.
        (directory / "metadata.json").write_bytes(b'{"schema":"duplicate",' + encoded[1:])
        self._reject_before_factory(directory)
        directory, metadata = self._copy("metadata_identity")
        metadata["identity"] = "0" * 64
        (directory / "metadata.json").write_bytes(canonical(metadata))
        self._reject_before_factory(directory)

    def test_duplicate_and_extra_zip_members_rejected_before_factory(self):
        for kind in ("duplicate", "extra"):
            with self.subTest(kind=kind):
                directory, metadata = self._copy("zip_" + kind)
                members = self._members(directory)
                # Keep the declared member count unchanged to reach name checks.
                members[-1] = members[0] if kind == "duplicate" else ("extra.npy", members[-1][1])
                self._rewrite_archive(directory, metadata, members)
                self._reject_before_factory(directory)

    def test_npy_object_dtype_shape_and_nonfinite_rejected_before_factory(self):
        name = "head.gene_skip.npy"
        with zipfile.ZipFile(self.artifact / "state.npz") as archive:
            original = np.load(io.BytesIO(archive.read(name)), allow_pickle=False)
        for kind in ("object", "dtype", "shape", "nonfinite"):
            with self.subTest(kind=kind):
                directory, metadata = self._copy("npy_" + kind)
                if kind == "object":
                    array = np.full(original.shape, "forbidden", dtype=object)
                elif kind == "dtype":
                    array = original.astype(np.float32)
                elif kind == "shape":
                    array = original.reshape(-1)
                else:
                    array = original.copy()
                    array.flat[0] = np.nan
                payload = _npy_payload(array)
                # Keep manifest dtype/shape as the lawful declaration; reseal all
                # integrity hashes so NPY validation itself must reject damage.
                if kind in ("object", "dtype"):
                    payload += b"\0" * max(0, original.nbytes + 128 - len(payload))
                self._replace_array(directory, metadata, name, payload)
                self._reject_before_factory(directory)

    def test_array_and_archive_hash_rejected_before_factory(self):
        directory, metadata = self._copy("array_hash")
        name, original = self._members(directory)[0]
        payload = original[:-1] + bytes([original[-1] ^ 1])
        # Reseal only the outer archive: its member hash must still be checked.
        self._replace_array(directory, metadata, name, payload, update_hashes=False)
        self._reject_before_factory(directory)
        directory, _ = self._copy("archive_hash")
        payload = (directory / "state.npz").read_bytes()
        (directory / "state.npz").write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
        self._reject_before_factory(directory)

    def test_extra_manifest_and_directory_entry_rejected_before_factory(self):
        directory, metadata = self._copy("extra_manifest")
        metadata["arrays"]["head.undeclared.npy"] = deepcopy(next(iter(metadata["arrays"].values())))
        _write_metadata(directory, metadata)
        self._reject_before_factory(directory)
        directory, _ = self._copy("extra_file")
        (directory / "optimizer.json").write_bytes(b"{}")
        self._reject_before_factory(directory)

    def test_source_mismatch_rejected_before_factory(self):
        directory, metadata = self._copy("source_mismatch")
        source = next(iter(metadata["source_pins"]))
        metadata["source_pins"][source]["sha256"] = "0" * 64
        _write_metadata(directory, metadata)
        self._reject_before_factory(directory)

    def test_wrong_frozen_base_rejected_after_factory(self):
        calls = []

        def wrong_base(reference):
            calls.append(deepcopy(reference))
            backbone = backbone_factory(reference)
            with torch.no_grad():
                for name, parameter in backbone.named_parameters():
                    if not name.startswith(("blocks.11.", "norm.")):
                        parameter.add_(0.25)
                        break
                else:
                    raise AssertionError("Fixture requires a frozen base parameter")
            return backbone

        with self.assertRaisesRegex(ValueError, "caller base/frozen prefix"):
            load_h_only(self.artifact, backbone_factory=wrong_base)
        self.assertEqual(calls, [BASE_REFERENCE])


if __name__ == "__main__":
    unittest.main()
