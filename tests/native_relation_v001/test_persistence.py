"""Invented PMRI persistence boundaries; no fits, data or actual base weights."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np
import torch

from relation_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_preprocessing
from virtualst.native_relation_v001.contracts import CompiledRelationState, NativeImageEncoder, canonical
from virtualst.native_relation_v001.model import NativeRelationModel, RelationConfig, prediction_state_spec
from virtualst.native_relation_v001.persistence import load_h_only, save_h_only


def _sha(payload):
    return sha256(payload).hexdigest()


def _write_metadata(directory, metadata):
    metadata["identity"] = _sha(canonical({key: value for key, value in metadata.items() if key != "identity"}))
    (directory / "metadata.json").write_bytes(canonical(metadata))


def _npy_payload(array):
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=array.dtype.hasobject)
    return stream.getvalue()


def _npy_data(payload):
    stream = io.BytesIO(payload)
    version = np.lib.format.read_magic(stream)
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    reader(stream)
    return payload[stream.tell():]


def _make_model(*, mode="query"):
    encoder = NativeImageEncoder(backbone_factory(deepcopy(BASE_REFERENCE)),
        base_reference=deepcopy(BASE_REFERENCE), device="cpu")
    model = NativeRelationModel(encoder, make_preprocessing(),
        config=RelationConfig(width=4, heads=1, probe_width=2, code_width=3, seed=17, mode=mode))
    # Direct assignments distinguish saved state from factory initialization.
    # This is neither training nor a scientific efficacy simulation.
    with torch.no_grad():
        for index, parameter in enumerate(model.new_parameters()):
            parameter.add_(0.0001 * (index + 1))
        for index, parameter in enumerate(model.image_parameters()):
            parameter.add_(0.002 * (index + 1))
    patients = () if mode == "direct" else tuple(model.preprocessing.metadata["training_patient_ids"])
    p, g, r = len(patients), len(model.gene_ids), model.config.code_width
    codes = torch.arange(p*g*r, dtype=torch.float64).reshape(p, g, r) / 100
    available = torch.ones((p, g), dtype=torch.bool)
    if p:
        available[0, 0] = False
        codes[~available] = 0
    state = CompiledRelationState(patients, model.gene_ids,
        codes, available, model.prediction_identity(),
        {"kind": "constructed_only", "compiler_state_id": "no_fit"})
    model.install_codes(state)
    return model


class PersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="native_relation_persistence_")
        cls.root = Path(cls.temporary.name)
        cls.artifact = cls.root / "deployment"
        cls.model = _make_model()
        cls.model.training_state = {"optimizer": "excluded", "targets": "excluded"}
        cls.model.training_targets = torch.full((2, len(cls.model.gene_ids)), 77.0)
        cls.model.prefix_cache_payload = {"images": "excluded"}
        cls.metadata = save_h_only(cls.model, cls.artifact,
            ancestry={"kind": "constructed_only", "fit_receipt_id": "no_fit"})
        cls.original_files = {path.name: path.read_bytes() for path in cls.artifact.iterdir()}

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _copy(self, name):
        directory = self.root / name
        shutil.copytree(self.artifact, directory)
        return directory, deepcopy(self.metadata)

    def _members(self, directory):
        with zipfile.ZipFile(directory / "state.npz") as archive:
            return [(member.filename, archive.read(member)) for member in archive.infolist()]

    def _rewrite_archive(self, directory, metadata, members):
        stream = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
                for name, payload in members:
                    archive.writestr(name, payload)
        payload = stream.getvalue()
        (directory / "state.npz").write_bytes(payload)
        metadata["archive"].update(bytes=len(payload), sha256=_sha(payload))
        _write_metadata(directory, metadata)

    def _replace_array(self, directory, metadata, name, array, *, update_hashes=True):
        payload = _npy_payload(array)
        members = [(key, payload if key == name else value) for key, value in self._members(directory)]
        if update_hashes:
            metadata["arrays"][name].update(bytes=len(payload), sha256=_sha(payload), data_sha256=_sha(_npy_data(payload)))
        self._rewrite_archive(directory, metadata, members)

    def _array(self, name):
        with zipfile.ZipFile(self.artifact / "state.npz") as archive:
            return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)

    def _reject_before_factory(self, directory):
        calls = []

        def forbidden_factory(reference):
            calls.append(reference)
            raise AssertionError("Corrupt deployment reached caller factory")

        with self.assertRaises(ValueError):
            load_h_only(directory, backbone_factory=forbidden_factory)
        self.assertEqual(calls, [])

    def test_joint_inventory_source_closure_reload_and_frozen_versions(self):
        architecture = self.metadata["architecture"]
        specification = {"head." + name + ".npy": record for name, record in prediction_state_spec(architecture).items()}
        specification.update({"image." + name + ".npy": record
            for name, record in architecture["encoder"]["selected_state_spec"].items()})
        state = self.model.compiled_state
        specification.update({"compiled.codes.npy": {"shape": list(state.codes.shape), "dtype": "float64"},
            "compiled.available.npy": {"shape": list(state.available.shape), "dtype": "bool"}})
        self.assertEqual(set(self.metadata["arrays"]), set(specification))
        self.assertEqual(set(self.original_files), {"metadata.json", "state.npz"})
        with zipfile.ZipFile(self.artifact / "state.npz") as archive:
            self.assertEqual(set(archive.namelist()), set(specification))
            for member in archive.infolist():
                self.assertEqual(member.compress_type, zipfile.ZIP_STORED)
                array = np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
                self.assertEqual(list(array.shape), specification[member.filename]["shape"])
                self.assertEqual(str(array.dtype), specification[member.filename]["dtype"])
        new_files = {"__init__.py", "contracts.py", "model.py", "preprocessing.py", "relations.py", "training.py", "persistence.py"}
        old_files = {"__init__.py", "contracts.py", "encoder.py", "model.py", "preprocessing.py", "losses.py", "training.py", "persistence.py"}
        required = {"src/virtualst/native_relation_v001/" + name for name in new_files}
        required |= {"src/virtualst/native_query_v001/" + name for name in old_files}
        required.add("src/virtualst/__init__.py")
        self.assertTrue(required <= set(self.metadata["source_pins"]))
        self.assertEqual(self.metadata["compiled"]["identity"], state.identity)
        self.assertEqual(self.metadata["prediction_identity"], state.model_identity)
        self.assertFalse(any("compiled" in name for name in self.model.state_dict()))
        self.assertFalse(any(word in name for name in specification for word in ("moments", "targets", "optimizer", "cache")))
        calls, frozen = [], {}

        def factory(reference):
            calls.append(deepcopy(reference))
            backbone = backbone_factory(reference)
            for name, value in list(backbone.named_parameters()) + list(backbone.named_buffers()):
                if not NativeImageEncoder._selected(name):
                    frozen[name] = (value, value._version)
            return backbone

        loaded, metadata = load_h_only(self.artifact, backbone_factory=factory)
        self.assertEqual(calls, [BASE_REFERENCE])
        self.assertTrue(frozen)
        for name, (value, version) in frozen.items():
            with self.subTest(frozen_version=name):
                self.assertEqual(value._version, version)
        self.assertEqual(metadata, self.metadata)
        self.assertEqual(loaded.architecture(), architecture)
        self.assertEqual(loaded.compiled_state.identity, state.identity)
        self.assertEqual(set(loaded.state_dict()), set(self.model.state_dict()))
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(loaded.state_dict()[name], value), name)
        for name in ("training_state", "training_targets", "prefix_cache_payload"):
            self.assertFalse(hasattr(loaded, name))
        self.assertFalse(loaded.training)

    def test_fresh_process_new_h_and_requested_gene_order(self):
        new_h = make_batch(case_id="new_H", patient_id="new_patient", n=2, offset=0.31)
        requested = tuple(reversed(self.model.gene_ids))
        expected = self.model.predict_mean(new_h, gene_ids=requested).cpu().numpy()
        np.testing.assert_array_equal(expected, self.model.predict_mean(new_h).flip(1).cpu().numpy())
        output = self.root / "fresh_new_h_prediction.npy"
        repository = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        paths = [str(repository / "src"), str(Path(__file__).resolve().parent),
                 str(repository / "tests" / "native_query_v001")]
        if environment.get("PYTHONPATH"):
            paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        child = r"""
import sys
import numpy as np
import torch
from relation_fixture import BASE_REFERENCE, backbone_factory, make_batch
from virtualst.native_relation_v001.persistence import load_h_only
torch.set_num_threads(1)
calls = []
def factory(reference):
    assert reference == BASE_REFERENCE
    calls.append(reference)
    return backbone_factory(reference)
model, metadata = load_h_only(sys.argv[1], backbone_factory=factory)
assert len(calls) == 1
assert model.compiled_state.identity == metadata['compiled']['identity']
assert not hasattr(model, 'training_state')
batch = make_batch(case_id='new_H', patient_id='new_patient', n=2, offset=0.31)
prediction = model.predict_mean(batch, gene_ids=tuple(reversed(model.gene_ids)))
assert prediction.dtype == torch.float64
np.save(sys.argv[2], prediction.detach().cpu().numpy(), allow_pickle=False)
"""
        result = subprocess.run([sys.executable, "-c", child, str(self.artifact), str(output)],
            cwd=repository, env=environment, capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8000:])
        np.testing.assert_allclose(np.load(output, allow_pickle=False), expected, rtol=0, atol=1e-12)

    def test_direct_empty_reference_bank_and_query_minimum(self):
        direct = _make_model(mode="direct")
        directory = self.root / "direct_empty"
        save_h_only(direct, directory)
        loaded, _ = load_h_only(directory, backbone_factory=backbone_factory)
        self.assertEqual(tuple(loaded.compiled_state.codes.shape), (0, len(direct.gene_ids), 3))
        batch = make_batch(case_id="direct_new", patient_id="new_patient", offset=.27)
        self.assertTrue(torch.equal(loaded.predict_mean(batch), direct.predict_mean(batch)))
        directory, metadata = self._copy("query_single_patient")
        metadata["compiled"]["patient_ids"] = ["reference_0"]
        _write_metadata(directory, metadata)
        self._reject_before_factory(directory)
        fitted_patients = self.metadata["architecture"]["preprocessing_metadata"]["training_patient_ids"]
        self.assertEqual(self.metadata["compiled"]["patient_ids"], fitted_patients)
        for kind in ("wrong_order", "foreign_patient"):
            directory, metadata = self._copy("query_axis_" + kind)
            if kind == "wrong_order":
                metadata["compiled"]["patient_ids"] = list(reversed(fitted_patients))
            else:
                metadata["compiled"]["patient_ids"][0] = "outside_fitting_boundary"
            _write_metadata(directory, metadata)
            self._reject_before_factory(directory)
        direct_metadata = json.loads((self.root / "direct_empty" / "metadata.json").read_bytes())
        direct_metadata["compiled"]["patient_ids"] = list(fitted_patients)
        _write_metadata(self.root / "direct_empty", direct_metadata)
        self._reject_before_factory(self.root / "direct_empty")

    def test_stale_weight_code_binding_rejected_on_save_and_before_factory(self):
        model = _make_model()
        with torch.no_grad():
            next(iter(model.new_parameters())).add_(.01)
        destination = self.root / "stale_save"
        with self.assertRaises(ValueError):
            save_h_only(model, destination)
        self.assertFalse(destination.exists())
        for kind, prefix in (("head", "head."), ("image", "image.")):
            directory, metadata = self._copy("stale_" + kind)
            name = next(name for name, record in metadata["arrays"].items()
                if name.startswith(prefix) and record["dtype"] in ("float32", "float64"))
            value = self._array(name)
            value.flat[0] += .125
            # All byte/hash layers are resealed, leaving only old-code binding.
            self._replace_array(directory, metadata, name, value)
            self._reject_before_factory(directory)

    def test_compiled_payload_and_availability_rejected_before_factory(self):
        for kind in ("identity", "unavailable_nonzero", "availability_dtype", "codes_shape", "nonfinite"):
            directory, metadata = self._copy("compiled_" + kind)
            if kind == "identity":
                metadata["compiled"]["identity"] = "0" * 64
                _write_metadata(directory, metadata)
            elif kind == "availability_dtype":
                self._replace_array(directory, metadata, "compiled.available.npy", self._array("compiled.available.npy").astype(np.int64))
            else:
                value = self._array("compiled.codes.npy")
                if kind == "unavailable_nonzero":
                    value[0, 0, 0] = 1.
                elif kind == "codes_shape":
                    value = value.reshape(-1)
                else:
                    value[1, 0, 0] = np.inf
                self._replace_array(directory, metadata, "compiled.codes.npy", value)
            self._reject_before_factory(directory)

    def test_corrupt_json_source_inventory_and_archive_rejected_before_factory(self):
        for kind in ("duplicate_json", "metadata_identity", "source", "extra_manifest", "extra_file", "archive_hash"):
            directory, metadata = self._copy("corrupt_" + kind)
            if kind == "duplicate_json":
                raw = (directory / "metadata.json").read_bytes()
                (directory / "metadata.json").write_bytes(b'{"schema":"duplicate",' + raw[1:])
            elif kind == "metadata_identity":
                metadata["identity"] = "0" * 64
                (directory / "metadata.json").write_bytes(canonical(metadata))
            elif kind == "source":
                name = next(name for name in metadata["source_pins"] if "native_relation_v001" in name)
                metadata["source_pins"][name]["sha256"] = "0" * 64
                _write_metadata(directory, metadata)
            elif kind == "extra_manifest":
                metadata["arrays"]["compiled.raw_moments.npy"] = deepcopy(next(iter(metadata["arrays"].values())))
                _write_metadata(directory, metadata)
            elif kind == "extra_file":
                (directory / "optimizer.json").write_bytes(b"{}")
            else:
                raw = (directory / "state.npz").read_bytes()
                (directory / "state.npz").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
            self._reject_before_factory(directory)

    def test_duplicate_zip_and_npy_shape_dtype_nonfinite_hash_before_factory(self):
        for kind in ("duplicate", "extra"):
            directory, metadata = self._copy("zip_" + kind)
            members = self._members(directory)
            members[-1] = members[0] if kind == "duplicate" else ("../escape.npy", members[-1][1])
            self._rewrite_archive(directory, metadata, members)
            self._reject_before_factory(directory)
        name = "head.scales.npy"
        original = self._array(name)
        for kind in ("object", "dtype", "shape", "nonfinite", "hash"):
            directory, metadata = self._copy("npy_" + kind)
            if kind == "object":
                value = np.full(original.shape, "forbidden", dtype=object)
            elif kind == "dtype":
                value = original.astype(np.float32)
            elif kind == "shape":
                value = original.reshape(-1, 1)
            else:
                value = original.copy()
                value.flat[0] = np.nan if kind == "nonfinite" else value.flat[0] + .125
            self._replace_array(directory, metadata, name, value, update_hashes=kind != "hash")
            self._reject_before_factory(directory)

    def test_exclusive_destination_forbidden_payload_and_retained_write_failure(self):
        with self.assertRaises(FileExistsError):
            save_h_only(self.model, self.artifact)
        self.assertEqual({path.name: path.read_bytes() for path in self.artifact.iterdir()}, self.original_files)
        for key in ("counts", "optimizer", "prefix_cache", "moments", "fitting_images"):
            destination = self.root / ("forbidden_" + key)
            with self.assertRaises(ValueError):
                save_h_only(self.model, destination, ancestry={"nested": {key: "excluded"}})
            self.assertFalse(destination.exists())
        destination = self.root / "partial_write"
        original_open = Path.open

        def failing_open(path, *args, **kwargs):
            if path == destination / "metadata.json" and args and args[0] == "xb":
                raise OSError("constructed exclusive-write failure")
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", failing_open):
            with self.assertRaises(OSError):
                save_h_only(self.model, destination)
        self.assertTrue((destination / "state.npz").exists())
        receipt = (destination / "failure.json").read_bytes()
        self.assertLess(len(receipt), 512)
        self.assertFalse(json.loads(receipt)["complete_predictor"])
        self._reject_before_factory(destination)

    def test_wrong_frozen_base_rejected_after_one_factory_call(self):
        calls = []

        def wrong_base(reference):
            calls.append(deepcopy(reference))
            backbone = backbone_factory(reference)
            with torch.no_grad():
                for name, parameter in backbone.named_parameters():
                    if not NativeImageEncoder._selected(name):
                        parameter.add_(.25)
                        break
            return backbone

        with self.assertRaisesRegex(ValueError, "caller base/frozen prefix"):
            load_h_only(self.artifact, backbone_factory=wrong_base)
        self.assertEqual(calls, [BASE_REFERENCE])


if __name__ == "__main__":
    unittest.main()
