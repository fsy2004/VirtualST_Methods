"""Focused NEW outer-state contracts; invented pixels, no scientific fit/base.

The frozen v002 parser/head-restore matrix is reused as earlier evidence. These
checks concern the coefficient/basis joint state and its outer base binding.
"""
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
import zipfile

import numpy as np
import torch

from envelope_fixture import (
    BASE_REFERENCE, backbone_factory, make_batch, make_compiled_base, make_envelope,
)
from virtualst.native_relation_v002 import persistence as base_persistence
from virtualst.native_envelope_v001.contracts import canonical
from virtualst.native_envelope_v001.model import NativeEnvelopePredictor, prediction_identity_from_state
from virtualst.native_envelope_v001.persistence import load_h_only, save_h_only


def _sha(payload):
    return sha256(payload).hexdigest()


def _write_metadata(directory, metadata):
    metadata["architecture_sha256"] = _sha(canonical(metadata["architecture"]))
    metadata["identity"] = _sha(canonical({key: value for key, value in metadata.items() if key != "identity"}))
    (directory / "envelope.json").write_bytes(canonical(metadata))


class EnvelopePersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="native_envelope_v001_persistence_")
        cls.root = Path(cls.temporary.name)
        cls.artifact = cls.root / "query_envelope"
        cls.model = make_envelope()
        cls.metadata = save_h_only(cls.model, cls.artifact,
            ancestry={"kind": "constructed_only", "fit_receipt_id": "no_fit"})

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _copy(self, name):
        destination = self.root / name
        shutil.copytree(self.artifact, destination)
        return destination, deepcopy(self.metadata)

    def _array(self, name):
        with zipfile.ZipFile(self.artifact / "envelope.npz") as archive:
            return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)

    def _replace_array(self, directory, metadata, name, value):
        buffer = io.BytesIO()
        np.lib.format.write_array(buffer, value, version=(1, 0), allow_pickle=False)
        replacement = buffer.getvalue()
        with zipfile.ZipFile(directory / "envelope.npz") as archive:
            members = [(member.filename, archive.read(member)) for member in archive.infolist()]
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
            for key, payload in members:
                archive.writestr(key, replacement if key == name else payload)
        payload = stream.getvalue()
        (directory / "envelope.npz").write_bytes(payload)
        metadata["arrays"][name].update(bytes=len(replacement), sha256=_sha(replacement),
            data_sha256=_sha(value.tobytes(order="C")))
        metadata["archive"].update(bytes=len(payload), sha256=_sha(payload))
        _write_metadata(directory, metadata)

    def _reject_before_factory(self, directory):
        calls = []

        def forbidden_factory(reference):
            calls.append(reference)
            raise AssertionError("Invalid outer envelope reached caller factory")

        with self.assertRaises(ValueError):
            load_h_only(directory, backbone_factory=forbidden_factory)
        self.assertEqual(calls, [])

    def test_joint_outer_inventory_exact32_sources_and_owned_state_restore(self):
        metadata = self.metadata
        self.assertEqual(metadata["schema"], "virtualst.native_envelope.h_only.v001")
        self.assertEqual(metadata["architecture"]["mixture_recipe"], "native_mixture_cpu64_v001")
        self.assertEqual({path.name for path in self.artifact.iterdir()},
            {"base", "envelope.json", "envelope.npz"})
        self.assertEqual({path.name for path in (self.artifact / "base").iterdir()},
            {"metadata.json", "state.npz"})
        expected_arrays = {"coefficients.npy", "basis.mean.npy", "basis.scale.npy", "basis.anchors.npy"}
        self.assertEqual(set(metadata["arrays"]), expected_arrays)
        with zipfile.ZipFile(self.artifact / "envelope.npz") as archive:
            self.assertEqual(set(archive.namelist()), expected_arrays)
            self.assertTrue(all(member.compress_type == zipfile.ZIP_STORED for member in archive.infolist()))
        new_files = {"__init__.py", "contracts.py", "training.py", "risk.py", "certificate.py",
            "basis.py", "dictionary.py", "model.py", "persistence.py"}
        frozen = set(base_persistence._source_pins())
        expected_sources = frozen | {"src/virtualst/native_envelope_v001/" + name for name in new_files}
        self.assertEqual(len(expected_sources), 32)
        self.assertEqual(set(metadata["source_pins"]), expected_sources)
        self.assertEqual(metadata["architecture"]["source_pins"], metadata["source_pins"])
        repository = Path(__file__).resolve().parents[2]
        for name, record in metadata["source_pins"].items():
            payload = (repository / name).read_bytes()
            self.assertEqual(record, dict(bytes=len(payload), sha256=_sha(payload)))
        for name, record in metadata["base"]["files"].items():
            payload = (self.artifact / "base" / name).read_bytes()
            self.assertEqual(record, dict(bytes=len(payload), sha256=_sha(payload)))
        restored, saved = load_h_only(self.artifact, backbone_factory=backbone_factory)
        self.assertIs(type(restored), NativeEnvelopePredictor)
        self.assertEqual(saved, metadata)
        self.assertEqual(restored.architecture(), self.model.architecture())
        self.assertEqual(restored.prediction_identity(), self.model.prediction_identity())
        np.testing.assert_array_equal(restored.coefficients, self.model.coefficients)
        self.assertEqual(restored.basis.identity, self.model.basis.identity)
        # Public state accessors must not alias the installed joint predictor.
        coefficients, basis = restored.coefficients, restored.basis
        coefficients[...] = 0
        mean = basis.mean
        mean[...] += 10
        self.assertEqual(restored.prediction_identity(), metadata["prediction_identity"])
        for forbidden in ("calibration_cases", "raw_rna", "moments", "optimizer", "deleted_codes"):
            self.assertFalse(hasattr(restored, forbidden))

    def test_recipe_axes_outer_inventory_and_source_mismatches_fail_before_factory(self):
        kinds = ("schema", "recipe", "gene_order", "reference_order", "basis_dimension", "basis_B_ancestry",
                 "direct_mode_nonzero",
                 "coefficient_axes", "extra_array", "base_prediction", "base_compiled", "outer_extra")
        for kind in kinds:
            with self.subTest(kind=kind):
                destination, metadata = self._copy("outer_" + kind)
                architecture = metadata["architecture"]
                if kind == "schema":
                    metadata["schema"] = "virtualst.native_relation.h_only.v002"
                elif kind == "recipe":
                    architecture["mixture_recipe"] = "logit_averaging_is_not_the_native_recipe"
                elif kind == "gene_order":
                    architecture["gene_ids"].reverse()
                elif kind == "reference_order":
                    architecture["reference_ids"].reverse()
                elif kind == "basis_dimension":
                    architecture["basis"]["dimension"] += 1
                elif kind == "basis_B_ancestry":
                    architecture["basis"]["metadata"]["B_images"][0]["image_sha256"]["local_views"] = "0" * 64
                elif kind == "direct_mode_nonzero":
                    architecture["provenance"]["mode"] = "DIRECT_NO_CALIBRATION_MODE"
                    metadata["prediction_identity"] = prediction_identity_from_state(
                        architecture, self.model.coefficients, self.model.basis)
                elif kind == "coefficient_axes":
                    architecture["coefficients"]["shape"][0] += 1
                elif kind == "extra_array":
                    metadata["arrays"]["calibration.gram.npy"] = deepcopy(metadata["arrays"]["coefficients.npy"])
                elif kind == "base_prediction":
                    metadata["base"]["prediction_identity"] = "0" * 64
                elif kind == "base_compiled":
                    metadata["base"]["compiled_identity"] = "0" * 64
                else:
                    (destination / "calibration.json").write_text("{}", encoding="utf-8")
                _write_metadata(destination, metadata)
                self._reject_before_factory(destination)
        # Changed NEW and inherited sources are an outer32 closure contract;
        # the inherited source/parser guard cases need not be repeated here.
        for index, prefix in enumerate(("src/virtualst/native_envelope_v001/",
                "src/virtualst/native_relation_v002/", "src/virtualst/native_relation_v001/",
                "src/virtualst/native_query_v001/", "src/virtualst/__init__.py")):
            destination, metadata = self._copy("source_" + str(index))
            name = next(name for name in metadata["source_pins"] if name.startswith(prefix))
            metadata["source_pins"][name]["sha256"] = "0" * 64
            metadata["architecture"]["source_pins"][name]["sha256"] = "0" * 64
            _write_metadata(destination, metadata)
            self._reject_before_factory(destination)

    def test_resealed_coefficient_and_basis_payloads_remain_jointly_bound_before_factory(self):
        for index, name in enumerate(("coefficients.npy", "basis.mean.npy", "basis.scale.npy", "basis.anchors.npy")):
            with self.subTest(array=name):
                destination, metadata = self._copy("joint_array_" + str(index))
                value = self._array(name)
                value.flat[0] += .0001
                # Storage hashes alone do not rebind the actual predictor.
                self._replace_array(destination, metadata, name, value)
                self._reject_before_factory(destination)

    def test_current_base_artifact_and_actual_compiled_weight_binding_precede_factory(self):
        destination, metadata = self._copy("base_bytes")
        state = destination / "base" / "state.npz"
        state.write_bytes(state.read_bytes() + b"changed")
        self._reject_before_factory(destination)
        # Swap in another internally valid frozen base and reseal its file/outer
        # records. The original envelope still binds its own base and dictionary.
        alternate = self.root / "alternate_readout_base"
        replacement = base_persistence.save_h_only(make_compiled_base(mode="readout"), alternate)
        destination, metadata = self._copy("different_current_base")
        for name in ("metadata.json", "state.npz"):
            shutil.copyfile(alternate / name, destination / "base" / name)
            payload = (alternate / name).read_bytes()
            metadata["base"]["files"][name] = dict(bytes=len(payload), sha256=_sha(payload))
        metadata["base"].update(metadata_identity=replacement["identity"],
            prediction_identity=replacement["prediction_identity"],
            compiled_identity=replacement["compiled"]["identity"])
        _write_metadata(destination, metadata)
        self._reject_before_factory(destination)

    def test_exact_new_model_excluded_payloads_exclusive_directory_and_failed_export(self):
        destination = self.root / "old_base_type"
        with self.assertRaises(TypeError):
            save_h_only(make_compiled_base(), destination)
        self.assertFalse(destination.exists())
        for index, key in enumerate(("raw_counts", "moments", "calibration_matrices", "deleted_codes", "optimizer")):
            destination = self.root / ("ancestry_payload_" + str(index))
            with self.assertRaises(ValueError):
                save_h_only(self.model, destination, ancestry={"nested": {key: [[77.]]}})
            self.assertFalse(destination.exists())
        destination, metadata = self._copy("basis_metadata_payload")
        metadata["architecture"]["basis"]["metadata"]["raw_counts"] = [[77.]]
        _write_metadata(destination, metadata)
        self._reject_before_factory(destination)
        with self.assertRaises(FileExistsError):
            save_h_only(self.model, self.artifact)
        destination = self.root / "incomplete_export"
        with patch.object(base_persistence, "save_h_only", side_effect=RuntimeError("invented write failure")):
            with self.assertRaises(RuntimeError):
                save_h_only(self.model, destination)
        failure = json.loads((destination / "failure.json").read_bytes())
        self.assertFalse(failure["complete_predictor"])
        self._reject_before_factory(destination)

    def test_one_fresh_process_new_h_predicts_native_cpu64_in_requested_gene_order(self):
        batch = make_batch(case_id="new_H_envelope", patient_id="new_patient", n=2, offset=.27)
        requested = tuple(reversed(self.metadata["architecture"]["gene_ids"]))
        expected = self.model.predict_mean(batch, gene_ids=requested)
        self.assertIsInstance(expected, torch.Tensor)
        self.assertEqual(expected.dtype, torch.float64)
        self.assertEqual(expected.device.type, "cpu")
        output = self.root / "fresh_new_h.npy"
        repository = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        paths = [str(repository / "src"), str(repository / "tests" / "native_query_v001"),
            str(repository / "tests" / "native_relation_v001"), str(Path(__file__).resolve().parent)]
        if environment.get("PYTHONPATH"):
            paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(paths)
        child = r"""
import sys
import numpy as np
import torch
from envelope_fixture import BASE_REFERENCE, backbone_factory, make_batch
from virtualst.native_envelope_v001.model import NativeEnvelopePredictor
from virtualst.native_envelope_v001.persistence import load_h_only
torch.set_num_threads(1)
calls = []
def factory(reference):
    assert reference == BASE_REFERENCE
    calls.append(reference)
    return backbone_factory(reference)
model, metadata = load_h_only(sys.argv[1], backbone_factory=factory)
assert type(model) is NativeEnvelopePredictor
assert len(calls) == 1
assert model.prediction_identity() == metadata['prediction_identity']
assert model.architecture()['mixture_recipe'] == 'native_mixture_cpu64_v001'
assert not hasattr(model, 'calibration_cases')
batch = make_batch(case_id='new_H_envelope', patient_id='new_patient', n=2, offset=.27)
prediction = model.predict_mean(batch, gene_ids=tuple(reversed(metadata['architecture']['gene_ids'])))
assert prediction.dtype == torch.float64 and prediction.device.type == 'cpu'
np.save(sys.argv[2], prediction.detach().numpy(), allow_pickle=False)
"""
        result = subprocess.run([sys.executable, "-c", child, str(self.artifact), str(output)],
            cwd=repository, env=environment, capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8000:])
        np.testing.assert_allclose(np.load(output, allow_pickle=False), expected.detach().numpy(), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
