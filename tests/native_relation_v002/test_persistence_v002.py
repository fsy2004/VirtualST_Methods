"""Changed v002 deployment contracts with invented pixels; no fitting or real base.

The frozen v001 guard matrix remains its own evidence. These checks concentrate
on the NEW architecture, head inventory, source closure and compiled binding.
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
import zipfile

import numpy as np
import torch

from v002_fixture import BASE_REFERENCE, backbone_factory, make_batch, make_preprocessing
from virtualst.native_relation_v001.model import NativeRelationModel as FrozenRelationModel
from virtualst.native_relation_v002.contracts import CompiledRelationState, NativeImageEncoder, canonical
from virtualst.native_relation_v002.model import NativeRelationModel, RelationConfig, prediction_state_spec
from virtualst.native_relation_v002.persistence import load_h_only, save_h_only


def _sha(payload):
    return sha256(payload).hexdigest()


def _write_metadata(directory, metadata):
    metadata["architecture_sha256"] = _sha(canonical(metadata["architecture"]))
    metadata["identity"] = _sha(canonical({key: value for key, value in metadata.items() if key != "identity"}))
    (directory / "metadata.json").write_bytes(canonical(metadata))


def _make_model(*, mode="query", model_type=NativeRelationModel, preprocessing=None, base_reference=None):
    reference = deepcopy(BASE_REFERENCE) if base_reference is None else base_reference
    encoder = NativeImageEncoder(backbone_factory(deepcopy(BASE_REFERENCE)),
        base_reference=reference, device="cpu")
    model = model_type(encoder, make_preprocessing() if preprocessing is None else preprocessing,
        config=RelationConfig(width=4, heads=1, probe_width=2, code_width=3, seed=17, mode=mode))
    # Distinguish saved state from construction without fitting any objective.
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
    model.install_codes(CompiledRelationState(patients, model.gene_ids, codes, available,
        model.prediction_identity(), {"kind": "constructed_only", "compiler_state_id": "no_fit"}))
    return model


class PersistenceV002Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="native_relation_v002_persistence_")
        cls.root = Path(cls.temporary.name)
        cls.artifact = cls.root / "query"
        cls.model = _make_model()
        cls.model.training_state = {"optimizer": "excluded", "moments": "excluded"}
        cls.model.raw_rna = torch.full((2, len(cls.model.gene_ids)), 77.0)
        cls.model.rng_state_payload = torch.random.get_rng_state().clone()
        cls.model.factory_payload = lambda: None
        cls.model.prefix_cache_payload = {"images": "excluded"}
        cls.metadata = save_h_only(cls.model, cls.artifact,
            ancestry={"kind": "constructed_only", "fit_receipt_id": "no_fit"})

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def _copy(self, name, *, artifact=None, metadata=None):
        directory = self.root / name
        shutil.copytree(self.artifact if artifact is None else artifact, directory)
        return directory, deepcopy(self.metadata if metadata is None else metadata)

    def _array(self, name):
        with zipfile.ZipFile(self.artifact / "state.npz") as archive:
            return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)

    def _replace_array(self, directory, metadata, name, array):
        buffer = io.BytesIO()
        np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
        replacement = buffer.getvalue()
        with zipfile.ZipFile(directory / "state.npz") as archive:
            members = [(item.filename, archive.read(item)) for item in archive.infolist()]
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
            for key, payload in members:
                archive.writestr(key, replacement if key == name else payload)
        payload = stream.getvalue()
        (directory / "state.npz").write_bytes(payload)
        metadata["arrays"][name].update(bytes=len(replacement), sha256=_sha(replacement),
            data_sha256=_sha(array.tobytes(order="C")))
        metadata["archive"].update(bytes=len(payload), sha256=_sha(payload))
        _write_metadata(directory, metadata)

    def _reject_before_factory(self, directory):
        calls = []

        def forbidden_factory(reference):
            calls.append(reference)
            raise AssertionError("Invalid v002 deployment reached caller factory")

        with self.assertRaises(ValueError):
            load_h_only(directory, backbone_factory=forbidden_factory)
        self.assertEqual(calls, [])

    def test_v2_inventory_recipe_exact_23_source_closure_and_head_only_restore(self):
        metadata, architecture = self.metadata, self.metadata["architecture"]
        self.assertEqual(metadata["schema"], "virtualst.native_relation.h_only.v002")
        self.assertEqual(architecture["schema"], "virtualst.native_relation_model.v2")
        self.assertEqual(architecture["learning_recipe"], "fanin_probe_controls_v002")
        specification = prediction_state_spec(architecture)
        self.assertEqual(specification["direct_adapter.0.weight"]["shape"], [4, 8])
        self.assertEqual(specification["direct_adapter.2.weight"]["shape"], [1, 4])
        self.assertEqual(specification["readout_adapter.0.weight"]["shape"], [4, 11])
        self.assertEqual(specification["readout_adapter.2.weight"]["shape"], [4, 4])
        inventory = {"head." + name + ".npy" for name in specification}
        inventory.update("image." + name + ".npy" for name in architecture["encoder"]["selected_state_spec"])
        inventory.update(("compiled.codes.npy", "compiled.available.npy"))
        self.assertEqual(set(metadata["arrays"]), inventory)
        self.assertEqual({path.name for path in self.artifact.iterdir()}, {"metadata.json", "state.npz"})
        with zipfile.ZipFile(self.artifact / "state.npz") as archive:
            self.assertEqual(set(archive.namelist()), inventory)
            self.assertTrue(all(item.compress_type == zipfile.ZIP_STORED for item in archive.infolist()))
        relation_files = {"__init__.py", "contracts.py", "model.py", "preprocessing.py",
            "relations.py", "training.py", "persistence.py"}
        query_files = relation_files | {"encoder.py", "losses.py"}
        query_files.remove("relations.py")
        required = {"src/virtualst/native_relation_v002/" + name for name in relation_files}
        required.update("src/virtualst/native_relation_v001/" + name for name in relation_files)
        required.update("src/virtualst/native_query_v001/" + name for name in query_files)
        required.add("src/virtualst/__init__.py")
        self.assertEqual(len(required), 23)
        self.assertEqual(set(metadata["source_pins"]), required)
        repository = Path(__file__).resolve().parents[2]
        for name, record in metadata["source_pins"].items():
            raw = (repository / name).read_bytes()
            self.assertEqual(record, {"bytes": len(raw), "sha256": _sha(raw)})
        calls, frozen = [], {}

        def factory(reference):
            calls.append(deepcopy(reference))
            backbone = backbone_factory(reference)
            for name, value in list(backbone.named_parameters()) + list(backbone.named_buffers()):
                if not NativeImageEncoder._selected(name):
                    frozen[name] = (value, value._version)
            return backbone

        loaded, restored = load_h_only(self.artifact, backbone_factory=factory)
        self.assertEqual(calls, [BASE_REFERENCE])
        self.assertTrue(frozen)
        self.assertTrue(all(value._version == version for value, version in frozen.values()))
        self.assertIs(type(loaded), NativeRelationModel)
        self.assertEqual(restored, metadata)
        self.assertEqual(loaded.architecture(), architecture)
        self.assertEqual(loaded.compiled_state.identity, metadata["compiled"]["identity"])
        self.assertEqual(loaded.prediction_identity(), metadata["prediction_identity"])
        self.assertEqual(set(loaded.state_dict()), set(self.model.state_dict()))
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(loaded.state_dict()[name], value), name)
        for name in ("training_state", "raw_rna", "rng_state_payload", "factory_payload", "prefix_cache_payload"):
            self.assertFalse(hasattr(loaded, name))
        self.assertFalse(loaded.training)

    def test_one_fresh_process_new_h_and_requested_gene_order(self):
        new_h = make_batch(case_id="new_H_v002", patient_id="new_patient", n=2, offset=.31)
        requested = tuple(reversed(self.model.gene_ids))
        expected = self.model.predict_mean(new_h, gene_ids=requested).cpu().numpy()
        np.testing.assert_array_equal(expected, self.model.predict_mean(new_h).flip(1).cpu().numpy())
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
from v002_fixture import BASE_REFERENCE, backbone_factory, make_batch
from virtualst.native_relation_v002.model import NativeRelationModel
from virtualst.native_relation_v002.persistence import load_h_only
torch.set_num_threads(1)
calls = []
def factory(reference):
    assert reference == BASE_REFERENCE
    calls.append(reference)
    return backbone_factory(reference)
model, metadata = load_h_only(sys.argv[1], backbone_factory=factory)
assert type(model) is NativeRelationModel
assert len(calls) == 1
assert model.architecture()['learning_recipe'] == 'fanin_probe_controls_v002'
assert model.compiled_state.identity == metadata['compiled']['identity']
assert not hasattr(model, 'raw_rna')
batch = make_batch(case_id='new_H_v002', patient_id='new_patient', n=2, offset=.31)
prediction = model.predict_mean(batch, gene_ids=tuple(reversed(model.gene_ids)))
assert prediction.dtype == torch.float64
np.save(sys.argv[2], prediction.detach().cpu().numpy(), allow_pickle=False)
"""
        result = subprocess.run([sys.executable, "-c", child, str(self.artifact), str(output)],
            cwd=repository, env=environment, capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-8000:])
        np.testing.assert_allclose(np.load(output, allow_pickle=False), expected, rtol=0, atol=1e-12)

    def test_direct_empty_bank_and_both_conditional_exact_fitting_axes(self):
        direct = _make_model(mode="direct")
        directory = self.root / "direct"
        direct_metadata = save_h_only(direct, directory)
        loaded, _ = load_h_only(directory, backbone_factory=backbone_factory)
        self.assertEqual(tuple(loaded.compiled_state.codes.shape), (0, len(direct.gene_ids), 3))
        new_h = make_batch(case_id="modes_new", patient_id="new_patient", offset=.27)
        self.assertTrue(torch.equal(loaded.predict_mean(new_h), direct.predict_mean(new_h)))
        readout = _make_model(mode="readout")
        readout_path = self.root / "readout"
        readout_metadata = save_h_only(readout, readout_path)
        loaded, _ = load_h_only(readout_path, backbone_factory=backbone_factory)
        self.assertTrue(torch.equal(loaded.predict_mean(new_h), readout.predict_mean(new_h)))
        for mode, artifact, original in (("query", self.artifact, self.metadata),
                ("readout", readout_path, readout_metadata)):
            fitted = original["architecture"]["preprocessing_metadata"]["training_patient_ids"]
            self.assertEqual(original["compiled"]["patient_ids"], fitted)
            for kind, patients in (("empty", []), ("one", fitted[:1]),
                    ("order", list(reversed(fitted))), ("foreign", ["outside_fit", *fitted[1:]])):
                target, metadata = self._copy(mode + "_axis_" + kind, artifact=artifact, metadata=original)
                metadata["compiled"]["patient_ids"] = patients
                _write_metadata(target, metadata)
                self._reject_before_factory(target)
        direct_metadata["compiled"]["patient_ids"] = self.metadata["compiled"]["patient_ids"]
        _write_metadata(directory, direct_metadata)
        self._reject_before_factory(directory)

    def test_recipe_schema_changed_heads_and_source_rejected_before_factory(self):
        cases = ("recipe_value", "recipe_missing", "model_schema", "top_schema", "missing_direct",
            "old_readout_shape", "extra_head", "new_source", "relation_source", "query_source", "root_source")
        for kind in cases:
            with self.subTest(kind=kind):
                directory, metadata = self._copy("preflight_" + kind)
                architecture = metadata["architecture"]
                if kind == "recipe_value":
                    architecture["learning_recipe"] = "unknown_learning_recipe"
                elif kind == "recipe_missing":
                    del architecture["learning_recipe"]
                elif kind == "model_schema":
                    architecture["schema"] = "virtualst.native_relation_model.v1"
                elif kind == "top_schema":
                    metadata["schema"] = "virtualst.native_relation.h_only.v001"
                elif kind == "missing_direct":
                    del metadata["arrays"]["head.direct_adapter.0.weight.npy"]
                elif kind == "old_readout_shape":
                    metadata["arrays"]["head.readout_adapter.0.weight.npy"]["shape"] = [4, 7]
                elif kind == "extra_head":
                    metadata["arrays"]["head.raw_rna.npy"] = deepcopy(metadata["arrays"]["head.scales.npy"])
                else:
                    prefix = {"new_source": "src/virtualst/native_relation_v002/",
                        "relation_source": "src/virtualst/native_relation_v001/",
                        "query_source": "src/virtualst/native_query_v001/",
                        "root_source": "src/virtualst/__init__.py"}[kind]
                    name = next(name for name in metadata["source_pins"] if name.startswith(prefix))
                    metadata["source_pins"][name]["sha256"] = "0" * 64
                _write_metadata(directory, metadata)
                self._reject_before_factory(directory)

    def test_changed_head_payloads_and_current_codes_bound_before_factory(self):
        for kind, name in (("direct_weight", "head.direct_adapter.0.weight.npy"),
                ("readout_weight", "head.readout_adapter.0.weight.npy"),
                ("image_weight", next(name for name in self.metadata["arrays"] if name.startswith("image."))),
                ("codes", "compiled.codes.npy")):
            with self.subTest(kind=kind):
                directory, metadata = self._copy("binding_" + kind)
                value = self._array(name)
                if kind == "codes":
                    value[1, 0, 0] += .125
                else:
                    value.flat[0] += .125
                # Reseal all storage hashes; stale compiled binding still rejects.
                self._replace_array(directory, metadata, name, value)
                self._reject_before_factory(directory)
        directory, metadata = self._copy("new_head_npy_shape")
        self._replace_array(directory, metadata, "head.direct_adapter.0.weight.npy",
            np.zeros((4, 4), dtype=np.float64))
        self._reject_before_factory(directory)
        directory, metadata = self._copy("unavailable_code")
        value = self._array("compiled.codes.npy")
        value[0, 0, 0] = 1.
        self._replace_array(directory, metadata, "compiled.codes.npy", value)
        self._reject_before_factory(directory)

    def test_exact_new_model_type_stale_state_and_excluded_payloads(self):
        old = _make_model(model_type=FrozenRelationModel)
        rejected = self.root / "old_model_type"
        with self.assertRaises(TypeError):
            save_h_only(old, rejected)
        self.assertFalse(rejected.exists())
        stale = _make_model()
        with torch.no_grad():
            stale.direct_adapter[0].weight.add_(.01)
        rejected = self.root / "stale_new_head"
        with self.assertRaises(ValueError):
            save_h_only(stale, rejected)
        self.assertFalse(rejected.exists())
        for key in ("rng", "rng_state", "factory", "raw_counts", "raw_rna", "moments", "optimizer", "prefix_cache"):
            rejected = self.root / ("payload_" + key)
            with self.assertRaises(ValueError):
                save_h_only(self.model, rejected, ancestry={"nested": {key: "excluded"}})
            self.assertFalse(rejected.exists())
        preprocessing = make_preprocessing()
        for kind in ("fitted_raw_rna", "fitted_image_payload", "base_reference_moments"):
            with self.subTest(payload_region=kind):
                if kind == "base_reference_moments":
                    reference = deepcopy(BASE_REFERENCE)
                    reference["moments"] = {"C": [[77.0]]}
                    model = _make_model(base_reference=reference)
                else:
                    metadata = preprocessing.metadata
                    if kind == "fitted_raw_rna":
                        metadata["raw_rna"] = [[77.0]]
                    else:
                        metadata["training_cases"][0]["image_sha256"]["local_views"] = [[77.0]]
                    polluted = type(preprocessing).from_state(preprocessing.gene_ids,
                        preprocessing.state_dict(), global_scale_squared=preprocessing.global_scale_squared,
                        metadata=metadata)
                    model = _make_model(preprocessing=polluted)
                rejected = self.root / kind
                with self.assertRaises(ValueError):
                    save_h_only(model, rejected)
                self.assertFalse(rejected.exists())


if __name__ == "__main__":
    unittest.main()
