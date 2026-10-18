"""NEW schema/PSD deployment checks on invented inputs; no training runs."""
import copy
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.fused_native_v001.reference import ReferenceBank
from virtualst.native_psd_v001.model import NativePSDModel
from virtualst.native_psd_v001 import persistence as p


class PersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        work = Path(os.environ["NATIVE_PSD_TEST_WORK"])
        work.mkdir(parents=True, exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix="cases_", dir=work))

    def fixture(self, enabled=True):
        cases = tuple(AtomicCase(
            f"fit_{i}", f"patient_{i}",
            torch.tensor([[.2 + i, .4, .6], [.7, .1 + i, .3]], dtype=torch.float32),
            torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor([.7, 1.3], dtype=torch.float64),
            2, torch.tensor([[i, 3], [2, i + 1]], dtype=torch.float64),
            torch.ones((2, 2), dtype=torch.bool), feature_identity="invented_shared_H_v1")
            for i in range(2))
        bank = ReferenceBank.from_cases(cases, ["gB", "gA"])
        model = NativePSDModel(3, ["gB", "gA"], hidden=2, reference_enabled=enabled)
        model.expected_feature_identity = "invented_shared_H_v1"
        k = model.Q.shape[-1]
        B = torch.eye(k, dtype=model.Q.dtype).expand(2, -1, -1).clone()
        B[:, 1, 0] = -.2
        model.set_Q(.4 * (B @ B.transpose(-1, -2)))
        model.fit_metadata = {"status": "invented_declared_state", "control": {"rho": .001},
                              "head_gap": None, "scientific_fit": False}
        directory = self.root / f"artifact_{len(list(self.root.iterdir())):04d}"
        p.save_h_only(model, bank, directory, ancestry={"kind": "constructed_deployment_only"})
        return model, bank, directory, cases

    def meta(self, directory):
        return json.loads((directory / "metadata.json").read_bytes())

    def write_meta(self, directory, metadata):
        (directory / "metadata.json").write_bytes(p.safe._canonical(metadata))

    def rejected(self, directory):
        with (patch.object(p.NativePSDModel, "__init__", side_effect=AssertionError("model constructed")) as model,
              patch.object(p.ReferenceBank, "__init__", side_effect=AssertionError("bank constructed")) as bank,
              patch.object(p.torch, "from_numpy", side_effect=AssertionError("tensor allocated")) as tensor):
            with self.assertRaises((ValueError, OSError, zipfile.BadZipFile)):
                p.load_h_only(directory)
            model.assert_not_called(); bank.assert_not_called(); tensor.assert_not_called()

    def repack(self, directory, replacement=None, compression=zipfile.ZIP_STORED, extra=None):
        metadata = self.meta(directory)
        with zipfile.ZipFile(directory / "state.npz") as archive:
            members = {name: archive.read(name) for name in archive.namelist()}
        if replacement is not None:
            name, array = replacement
            stream = io.BytesIO()
            np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=True)
            raw = stream.getvalue()
            members[name] = raw
            record = metadata["arrays"][name]
            record["bytes"] = len(raw)
            record["sha256"] = hashlib.sha256(raw).hexdigest()
            record["data_sha256"] = hashlib.sha256(array.tobytes()).hexdigest()
        if extra:
            members[extra] = next(iter(members.values()))
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=compression) as archive:
            for name, value in sorted(members.items()):
                archive.writestr(name, value)
        raw = stream.getvalue()
        (directory / "state.npz").write_bytes(raw)
        metadata["archive"] = {"name": "state.npz", "bytes": len(raw),
                               "sha256": hashlib.sha256(raw).hexdigest()}
        self.write_meta(directory, metadata)

    def test_new_H_reload_original_bank_dtypes_and_explicit_model_cast(self):
        model, bank, directory, cases = self.fixture()
        fresh = replace(cases[0].without_truth(), case_id="new_H", patient_id="new_patient",
                        features=cases[0].features + .31)

        class HOnly:
            features = fresh.features
            feature_identity = fresh.feature_identity
            patient_id = fresh.patient_id
            aggregate = fresh.aggregate
            row = fresh.row
            col = fresh.col
            weight = fresh.weight
            n_supports = fresh.n_supports
            row_mass = fresh.row_mass

            def __getattr__(self, name):
                raise AssertionError(f"deployment requested forbidden query state {name}")

        with torch.no_grad():
            before = model.predict_mean(HOnly(), bank)
        loaded, restored, metadata = p.load_h_only(directory)
        with torch.no_grad():
            after = loaded.predict_mean(HOnly(), restored)
        self.assertTrue(torch.equal(before, after))
        self.assertFalse(loaded.training)
        self.assertEqual(restored.identity, bank.identity)
        self.assertEqual(restored.base_keys.dtype, torch.float32)
        self.assertEqual(restored.values.dtype, torch.float64)
        cast, cast_bank, _ = p.load_h_only(directory, dtype=torch.float32)
        self.assertEqual(cast.Q.dtype, torch.float32)
        self.assertEqual(cast_bank.identity, bank.identity)
        self.assertEqual(loaded.fit_metadata, model.fit_metadata)
        self.assertEqual(len(metadata["source_pins"]), len(p.SOURCE_FILES))
        with self.assertRaises(ValueError):
            loaded.predict_mean(replace(fresh, feature_identity="wrong_basis"), restored)
        self.assertEqual(set(metadata["arrays"]) & {"q", "optimizer", "targets"}, set())

    def test_saved_reference_false_never_touches_poison_bank(self):
        _, _, directory, cases = self.fixture(False)
        model, _, metadata = p.load_h_only(directory)

        class PoisonBank:
            def __getattribute__(self, name):
                raise AssertionError(f"disabled reference read {name}")

        query = cases[0].without_truth()
        with torch.no_grad():
            self.assertTrue(torch.equal(model.predict_mean(query, PoisonBank(), reference_enabled=True),
                                        model.predict_mean(query, None)))
        self.assertEqual(metadata["flags"], {"reference_enabled": False})

    def test_source_config_basis_flags_and_shape_rejected_before_construction(self):
        _, _, directory, _ = self.fixture()
        baseline = self.meta(directory)
        changes = (
            lambda m: m["source_pins"][0].update(sha256="0" * 64),
            lambda m: m["config"].update(hidden=2**40),
            lambda m: m.update(expected_feature_identity=None),
            lambda m: m["flags"].update(reference_enabled=False),
            lambda m: m["arrays"]["model.Q.npy"].update(shape=[2, 1, 1]),
            lambda m: m.update(fit_metadata={"bad": "x" * 8193}),
        )
        for change in changes:
            metadata = copy.deepcopy(baseline)
            change(metadata)
            metadata["config_sha256"] = hashlib.sha256(p.safe._canonical(metadata["config"])).hexdigest()
            self.write_meta(directory, metadata)
            self.rejected(directory)
        self.write_meta(directory, baseline)

    def test_PSD_finite_numeric_header_and_archive_semantics(self):
        for kind in ("negative_Q", "nonfinite_Q", "asymmetric_Q", "object", "compressed", "traversal"):
            with self.subTest(kind=kind):
                _, _, directory, _ = self.fixture()
                with np.load(directory / "state.npz", allow_pickle=False) as archive:
                    Q = archive["model.Q"].copy()
                if kind == "negative_Q":
                    Q[0, 0, 0] = -10
                elif kind == "nonfinite_Q":
                    Q[0, 0, 0] = np.inf
                elif kind == "asymmetric_Q":
                    Q[0, 0, 1] += 10
                elif kind == "object":
                    Q = Q.astype(object)
                if kind in ("compressed", "traversal"):
                    self.repack(directory, compression=zipfile.ZIP_DEFLATED if kind == "compressed" else zipfile.ZIP_STORED,
                                extra="../escape.npy" if kind == "traversal" else None)
                else:
                    self.repack(directory, replacement=("model.Q.npy", Q))
                self.rejected(directory)


if __name__ == "__main__":
    unittest.main()
