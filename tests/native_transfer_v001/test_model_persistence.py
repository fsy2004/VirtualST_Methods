"""Constructed deployment checks: manual heads only, zero fits/solves/SVDs."""
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import warnings
import zipfile

import numpy as np
import torch

from virtualst.fused_native_v001.contracts import AtomicCase
from virtualst.native_transfer_v001.context import ContextPack, make_context
from virtualst.native_transfer_v001.preprocessing import NativePreprocessor
from virtualst.native_transfer_v001.model import NativeTransferModel
from virtualst.native_transfer_v001 import persistence as p


COUNTERS = {"manual_preprocessor_constructions": 0, "manual_model_constructions": 0,
            "load_preprocessor_constructions": 0, "load_model_constructions": 0,
            "completed_reloads": 0, "fresh_process_reloads": 0,
            "invalid_load_attempts": 0, "training_calls": 0, "core_solves": 0}


def digest(value):
    return hashlib.sha256(p._canonical(value)).hexdigest()


def manual_model(empty=False):
    d, n = 2, 1 if empty else 2
    state = {"mbar": torch.tensor([.5, .25], dtype=torch.float64)}
    reports = {}
    for branch, rows, positive, direction in (("between", n, .5, 0), ("within", n * 2, .4, 1)):
        sv = torch.zeros(min(rows, d), dtype=torch.float64)
        if not empty:
            sv[0] = positive
        basis = torch.zeros((d, 0 if empty else 1), dtype=torch.float64)
        if not empty:
            basis[direction, 0] = 1.
        state[branch + "_basis"] = basis
        state[branch + "_singular_values"] = sv
        state[branch + "_scale"] = torch.tensor(0. if empty else positive / math.sqrt(rows), dtype=torch.float64)
        reports[branch] = {"shape": [rows, d], "rank": 0 if empty else 1,
                           "tolerance": max(rows, d) * torch.finfo(torch.float64).eps * float(sv[0]),
                           "singular_values": sv.tolist(), "borderline_indices": [],
                           "borderline_rule": "[threshold/2,2*threshold],diagnostic_only",
                           "retention_rule": "singular_value_strictly_greater_than_threshold"}
    pre = NativePreprocessor(input_dim=d, feature_identity="invented-shared-H-v001", context_size=2,
                             context_seed=20261018, case_ids=[f"fit{i}" for i in range(n)],
                             patient_ids=[f"patient{i}" for i in range(n)],
                             context_identities=[digest({"invented_context": i}) for i in range(n)],
                             between_report=reports["between"], within_report=reports["within"], state=state,
                             construction_costs={})
    COUNTERS["manual_preprocessor_constructions"] += 1
    panel = {"schema": "virtualst.fusion.fit_panel.v001", "training_case_ids": list(pre.case_ids),
             "patient_ids": list(pre.patient_ids), "gene_ids": ["g0", "g1"],
             "rule": "case_equal_observed_native_mean_descending_lexical_ties", "size": 2}
    panel["identity"] = digest(panel)
    coefficients = torch.tensor([[-2., .5]], dtype=torch.float64) if empty else torch.tensor(
        [[-2., .5], [.25, -.1], [-.3, .2]], dtype=torch.float64)
    model = NativeTransferModel(pre, ("g0", "g1"), torch.tensor([1., 2.], dtype=torch.float64), coefficients,
                                training_metadata={"status": "MANUAL_DEPLOYMENT_FIXTURE", "panel_metadata": panel})
    COUNTERS["manual_model_constructions"] += 1
    return model


def new_case(indices=(0, 1, 2, 3)):
    features = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [1., 1.]], dtype=torch.float64)
    return AtomicCase("new-query", "new-patient", features, torch.arange(len(indices)), torch.tensor(indices),
                      torch.tensor([1. + index for index in indices], dtype=torch.float64), len(indices),
                      support_ids=tuple(f"query-support-{index}" for index in indices),
                      feature_identity="invented-shared-H-v001")


class TruthThrowing:
    def __init__(self, case):
        self.case = case

    def __getattr__(self, key):
        if key in ("targets", "observed"):
            raise AssertionError("query truth was accessed")
        return getattr(self.case, key)


def encoded_array(array):
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, version=(1, 0), allow_pickle=True)
    return stream.getvalue()


class ModelPersistenceTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        base = os.environ.get("NATIVE_TRANSFER_TEST_ARTIFACT_DIR")
        self.directory = Path(base or tempfile.mkdtemp(prefix="native-transfer-deploy-")) / self._testMethodName
        self.directory.mkdir(parents=True, exist_ok=False)

    def saved(self, name="model", empty=False):
        model = manual_model(empty)
        path = self.directory / name
        metadata = p.save_h_only(model, path, ancestry={"fixture_id": name})
        self.assertEqual(len(metadata["source_pins"]), 13)
        return model, path, metadata

    def metadata_write(self, path, metadata):
        metadata.pop("identity", None)
        metadata["identity"] = digest(metadata)
        (path / "metadata.json").write_bytes(p._canonical(metadata))

    def mutate_array(self, path, name, array, *, sync_preprocessor=False):
        metadata = json.loads((path / "metadata.json").read_bytes())
        with zipfile.ZipFile(path / "state.npz") as archive:
            members = {member: archive.read(member) for member in archive.namelist()}
        payload = encoded_array(array)
        members[name] = payload
        metadata["arrays"][name] = {"shape": list(array.shape), "dtype": "float64", "bytes": len(payload),
                                     "sha256": p._sha(payload), "data_sha256": p._sha(array.tobytes())}
        if sync_preprocessor:
            key = name[13:-4]
            pp = metadata["preprocessor"]
            pp["arrays"][key] = {"shape": list(array.shape), "dtype": "float64", "sha256": p._sha(array.tobytes())}
            pp.pop("identity")
            pp["identity"] = digest(pp)
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for member in sorted(members):
                archive.writestr(member, members[member])
        data = stream.getvalue()
        (path / "state.npz").write_bytes(data)
        metadata["archive"].update(bytes=len(data), sha256=p._sha(data))
        self.metadata_write(path, metadata)

    def rejected_before_constructors(self, path):
        COUNTERS["invalid_load_attempts"] += 1
        with mock.patch.object(NativePreprocessor, "__init__", side_effect=AssertionError("early preprocessor construction")) as pre:
            with mock.patch.object(NativeTransferModel, "__init__", side_effect=AssertionError("early model construction")) as model:
                with self.assertRaises((ValueError, TypeError)):
                    p.load_h_only(path)
                self.assertEqual(pre.call_count, 0)
                self.assertEqual(model.call_count, 0)

    def test_context_batch_subset_reorder_and_target_throwing(self):
        model = manual_model()
        case = new_case()
        context = make_context(TruthThrowing(case), context_size=2)
        full = model.predict_mean(TruthThrowing(case), context=context)
        for order in ((3, 1, 0), (2,), (0, 1), (2, 3)):
            subset = model.predict_mean(TruthThrowing(new_case(order)), context=context)
            torch.testing.assert_close(subset, full[list(order)], atol=1e-12, rtol=1e-12)
        with self.assertRaises(TypeError):
            model.predict_mean(case)
        with self.assertRaises(ValueError):
            model.predict_mean(case, context=None)
        with self.assertRaises(TypeError):
            model.predict_mean(case, context=context, nuisance=torch.zeros(1))
        self.assertFalse(any(hasattr(model, key) for key in ("L", "D", "C", "V", "optimizer", "targets")))
        torch.testing.assert_close(model.predict_q_only(TruthThrowing(case), context=context),
                                   torch.arange(1, 5, dtype=torch.float64)[:, None] * model.q)

    def test_rectification_and_zero_derivative(self):
        model = manual_model(empty=True)
        case = new_case()
        context = make_context(case, context_size=2)
        model.coefficients[0, 0] = -model.q[0]
        model.coefficients.requires_grad_(True)
        signed = model.predict_signed(case, context=context)
        result = model.predict_mean(case, context=context)
        self.assertTrue(bool((signed[:, 0] == 0).all()))
        result[:, 0].sum().backward()
        self.assertEqual(float(model.coefficients.grad[0, 0]), 0.)
        model.coefficients = model.coefficients.detach()
        model.coefficients[0, 0] = -2.
        self.assertTrue(bool((model.predict_mean(case, context=context)[:, 0] == 0).all()))
        self.assertTrue(bool((model.predict_signed(case, context=context)[:, 0] < 0).all()))

    def test_roundtrip_and_empty_branches_exclusive_float64(self):
        for empty in (False, True):
            model, path, metadata = self.saved(str(empty), empty)
            original_pre = NativePreprocessor.__init__
            original_model = NativeTransferModel.__init__
            def init_pre(instance, *args, **kwargs):
                COUNTERS["load_preprocessor_constructions"] += 1
                return original_pre(instance, *args, **kwargs)
            def init_model(instance, *args, **kwargs):
                COUNTERS["load_model_constructions"] += 1
                return original_model(instance, *args, **kwargs)
            with mock.patch.object(NativePreprocessor, "__init__", init_pre), mock.patch.object(NativeTransferModel, "__init__", init_model):
                loaded, restored = p.load_h_only(path, dtype=torch.float64)
            COUNTERS["completed_reloads"] += 1
            self.assertEqual(restored, metadata)
            case = new_case()
            context = make_context(case, context_size=2)
            torch.testing.assert_close(model.predict_mean(case, context=context), loaded.predict_mean(case, context=context), rtol=0, atol=0)
            with self.assertRaises(FileExistsError):
                p.save_h_only(model, path)
            for dtype in (torch.float32, "float32", np.float64):
                with self.assertRaises(ValueError):
                    p.load_h_only(path, dtype=dtype)
            with zipfile.ZipFile(path / "state.npz") as archive:
                self.assertEqual(len(archive.namelist()), 10)
                self.assertTrue(all(member.compress_type == zipfile.ZIP_STORED for member in archive.infolist()))

    def test_metadata_source_config_panel_and_provenance_tamper(self):
        for mutation in ("source", "config", "panel", "preprocessor", "forbidden", "duplicate_json", "extra_file"):
            with self.subTest(mutation=mutation):
                _, path, metadata = self.saved(mutation)
                if mutation == "source":
                    metadata["source_pins"][next(iter(metadata["source_pins"]))]["sha256"] = "0" * 64
                elif mutation == "config":
                    metadata["config"]["beta_between"] = 2.
                elif mutation == "panel":
                    metadata["panel"]["training_case_ids"] = ["other"]
                elif mutation == "preprocessor":
                    metadata["preprocessor"]["context_seed"] = 1
                elif mutation == "forbidden":
                    metadata["training_metadata"]["D"] = {"g0": 1.}
                elif mutation == "duplicate_json":
                    encoded = p._canonical(metadata)
                    (path / "metadata.json").write_bytes(b'{"schema":"duplicate",' + encoded[1:])
                    self.rejected_before_constructors(path)
                    continue
                else:
                    (path / "extra.txt").write_text("extra")
                self.metadata_write(path, metadata)
                self.rejected_before_constructors(path)

    def test_numeric_arrays_rejected_before_construction(self):
        mutations = (("q", "model.q.npy", np.array([-1., 2.]), False),
                     ("betas", "model.betas.npy", np.array([2., 1.]), False),
                     ("basis", "preprocessor.between_basis.npy", np.array([[2.], [0.]]), True),
                     ("scale", "preprocessor.within_scale.npy", np.array(0.), True),
                     ("singular", "preprocessor.between_singular_values.npy", np.array([.1, .5]), True),
                     ("nan", "model.coefficients.npy", np.array([[np.nan, 0.], [0., 0.], [0., 0.]]), False),
                     ("object", "model.q.npy", np.array(["payload", "bad"], dtype=object), False))
        for fixture, name, array, sync in mutations:
            with self.subTest(fixture=fixture):
                _, path, _ = self.saved(fixture)
                self.mutate_array(path, name, array, sync_preprocessor=sync)
                self.rejected_before_constructors(path)

    def test_archive_structure_and_header_attacks(self):
        for attack in ("compressed", "duplicate", "traversal", "symlink", "extra", "header", "encrypted", "trailing"):
            with self.subTest(attack=attack):
                _, path, metadata = self.saved(attack)
                with zipfile.ZipFile(path / "state.npz") as archive:
                    entries = [(name, archive.read(name)) for name in archive.namelist()]
                stream = io.BytesIO()
                with warnings.catch_warnings(), zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED if attack == "compressed" else zipfile.ZIP_STORED) as archive:
                    warnings.simplefilter("ignore", UserWarning)
                    for index, (name, payload) in enumerate(entries):
                        if index == 0 and attack == "header":
                            payload = payload[:8] + (p.MAX_HEADER_BYTES + 1).to_bytes(2, "little") + payload[10:]
                        member = zipfile.ZipInfo(name)
                        member.compress_type = zipfile.ZIP_DEFLATED if attack == "compressed" else zipfile.ZIP_STORED
                        if index == 0 and attack == "symlink":
                            member.external_attr = (stat.S_IFLNK | 0o777) << 16
                        archive.writestr(member, payload)
                    if attack in ("duplicate", "traversal", "extra"):
                        archive.writestr(entries[0][0] if attack == "duplicate" else ("../bad.npy" if attack == "traversal" else "extra.npy"), entries[0][1])
                payload = bytearray(stream.getvalue())
                if attack == "encrypted":
                    payload[6:8] = (1).to_bytes(2, "little")
                if attack == "trailing":
                    payload.extend(b"trailing")
                data = bytes(payload)
                (path / "state.npz").write_bytes(data)
                metadata["archive"].update(bytes=len(data), sha256=p._sha(data))
                self.metadata_write(path, metadata)
                self.rejected_before_constructors(path)

    def test_fresh_process_new_h_reload_without_training(self):
        model, path, _ = self.saved()
        case = new_case()
        context = make_context(case, context_size=2)
        query = self.directory / "new_H_context.npz"
        np.savez(query, features=case.features.numpy(), row=case.row.numpy(), col=case.col.numpy(), weight=case.weight.numpy(),
                 context_vectors=context.vectors.numpy(), context_masses=context.masses.numpy(), context_mean=context.mean.numpy(),
                 context_metadata_json=np.array(json.dumps(context.metadata())))
        expected = model.predict_mean(TruthThrowing(case), context=context).detach().numpy()
        np.save(self.directory / "expected.npy", expected, allow_pickle=False)
        script = self.directory / "fresh_reload.py"
        script.write_text('''import json,sys\nfrom pathlib import Path\nimport numpy as np\nimport torch\nfrom virtualst.fused_native_v001.contracts import AtomicCase\nfrom virtualst.native_transfer_v001.context import ContextPack\nfrom virtualst.native_transfer_v001.preprocessing import NativePreprocessor\nfrom virtualst.native_transfer_v001.model import NativeTransferModel\nfrom virtualst.native_transfer_v001.persistence import load_h_only\ntorch.set_num_threads(1)\nroot=Path(sys.argv[1])\ncounts={"model_constructions":0,"preprocessor_constructions":0,"reloads":0,"training_calls":0,"core_solves":0}\nmi,pi=NativeTransferModel.__init__,NativePreprocessor.__init__\ndef m(self,*a,**kw):\n counts["model_constructions"]+=1\n return mi(self,*a,**kw)\ndef p(self,*a,**kw):\n counts["preprocessor_constructions"]+=1\n return pi(self,*a,**kw)\nNativeTransferModel.__init__,NativePreprocessor.__init__=m,p\nmodel,metadata=load_h_only(root/"model")\ncounts["reloads"]+=1\nassert "virtualst.native_transfer_v001.training" not in sys.modules\nwith np.load(root/"new_H_context.npz",allow_pickle=False) as data:\n c=json.loads(str(data["context_metadata_json"]))\n case=AtomicCase(c["case_id"],c["patient_id"],torch.from_numpy(data["features"]),torch.from_numpy(data["row"]),torch.from_numpy(data["col"]),torch.from_numpy(data["weight"]),len(c["support_ids"]),support_ids=c["support_ids"],feature_identity=c["feature_identity"])\n context=ContextPack(c["case_id"],c["patient_id"],c["feature_identity"],tuple(c["support_ids"]),torch.from_numpy(data["context_vectors"]),torch.from_numpy(data["context_masses"]),tuple(c["chosen_ids"]),torch.from_numpy(data["context_mean"]),c["context_size"],c["seed"],c["identity"])\n result=model.predict_mean(case,context=context).numpy()\nnp.testing.assert_array_equal(result,np.load(root/"expected.npy",allow_pickle=False))\nassert counts=={"model_constructions":1,"preprocessor_constructions":1,"reloads":1,"training_calls":0,"core_solves":0}\nnp.save(root/"fresh_prediction.npy",result,allow_pickle=False)\n(root/"fresh_counts.json").write_text(json.dumps(counts,sort_keys=True))\nprint(json.dumps(counts,sort_keys=True))\n''', encoding="utf-8")
        result = subprocess.run([sys.executable, str(script), str(self.directory)], capture_output=True, text=True, timeout=30)
        (self.directory / "fresh_stdout.txt").write_text(result.stdout, encoding="utf-8")
        (self.directory / "fresh_stderr.txt").write_text(result.stderr, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        COUNTERS["fresh_process_reloads"] += 1
        counts = json.loads((self.directory / "fresh_counts.json").read_text())
        self.assertEqual(counts["reloads"], 1)


if __name__ == "__main__":
    unittest.main()
