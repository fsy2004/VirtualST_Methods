"""Only fake bytes, fake construction and mocked torch.load; never Kaiko assets."""
import contextlib
import hashlib
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from virtualst.he_st_tokens_v001 import loader

SCRATCH = Path(__file__).resolve().parents[2] / "work/method_construction_20261016/he_st_tokens_v001/storage_checks/tmp"


class FakeBase(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(3, 2)


class LoaderChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.payloads = {loader.WEIGHT_PATH: b"invented-non-pickle-fake-checkpoint",
            loader.VISION_PATH: b"# invented frozen source\n", loader.LICENSE_PATH: b"invented license\n"}
        for relative, content in self.payloads.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.digest = hashlib.sha256(self.payloads[loader.WEIGHT_PATH]).hexdigest()
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for key, value in {"WEIGHT_BYTES": len(self.payloads[loader.WEIGHT_PATH]),
                "EXPECTED_WEIGHT_SHA256": self.digest,
                "EXPECTED_TIMM_SOURCE_SHA256": hashlib.sha256(self.payloads[loader.VISION_PATH]).hexdigest(),
                "LICENSE_SHA256": hashlib.sha256(self.payloads[loader.LICENSE_PATH]).hexdigest()}.items():
            self.stack.enter_context(patch.object(loader, key, value))
        self.model = FakeBase()
        self.state = {key: value.clone() for key, value in self.model.state_dict().items()}
        self.factory = self.stack.enter_context(patch.object(loader, "_construct_backbone", return_value=self.model))
        self.stack.enter_context(patch.object(loader, "_import_pinned_timm", return_value=object()))
        self.read = self.stack.enter_context(patch.object(loader.torch, "load", return_value=self.state))

    def load(self, **kwargs):
        return loader.load_base(self.root, device="cpu", expected_weight_sha256=self.digest, **kwargs)

    def test_safe_flags_freezing_identity_and_cost(self):
        ledger = {}
        model = self.load(ledger=ledger)
        self.assertIs(model, self.model)
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertEqual(model._token_base_reference, loader.base_reference())
        self.assertEqual(ledger["hash_calls"], 3)
        self.assertEqual(ledger["base_loads"], 1)
        self.assertEqual(ledger["model_initializations"], 1)
        self.assertEqual(ledger["loaded_parameters"], 8)
        self.assertEqual(self.read.call_args.kwargs, {"weights_only": True, "map_location": "cpu"})
        self.assertTrue(self.read.call_args.args[0].closed)
        self.assertTrue(all(e["elapsed_s"] >= 0 for e in ledger["events"]))

    def test_every_load_rehashes_and_is_charged(self):
        ledger = {}
        self.load(ledger=ledger)
        self.load(ledger=ledger)
        self.assertEqual(ledger["hash_calls"], 6)
        self.assertEqual(ledger["base_loads"], 2)

    def test_wrong_checksum_rejected_before_load(self):
        (self.root / loader.WEIGHT_PATH).write_bytes(b"x" * loader.WEIGHT_BYTES)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.load()
        self.read.assert_not_called()

    def test_wrong_size_rejected_before_factory(self):
        (self.root / loader.WEIGHT_PATH).write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "byte size"):
            self.load()
        self.factory.assert_not_called()

    def test_mismatched_requested_hash_is_not_an_override(self):
        with self.assertRaisesRegex(ValueError, "caller weight"):
            loader.load_base(self.root, device="cpu", expected_weight_sha256="0" * 64)
        self.read.assert_not_called()

    def test_nested_or_non_tensor_checkpoint_rejected(self):
        for payload in ({"state_dict": self.state}, {1: torch.ones(1)}, {"x": object()}, {}):
            with self.subTest(payload=str(list(payload))):
                self.read.return_value = payload
                with self.assertRaises(ValueError):
                    self.load()

    def test_missing_and_extra_keys_rejected(self):
        for payload in ({"layer.weight": self.state["layer.weight"]},
                        {**self.state, "unexpected": torch.ones(1)}):
            self.read.return_value = payload
            with self.assertRaisesRegex(ValueError, "keys"):
                self.load()

    def test_wrong_shape_dtype_and_nonfinite_rejected(self):
        for value in (torch.ones(1), self.state["layer.weight"].double(),
                      torch.full((2, 3), float("nan")), torch.full((2, 3), float("inf"))):
            self.read.return_value = {**self.state, "layer.weight": value}
            with self.assertRaisesRegex(ValueError, "invalid checkpoint"):
                self.load()

    def test_failed_read_attempt_still_charged(self):
        ledger = {}
        self.read.side_effect = RuntimeError("invented read failure")
        with self.assertRaises(RuntimeError):
            self.load(ledger=ledger)
        self.assertEqual(ledger["base_loads"], 1)
        self.assertEqual(sum(e["stage"] == "base_load_attempt" for e in ledger["events"]), 1)

    def test_invalid_seed_and_ledger_fail_early(self):
        for seed in (True, -1, 2**64):
            with self.assertRaises(ValueError):
                self.load(seed=seed)
        with self.assertRaises(TypeError):
            self.load(ledger=[])
        self.read.assert_not_called()


class ImportChecks(unittest.TestCase):
    def test_external_existing_timm_rejected_without_reload(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
            root = Path(directory)
            (root / loader.RUNTIME_PATH).mkdir(parents=True)
            external = types.SimpleNamespace(__file__=str(root / "external/timm/__init__.py"))
            with patch.dict(sys.modules, {"timm": external}), patch.object(loader.importlib, "import_module") as call:
                with self.assertRaisesRegex(ValueError, "external timm"):
                    loader._import_pinned_timm(root)
                call.assert_not_called()

    def test_pinned_origin_version_and_vision_module(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as directory:
            root = Path(directory)
            runtime = root / loader.RUNTIME_PATH
            runtime.mkdir(parents=True)
            fake = types.SimpleNamespace(__file__=str(runtime / "timm/__init__.py"), __version__="1.0.30")
            vision = types.SimpleNamespace(__file__=str(root / loader.VISION_PATH))
            with patch.dict(sys.modules, {"timm": fake, "timm.models.vision_transformer": vision}), \
                    patch.object(loader.importlib, "import_module", return_value=fake):
                self.assertIs(loader._import_pinned_timm(root), fake)
                fake.__version__ = "0.0.0"
                with self.assertRaisesRegex(ValueError, "origin/version"):
                    loader._import_pinned_timm(root)


if __name__ == "__main__":
    unittest.main()
