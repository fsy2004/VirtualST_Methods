"""Self-contained invented CPU prefix contracts; authored source, not run by worker."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np
import torch

from virtualst.native_query_v001.contracts import NativeHOnlyBatch
from virtualst.native_query_v001.encoder import NativeImageEncoder, NativePrefixCache
from virtualst.native_response_stream_v001.contracts import StreamLimits
from virtualst.native_response_stream_v001.prefix import PrefixStore
from virtualst.native_response_stream_v001.regions import ResidentViewSource


# Resolve the approved fake backbone by its actual file, avoiding an ambiguous
# top-level `fixture` import when ROOT assembles several constructed test folders.
_fixture_path = Path(__file__).resolve().parents[1] / "native_query_v001" / "fixture.py"
_spec = importlib.util.spec_from_file_location("stream_prefix_approved_fake_fixture_v001", _fixture_path)
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)
BASE_REFERENCE = _fixture.BASE_REFERENCE
backbone_factory = _fixture.backbone_factory


def batch(n=3):
    pixels = torch.arange(n * 3 * 224 * 224, dtype=torch.float32).reshape(n, 3, 224, 224)
    local = (pixels.remainder(479) / 479).contiguous()
    context = (pixels.remainder(313) / 313 + .15).contiguous()
    axis = torch.linspace(-1, 1, 14, dtype=torch.float64)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    positions = torch.stack((xx.flatten(), yy.flatten()), 1).expand(n, -1, -1).clone()
    weights = torch.arange(1, 197, dtype=torch.float64).expand(n, -1).clone()
    weights[:, ::5] = 0
    weights *= torch.arange(1, n + 1, dtype=torch.float64)[:, None]
    geometry = torch.stack((weights.sum(1).log(), torch.arange(n, dtype=torch.float64)), 1)
    return NativeHOnlyBatch("prefix-case", "prefix-patient", tuple(f"support-{i}" for i in range(n)),
        local, context, weights, positions, geometry, "invented-prefix-native224",
        ("log_native_mass", "x_coordinate"))


def encoder(adapt_late=True):
    return NativeImageEncoder(backbone_factory(BASE_REFERENCE), base_reference=BASE_REFERENCE,
                              adapt_late=adapt_late, device="cpu")


def full_features(model, image):
    encoded = model(image)
    weights = encoded.weights / encoded.weights.sum(dim=1, keepdim=True)
    local = (encoded.local * weights[:, :, None]).sum(dim=1)
    return torch.cat((local, encoded.context[:, 0, :]), dim=1).to(torch.float64)


class PrefixStoreContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="virtualst_stream_prefix_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def make(self, *, name="store", role="adaptive", limits=None, n=3):
        image = batch(n)
        model = encoder(role == "adaptive")
        source = ResidentViewSource(image)
        store = PrefixStore.build(source, model, role=role, directory=self.root/name,
                                  limits=limits or StreamLimits())
        self.addCleanup(store.close)
        return image, model, source, store

    def test_live_binding_ordered_blocks_and_owned_describe(self):
        image, model, source, store = self.make()
        self.assertIs(store.encoder, model)
        self.assertIs(store.source, source)
        self.assertEqual(store.role, "adaptive")
        self.assertEqual(store.blocks(), ((0, 2), (2, 3)))
        meta = store.describe()
        self.assertEqual(meta["source_identity"], source.describe()["identity"])
        self.assertEqual(meta["support_ids"], list(image.support_ids))
        self.assertEqual(meta["case_id"], image.case_id)
        self.assertEqual(meta["input_recipe_id"], image.input_recipe_id)
        self.assertEqual(meta["feature_shape"], [3, 16])
        self.assertEqual(meta["local_prefix_shape"], [3, 197, 8])
        self.assertEqual(len(store.identity), 64)
        meta["support_ids"][0] = "unowned-change"
        self.assertEqual(store.describe()["support_ids"][0], image.support_ids[0])
        for name, value in (("encoder", encoder()), ("source", source), ("role", "reference"), ("identity", "0"*64)):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(store, name, value)
        store.validate()

    def test_blocked_values_equal_full_native_encoder(self):
        image, model, _, store = self.make()
        actual = torch.cat([store.features(*bounds) for bounds in store.blocks()])
        expected = full_features(model, image)
        self.assertEqual(actual.dtype, torch.float64)
        self.assertEqual(actual.device.type, "cpu")
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)

    def test_every_selected_gradient_matches_full_native_encoder(self):
        image, model, _, store = self.make()
        selected = model.selected_named_parameters()
        probe = torch.arange(48, dtype=torch.float64).reshape(3, 16).sin()
        expected = torch.autograd.grad((full_features(model, image) * probe).sum(),
                                      [value for _, value in selected], allow_unused=True)
        actual_features = torch.cat([store.features(*bounds) for bounds in store.blocks()])
        actual = torch.autograd.grad((actual_features * probe).sum(),
                                    [value for _, value in selected], allow_unused=True)
        for (name, _), left, right in zip(selected, actual, expected):
            with self.subTest(parameter=name):
                self.assertIsNotNone(left)
                self.assertIsNotNone(right)
                torch.testing.assert_close(left, right, rtol=3e-5, atol=3e-6)
        self.assertGreater(sum(float(value.abs().sum()) for value in actual), 0)
        self.assertTrue(all(value.grad is None for name, value in model.backbone.named_parameters()
                            if not model._selected(name)))

    def test_selected_weights_may_change_between_replay_transactions(self):
        image, model, _, store = self.make()
        first = store.features(0, 2).detach().clone()
        original_identity = store.identity
        with torch.no_grad():
            model.backbone.norm.bias.add_(.125)
        store.validate()
        second = store.features(0, 2)
        self.assertFalse(torch.equal(first, second))
        torch.testing.assert_close(second, full_features(model, image)[:2], rtol=2e-6, atol=2e-7)
        self.assertEqual(store.identity, original_identity)

    def test_reference_role_has_identical_values_without_selected_gradients(self):
        image, model, _, store = self.make(role="reference", n=2)
        result = store.features(0, 2)
        self.assertFalse(result.requires_grad)
        self.assertFalse(any(value.requires_grad for value in model.parameters()))
        torch.testing.assert_close(result, full_features(model, image), rtol=2e-6, atol=2e-7)

    def test_exact_role_and_cpu32_canonical_recipe_required(self):
        for index, (role, adaptation) in enumerate((("reference", True), ("adaptive", False), ("other", True))):
            with self.subTest(role=role, adaptation=adaptation):
                directory = self.root/f"bad-role-{index}"
                with self.assertRaises(ValueError):
                    PrefixStore.build(ResidentViewSource(batch(1)), encoder(adaptation), role=role,
                                      directory=directory, limits=StreamLimits())
                self.assertTrue((directory/"FAILED").is_file())
                self.assertFalse((directory/"manifest.json").exists())

    def test_only_exact_contiguous_stored_boundaries_replay(self):
        _, _, _, store = self.make()
        for bounds in ((0, 1), (0, 3), (1, 3), (-1, 2), (2, 2), (0., 2), (False, 2)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                store.features(*bounds)
        self.assertEqual(store.costs["replay_returns"], 0)

    def test_source_content_change_rejected_before_replay(self):
        image, _, _, store = self.make()
        image.local_views.add_(.01)
        with self.assertRaises(ValueError):
            store.features(0, 2)
        with self.assertRaises(ValueError):
            store.validate()

    def test_source_identity_change_rejected(self):
        image, _, _, store = self.make()
        object.__setattr__(image, "case_id", "changed-original-case")
        with self.assertRaises(ValueError):
            store.features(0, 2)

    def test_frozen_version_change_rejected(self):
        _, model, _, store = self.make()
        with torch.no_grad():
            model.backbone.patch_embed.proj.weight.add_(.01)
        with self.assertRaises(ValueError):
            store.features(0, 2)

    def test_frozen_content_hash_audits_version_bypass(self):
        _, model, _, store = self.make()
        model.backbone.patch_embed.proj.weight.data.add_(.01)
        with self.assertRaisesRegex(ValueError, "bytes"):
            store.validate()

    def test_eval_and_gradient_flags_are_rejected_without_silent_repair(self):
        _, model, _, store = self.make()
        model.backbone.blocks[11].train(True)
        with self.assertRaisesRegex(ValueError, "eval"):
            store.features(0, 2)
        self.assertTrue(model.backbone.blocks[11].training)
        model.backbone.blocks[11].eval()
        parameter = model.selected_parameters()[0]
        parameter.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "requires_grad"):
            store.features(0, 2)
        self.assertFalse(parameter.requires_grad)

    def test_selected_dtype_and_module_owner_change_rejected(self):
        _, model, _, store = self.make()
        selected = model.selected_parameters()[0]
        selected.data = selected.data.to(torch.float64)
        with self.assertRaises(ValueError):
            store.features(0, 2)
        selected.data = selected.data.to(torch.float32)
        # Keep eval valid so this assertion isolates the new module owner.
        model.backbone.blocks[11] = backbone_factory(BASE_REFERENCE).blocks[11].eval()
        with self.assertRaisesRegex(ValueError, "topology"):
            store.features(0, 2)

    def test_npy_header_rejected_before_payload_allocation(self):
        _, _, _, store = self.make()
        path = self.root/"store"/"00000000.local.npy"
        with path.open("r+b") as handle:
            handle.seek(8)
            handle.write(b"\xff\xff")
        # A forged large header must never reach a header-directed NumPy loader.
        with patch("virtualst.native_response_stream_v001.prefix.np.empty") as read:
            with self.assertRaisesRegex(ValueError, "header"):
                store.features(0, 2)
            read.assert_not_called()

    def test_payload_corruption_and_truncation_rejected(self):
        _, _, _, store = self.make()
        path = self.root/"store"/"00000000.context.npy"
        with path.open("r+b") as handle:
            handle.seek(-1, 2)
            previous = handle.read(1)
            handle.seek(-1, 2)
            handle.write(bytes([previous[0] ^ 1]))
        with self.assertRaisesRegex(ValueError, "hash"):
            store.features(0, 2)
        with self.assertRaisesRegex(ValueError, "hash"):
            store.validate()
        with path.open("r+b") as handle:
            handle.truncate(32)
        with patch("virtualst.native_response_stream_v001.prefix.np.empty", wraps=np.empty) as read:
            with self.assertRaisesRegex(ValueError, "size"):
                store.features(0, 2)
            # Local precedes context; at most that one valid array was allocated.
            self.assertLessEqual(read.call_count, 1)

    def test_manifest_and_exclusive_directory_integrity(self):
        _, _, _, store = self.make()
        path = self.root/"store"/"manifest.json"
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with self.assertRaisesRegex(ValueError, "manifest"):
            store.features(0, 2)
        path.write_bytes(original)
        (self.root/"store"/"unexpected.txt").write_text("unowned", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "contents"):
            store.validate()

    def test_existing_output_directory_is_never_reused_or_marked_failed(self):
        directory = self.root/"existing"
        directory.mkdir()
        marker = directory/"keep.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            PrefixStore.build(ResidentViewSource(batch(1)), encoder(), role="adaptive",
                              directory=directory, limits=StreamLimits())
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")
        self.assertEqual({value.name for value in directory.iterdir()}, {"keep.txt"})

    def test_failed_later_prefix_has_raw_work_and_no_complete_manifest(self):
        image, model = batch(), encoder()
        source = ResidentViewSource(image)
        original = model.prefix_cache
        calls = []
        def fail_second(value):
            calls.append(value.support_ids)
            if len(calls) == 2:
                raise RuntimeError("invented second prefix failure")
            return original(value)
        directory = self.root/"failed"
        with patch.object(model, "prefix_cache", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "second prefix"):
                PrefixStore.build(source, model, role="adaptive", directory=directory, limits=StreamLimits())
        failure = json.loads((directory/"FAILED").read_text(encoding="utf-8"))
        self.assertEqual(failure["status"], "FAILED_UNLOADABLE")
        self.assertEqual(failure["costs"]["prefix_batch_attempts"], 2)
        self.assertEqual(failure["costs"]["prefix_batch_returns"], 1)
        self.assertEqual(failure["costs"]["shard_write_returns"], 3)
        self.assertFalse((directory/"manifest.json").exists())
        self.assertFalse((directory/"manifest.pending").exists())

    def test_work_limit_includes_cat_views_before_source_read_or_prefix(self):
        source, model = ResidentViewSource(batch()), encoder()
        # This fits the saved token arrays, but cannot fit a cat of native views.
        token_bytes_only = 2*2*197*8*4 + 2*196*8
        limits = StreamLimits(max_work_bytes=token_bytes_only)
        with patch.object(source, "read_batch") as read, patch.object(model, "prefix_cache") as prefix:
            with self.assertRaisesRegex(ValueError, "workspace"):
                PrefixStore.build(source, model, role="adaptive", directory=self.root/"work-limit", limits=limits)
            read.assert_not_called()
            prefix.assert_not_called()
        self.assertTrue((self.root/"work-limit"/"FAILED").is_file())

    def test_disk_limit_counts_headers_manifest_and_exact_file_bytes(self):
        _, _, _, store = self.make()
        directory = self.root/"store"
        manifest = json.loads((directory/"manifest.json").read_text(encoding="utf-8"))
        actual = sum(value.stat().st_size for value in directory.iterdir())
        self.assertEqual(actual, store.describe()["prefix_bytes"])
        self.assertEqual(actual, store.costs["prefix_bytes"])
        raw_bytes = sum(record["data_bytes"] for item in manifest["shards"] for record in item["arrays"].values())
        self.assertGreater(actual, raw_bytes)
        source, model = ResidentViewSource(batch()), encoder()
        with patch.object(model, "prefix_cache") as prefix:
            with self.assertRaisesRegex(ValueError, "max_prefix_bytes"):
                PrefixStore.build(source, model, role="adaptive", directory=self.root/"disk-limit",
                                  limits=StreamLimits(max_prefix_bytes=raw_bytes))
            prefix.assert_not_called()

    def test_costs_are_owned_actual_block_io_and_digest_counts(self):
        _, _, _, store = self.make()
        before = store.costs
        self.assertEqual(before["prefix_batch_attempts"], 2)
        self.assertEqual(before["prefix_batch_returns"], 2)
        self.assertEqual(before["shard_write_returns"], 6)
        self.assertEqual(before["prefix_internal_digest_calls_completed"], 14)
        self.assertGreater(before["digest_bytes"], 0)
        self.assertGreater(before["prefix_internal_digest_bytes_completed"], 0)
        store.features(0, 2)
        after = store.costs
        self.assertEqual(after["replay_returns"], 1)
        self.assertEqual(after["replay_support_returns"], 2)
        self.assertEqual(after["shard_read_returns"] - before["shard_read_returns"], 3)
        self.assertEqual(after["max_replay_supports"], 2)
        before["prefix_batch_returns"] = -1
        self.assertEqual(store.costs["prefix_batch_returns"], 2)

    def test_store_retains_no_old_cache_partial_batch_or_array_and_close_releases_live_handles(self):
        source, model = ResidentViewSource(batch()), encoder()
        references = []
        original = source.read_batch
        def capture(start, stop):
            value = original(start, stop)
            references.append(weakref.ref(value))
            return value
        with patch.object(source, "read_batch", side_effect=capture):
            store = PrefixStore.build(source, model, role="adaptive", directory=self.root/"store", limits=StreamLimits())
        self.addCleanup(store.close)
        self.assertTrue(all(value() is None for value in references))
        self.assertFalse(any(isinstance(value, (NativeHOnlyBatch, NativePrefixCache, torch.Tensor, np.ndarray))
                             for value in store.__dict__.values()))
        files = {value.name for value in (self.root/"store").iterdir()}
        store.close()
        store.close()
        self.assertIsNone(store.encoder)
        self.assertIsNone(store.source)
        with self.assertRaisesRegex(ValueError, "closed"):
            store.features(0, 2)
        self.assertEqual(files, {value.name for value in (self.root/"store").iterdir()})

    def test_deadlines_and_inference_mode_leave_failed_unloadable_roots(self):
        for index, inference in enumerate((False, True)):
            directory = self.root/f"deadline-inference-{index}"
            source, model = ResidentViewSource(batch(1)), encoder()
            if inference:
                with torch.inference_mode(), self.assertRaises(ValueError):
                    PrefixStore.build(source, model, role="adaptive",
                                      directory=directory, limits=StreamLimits())
            else:
                with self.assertRaises(TimeoutError):
                    PrefixStore.build(source, model, role="adaptive",
                                      directory=directory, limits=StreamLimits(), deadline=0)
            self.assertTrue((directory/"FAILED").is_file())
            self.assertFalse((directory/"manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
