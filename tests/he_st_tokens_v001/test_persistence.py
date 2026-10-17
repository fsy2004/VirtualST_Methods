"""Tiny CPU fake-backbone roundtrip and adversarial non-pickle archive checks."""
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from virtualst.he_st_tokens_v001 import loader, persistence as p
from virtualst.he_st_tokens_v001.contract import NativeScoreRecord, TokenHOnlyInputs
from virtualst.he_st_tokens_v001.geometry import TokenGeometry
from virtualst.he_st_tokens_v001.model import NativeTokenAdapter

SCRATCH = Path(__file__).resolve().parents[2] / "work/method_construction_20261016/he_st_tokens_v001/storage_checks/tmp"


class FakeBackbone(torch.nn.Module):
    def __init__(self, dim=6):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(123)
            self.patch = torch.nn.Linear(3, dim)
            self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(11)] + [torch.nn.Linear(dim, dim)])
            self.norm = torch.nn.LayerNorm(dim)
        self.calls = 0
        self._token_base_reference = loader.base_reference()

    def forward_features(self, views):
        self.calls += 1
        patches = torch.nn.functional.avg_pool2d(views, 16, 16).flatten(2).transpose(1, 2)
        values = self.norm(self.blocks[11](self.patch(patches)))
        return torch.cat((values.mean(1, keepdim=True), values), 1)


class PersistenceChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        SCRATCH.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "snapshot"
        self.geometry = TokenGeometry.standard448()
        x = np.arange(448 * 448 * 3, dtype=np.uint32).reshape(448, 448, 3)
        self.image = TokenHOnlyInputs((x % 256).astype(np.uint8), self.geometry,
            input_id="invented_pixels", source_group="invented_source", section_id="invented_section")
        self.adapter = NativeTokenAdapter(FakeBackbone(), embedding_dim=6, hidden=4, device="cpu")

    def snapshot(self, **changes):
        arguments = {"adapter": self.adapter, "image_template": self.image,
            "base_reference": loader.base_reference(),
            "probe_info": {"probe_id": "fake_only", "evidence_kind": "constructed_interface",
                           "optimizer_updates": 0, "actual_biological_payload": False}}
        arguments.update(changes)
        return p.TokenSnapshot.from_adapter(**arguments)

    def saved(self):
        snapshot = self.snapshot()
        snapshot.save(self.directory)
        return snapshot

    def metadata(self):
        return json.loads((self.directory / "metadata.json").read_text())

    def write_metadata(self, value):
        (self.directory / "metadata.json").write_text(json.dumps(value), encoding="utf-8")

    def load(self):
        with patch.object(loader, "load_base", side_effect=lambda *args, **kwargs: FakeBackbone()) as call:
            result = p.TokenSnapshot.load(self.directory, Path(self.temp.name), device="cpu", ledger={})
        self.assertEqual(call.call_count, 1)
        return result

    def rewrite_archive(self, transform, compression=zipfile.ZIP_STORED):
        value = self.metadata()
        target = self.directory / "state.npz"
        with zipfile.ZipFile(target) as archive:
            content = [(entry, archive.read(entry["member"])) for entry in value["archive"]["tensors"]]
        with zipfile.ZipFile(target, "w", compression=compression) as archive:
            for index, (entry, raw) in enumerate(content):
                raw = transform(index, entry, raw)
                archive.writestr(entry["member"], raw)
                entry["npy_bytes"] = len(raw)
                entry["sha256"] = hashlib.sha256(raw).hexdigest()
        raw = target.read_bytes()
        value["archive"]["bytes"] = len(raw)
        value["archive"]["sha256"] = hashlib.sha256(raw).hexdigest()
        self.write_metadata(value)

    def test_roundtrip_one_explicit_forward_and_readonly_cpu64(self):
        with torch.no_grad():
            expected = self.adapter(self.image)["mu"].numpy().copy()
        snapshot = self.saved()
        self.assertEqual(self.adapter.backbone.calls, 1)
        loaded = self.load()
        self.assertEqual(loaded.backbone.calls, 0)
        actual = loaded.predict(self.image)
        self.assertEqual(loaded.backbone.calls, 1)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        self.assertEqual(actual.dtype, np.float64)
        self.assertFalse(actual.flags.writeable)
        with self.assertRaises(ValueError):
            actual.setflags(write=True)
        self.assertEqual(snapshot.metadata, loaded.metadata)

    def test_export_contains_only_selected_base_head_and_profile(self):
        snapshot = self.saved()
        names = dict(snapshot._state)
        self.assertTrue(p.HEAD_NAMES.issubset(names))
        self.assertFalse(any(k.startswith("backbone.patch.") for k in names))
        self.assertTrue(all(p._allowed(k) for k in names))
        self.assertEqual(names["profile_logits"].dtype, np.float64)
        self.assertTrue(all(v.dtype == np.float32 for k, v in names.items() if k != "profile_logits"))
        self.assertLess(sum(f.stat().st_size for f in self.directory.iterdir()), p.MAX_BYTES)
        self.assertEqual({f.name for f in self.directory.iterdir()}, {"metadata.json", "state.npz"})
        with zipfile.ZipFile(self.directory / "state.npz") as archive:
            self.assertTrue(all(i.compress_type == zipfile.ZIP_STORED for i in archive.infolist()))

    def test_snapshot_immutable_against_later_parameter_changes(self):
        snapshot = self.snapshot()
        before = dict(snapshot._state)["fusion.bias"].copy()
        with torch.no_grad():
            self.adapter.fusion.bias.add_(5)
        np.testing.assert_array_equal(dict(snapshot._state)["fusion.bias"], before)

    def test_save_does_not_overwrite(self):
        snapshot = self.saved()
        with self.assertRaises(FileExistsError):
            snapshot.save(self.directory)

    def test_no_implicit_forwards_export_save_load(self):
        self.saved()
        self.assertEqual(self.adapter.backbone.calls, 0)
        loaded = self.load()
        self.assertEqual(loaded.backbone.calls, 0)

    def test_reject_target_record_as_export_or_predict_input(self):
        record = NativeScoreRecord(self.image, np.ones((4, 3), np.float64),
            np.ones((4, 3), bool), np.ones(4, np.float64), truth_input_id="invented_counts")
        with self.assertRaises(TypeError):
            self.snapshot(image_template=record)
        self.saved()
        with self.assertRaises(TypeError):
            self.load().predict(record)

    def test_predict_rejects_changed_panel_source_or_pixels_before_forward(self):
        self.saved()
        loaded = self.load()
        for kwargs in ({"gene_ids": ("g2", "g1", "g3")}, {"source_group": "other"},
                       {"canvas": np.zeros((448, 448, 3), np.uint8)}):
            fields = {"canvas": self.image.canvas, "geometry": self.geometry,
                "gene_ids": self.image.gene_ids, "input_id": self.image.input_id,
                "source_group": self.image.source_group, "section_id": self.image.section_id}
            fields.update(kwargs)
            with self.assertRaisesRegex(ValueError, "binding"):
                loaded.predict(TokenHOnlyInputs(**fields))
        self.assertEqual(loaded.backbone.calls, 0)

    def test_export_rejects_unverified_or_other_base(self):
        self.adapter.backbone._token_base_reference = None
        with self.assertRaisesRegex(ValueError, "identity"):
            self.snapshot()
        reference = loader.base_reference()
        reference["weight_path"] = "outside.pth"
        with self.assertRaises(ValueError):
            self.snapshot(base_reference=reference)

    def test_target_arrays_and_nested_target_metadata_rejected(self):
        for info in ({"counts": [[1]]}, {"cost": {"depth": [1]}},
                     {"cost": {"pixels": torch.ones(1)}}, {"cost": np.ones(1)},
                     {"status": float("nan")}, {"unrecognized": "field"}):
            with self.assertRaises(ValueError):
                self.snapshot(probe_info=info)

    def test_full_base_dtype_missing_head_and_nonfinite_rejected(self):
        snapshot = self.snapshot()
        original = dict(snapshot._state)
        cases = [{**original, "backbone.patch.weight": np.ones((6, 3), np.float32)},
                 {**original, "fusion.bias": original["fusion.bias"].astype(np.float64)},
                 {**original, "gate.bias": np.full(2, np.nan, np.float32)},
                 {k: v for k, v in original.items() if k != "profile_logits"}]
        for state in cases:
            with self.assertRaises(ValueError):
                p.TokenSnapshot(snapshot._metadata_json, tuple(state.items()))

    def test_malicious_base_and_geometry_rejected_before_base_load(self):
        self.saved()
        original = self.metadata()
        for key in ("base_reference", "geometry", "architecture"):
            value = json.loads(json.dumps(original))
            value[key]["unexpected"] = "changed"
            self.write_metadata(value)
            with patch.object(loader, "load_base") as load:
                with self.assertRaises(ValueError):
                    p.TokenSnapshot.load(self.directory, self.temp.name, device="cpu")
                load.assert_not_called()

    def test_json_duplicate_unknown_and_oversized_rejected(self):
        self.saved()
        target = self.directory / "metadata.json"
        for content in ('{"schema":1,"schema":2}', " " * (p.MAX_JSON_BYTES + 1), "{bad json"):
            target.write_text(content)
            with self.assertRaises(ValueError):
                p.TokenSnapshot.load(self.directory, self.temp.name, device="cpu")

    def test_archive_and_member_hash_changes_rejected(self):
        self.saved()
        path = self.directory / "state.npz"
        raw = bytearray(path.read_bytes())
        raw[len(raw) // 2] ^= 1
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "hash"):
            self.load()

    def test_member_size_shape_bound_rejected_before_archive_array_read(self):
        self.saved()
        value = self.metadata()
        value["archive"]["tensors"][0]["shape"] = [4097, 4097]
        self.write_metadata(value)
        with patch.object(loader, "load_base") as load:
            with self.assertRaisesRegex(ValueError, "specification"):
                p.TokenSnapshot.load(self.directory, self.temp.name, device="cpu")
            load.assert_not_called()

    def test_compressed_archive_rejected(self):
        self.saved()
        self.rewrite_archive(lambda index, entry, raw: raw, compression=zipfile.ZIP_DEFLATED)
        with self.assertRaisesRegex(ValueError, "compressed"):
            self.load()

    def test_object_dtype_header_rejected_without_pickle(self):
        self.saved()
        def transform(index, entry, raw):
            if index:
                return raw
            buffer = io.BytesIO()
            # Write only an NPY header with object dtype; never create a pickle payload.
            np.lib.format.write_array_header_1_0(buffer,
                {"descr": "|O", "fortran_order": False, "shape": tuple(entry["shape"])})
            return buffer.getvalue() + bytes(np.prod(entry["shape"]) * 4)
        self.rewrite_archive(transform)
        with self.assertRaisesRegex(ValueError, "NPY header"):
            self.load()

    def test_wrong_selected_name_and_wrong_shapes_rejected(self):
        self.saved()
        value = self.metadata()
        value["archive"]["tensors"][0]["name"] = "backbone.blocks.0.weight"
        self.write_metadata(value)
        with self.assertRaisesRegex(ValueError, "specification"):
            self.load()


if __name__ == "__main__":
    unittest.main()
