"""Constructed CPU-only serialization checks; no actual weights, fit or update."""
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from virtualst.he_st_native_geometry_v001 import build_geometry
from virtualst.he_st_native_learner_v001.contracts import ImageInput, LearnerBudget
from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
from virtualst.he_st_native_learner_v001.model import NativeLearner
from virtualst.he_st_native_learner_v001 import persistence as p

COUNTS = {"fake_backbone_constructions": 0, "learner_constructions": 0,
          "exports": 0, "load_attempts": 0, "selected_loads": 0,
          "resume_exports": 0, "resume_loads": 0,
          "predict_calls": 0, "fake_full_forwards": 0, "fake_patch_calls": 0,
          "fake_block_calls": 0, "backwards": 0, "optimizer_updates": 0,
          "actual_model_constructions": 0, "actual_weight_reads": 0,
          "actual_base_loads": 0, "actual_payloads": 0}
LEDGERS = []
BASE = {"kind": "constructed_fake", "identifier": "persistence_fake_v001",
        "weights_claim": "invented_no_actual_base_weight_load"}
WORK = Path(__file__).resolve().parents[2] / "work/method_construction_20261016/he_st_native_learner_v001/persistence"


class FakePatch(nn.Module):
    num_patches = 196

    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Linear(3, dim)

    def forward(self, views):
        COUNTS["fake_patch_calls"] += 1
        return self.projection(F.avg_pool2d(views, 16).flatten(2).transpose(1, 2))


class FakeBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):
        COUNTS["fake_block_calls"] += 1
        return x + .04 * self.linear(x + x.mean(1, keepdim=True))


class FakeBackbone(nn.Module):
    constructed_fake = True
    fake_id = "persistence_fake_v001"
    num_prefix_tokens = 1

    def __init__(self):
        super().__init__()
        COUNTS["fake_backbone_constructions"] += 1
        self.embed_dim = 4
        self.patch_embed = FakePatch(4)
        self.cls_token = nn.Parameter(torch.randn(1, 1, 4) * .03)
        self.pos_embed = nn.Parameter(torch.randn(1, 197, 4) * .02)
        self.patch_drop = nn.Identity()
        self.norm_pre = nn.LayerNorm(4)
        self.blocks = nn.ModuleList([FakeBlock(4) for _ in range(12)])
        self.norm = nn.LayerNorm(4)

    def _pos_embed(self, x):
        return torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), 1) + self.pos_embed

    def forward_features(self, views):
        COUNTS["fake_full_forwards"] += 1
        x = self.norm_pre(self.patch_drop(self._pos_embed(self.patch_embed(views))))
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def factory(base):
    if base != BASE:
        raise ValueError("fake factory received another base")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        return FakeBackbone()


def learner(arm="profile"):
    COUNTS["learner_constructions"] += 1
    model = NativeLearner(WindowEncoder(factory(BASE), hidden=3, seed=13, base_reference=BASE),
                          ("gene-A", "gene-B", "gene-C"), arm=arm, K=2, seed=29)
    # Constructed selected values differ from factory initialization without fit.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                parameter.add_(.012 if name.startswith("head.") else .021)
    return model


def image(*, width=31, centers=((1., 1.), (9., 7.), (29., 19.)), image_id="NEW-image"):
    height = 21
    yy, xx = np.indices((height, width))
    rgb = np.stack(((xx*17+yy)%256, (xx+yy*9)%256, (3*xx+yy*7)%256), -1).astype(np.uint8)
    geometry = build_geometry(source_id="NEW-invented-source", image_id=image_id,
        image_width=width, image_height=height, support_ids=tuple(f"new-bag-{i}" for i in range(len(centers))),
        centers_xy=centers, window_side=28, tokens_per_side=14)
    return ImageInput(rgb, geometry)


def budget():
    return LearnerBudget(seconds=20., max_bytes=64*1024**2, max_prefix_calls=20, max_late_calls=20,
        max_backwards=0, max_updates=0, max_trials=0, max_outer=0, max_head=0, max_root=0, max_cg=0)


def new_directory(label):
    root = Path(os.environ.get("NATIVE_PERSISTENCE_ARTIFACT_DIR", str(WORK / "fixtures")))
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=label + "_", dir=root))


def export(model, label):
    directory = new_directory(label)
    COUNTS["exports"] += 1
    p.save_h_only(model, directory, fit_ancestry={"fit_id": "constructed-no-fit", "source_ids": ["invented"]})
    return directory


def load(directory, **kwargs):
    COUNTS["load_attempts"] += 1
    ledger = {}
    LEDGERS.append(ledger)
    try:
        return p.load_h_only(directory, backbone_factory=kwargs.pop("backbone_factory", factory), ledger=ledger, **kwargs)
    finally:
        COUNTS["learner_constructions"] += ledger.get("H_only_learner_constructions", 0)
        COUNTS["selected_loads"] += ledger.get("H_only_selected_state_loads", 0)


def predict(model, input_image):
    COUNTS["predict_calls"] += 1
    ledger = {}
    LEDGERS.append(ledger)
    return model.predict(input_image, budget=budget(), ledger=ledger)


def metadata(directory):
    return json.loads((directory / "metadata.json").read_text(encoding="utf-8"))


def rewrite(directory, value):
    (directory / "metadata.json").write_text(json.dumps(value, allow_nan=False), encoding="utf-8")


def resume_metadata():
    return {"h_only_reference": {"path": "relative/h_only/metadata.json", "sha256": "a"*64},
        "fit_ancestry": {"fit_id": "constructed-no-fit"}, "accepted_steps": 2,
        "counters": {"outer": 2, "head": 4, "root": 8, "cg": 3, "updates": 2},
        "damping": .125, "optimizer": {"kind": "accepted-example-only", "config": {"lr": .01}},
        "cache_references": [{"id": "cache-id-only", "sha256": "b"*64}]}


def resume_state():
    return {"rms.image": torch.tensor([.25, .5], dtype=torch.float64),
            "ridge_anchor.head.alpha": torch.tensor([1., 2.], dtype=torch.float64),
            "optimizer.image.exp_avg": torch.tensor([.1, .2], dtype=torch.float32),
            "optimizer.image.step": torch.tensor(2, dtype=torch.int64)}


class PersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def roundtrip(self, arm):
        model = learner(arm)
        novel = image()
        expected = predict(model, novel)
        before = dict(COUNTS)
        directory = export(model, arm)
        # All forward entry points fail if serialization accidentally uses them.
        with patch.object(FakeBackbone, "forward_features", side_effect=AssertionError("export/load forward")), \
             patch.object(FakePatch, "forward", side_effect=AssertionError("export/load patch")), \
             patch.object(FakeBlock, "forward", side_effect=AssertionError("export/load block")):
            loaded = load(directory, expected_base_reference=BASE,
                          expected_gene_ids=model.gene_ids)
        self.assertEqual(COUNTS["fake_patch_calls"], before["fake_patch_calls"])
        self.assertEqual(COUNTS["fake_block_calls"], before["fake_block_calls"])
        actual = predict(loaded, novel)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.float64)
        self.assertFalse(actual.flags.writeable)
        self.assertEqual(actual.shape, (3, 3))
        other = image(width=25, centers=((2., 2.),), image_id="another-NEW-geometry")
        self.assertEqual(predict(loaded, other).shape, (1, 3))
        for value in loaded.head.parameters():
            self.assertEqual(value.dtype, torch.float64)
            self.assertEqual(value.device.type, "cpu")
        saved = metadata(directory)
        self.assertNotIn("geometry_identity", json.dumps(saved))
        self.assertNotIn("pixel_sha256", json.dumps(saved))
        for name, value in loaded.selected_state_dict().items():
            torch.testing.assert_close(value, model.selected_state_dict()[name], rtol=0, atol=0)
        with zipfile.ZipFile(directory / "state.npz") as archive:
            self.assertTrue(all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist()))
        self.assertTrue(all(not e["name"].startswith("encoder.backbone.blocks.0.") for e in saved["archive"]["tensors"]))

    def test_profile_new_image_geometry_roundtrip(self):
        self.roundtrip("profile")

    def test_mil_new_image_geometry_roundtrip(self):
        self.roundtrip("mil")

    def test_metadata_base_transform_panel_source_unknown_reject_before_factory(self):
        model = learner()
        changes = (lambda x: x.update(base_reference={"kind": "wrong"}),
                   lambda x: x["transform"].update(interpolation="nearest"),
                   lambda x: x["architecture"]["gene_ids"].reverse(),
                   lambda x: x["source_identity"].update(protocol="different"),
                   lambda x: x.update(unknown=True))
        for i, change in enumerate(changes):
            with self.subTest(case=i):
                directory = export(model, "metadata-reject")
                value = metadata(directory)
                change(value)
                rewrite(directory, value)
                with patch.object(p, "_read_archive", wraps=p._read_archive) as read, \
                     self.assertRaises(ValueError):
                    load(directory, backbone_factory=lambda _: self.fail("factory before metadata validation"),
                         expected_base_reference=BASE)
                read.assert_not_called()

    def test_expected_ordered_panel_rejects_before_factory(self):
        directory = export(learner(), "panel")
        with self.assertRaises(ValueError):
            load(directory, expected_gene_ids=["gene-B", "gene-A", "gene-C"],
                 backbone_factory=lambda _: self.fail("factory before panel check"))

    def test_resolved_frozen_base_bytes_reject_before_selected_mutation(self):
        directory = export(learner(), "base-bytes")
        holder = {}
        def changed(base):
            holder["backbone"] = factory(base)
            with torch.no_grad():
                holder["backbone"].pos_embed.add_(.5)
            holder["original"] = holder["backbone"].blocks[11].linear.weight.detach().clone()
            return holder["backbone"]
        with patch.object(NativeLearner, "load_selected_state_dict", side_effect=AssertionError("state mutated")), \
             self.assertRaises(ValueError):
            load(directory, backbone_factory=changed)
        torch.testing.assert_close(holder["backbone"].blocks[11].linear.weight, holder["original"], rtol=0, atol=0)

    def test_backbone_construction_identity_rejects(self):
        directory = export(learner(), "base-identity")
        def changed(base):
            result = factory(base)
            result.fake_id = "different-fake"
            return result
        with patch.object(NativeLearner, "load_selected_state_dict", side_effect=AssertionError("state mutated")), \
             self.assertRaises(ValueError):
            load(directory, backbone_factory=changed)

    def test_unknown_selected_shape_dtype_and_hash_reject_before_factory(self):
        changes = (lambda x: x["archive"]["tensors"][0].update(name="encoder.backbone.blocks.0.weight"),
                   lambda x: next(e for e in x["archive"]["tensors"] if e["name"] == "head.alpha").update(shape=[4, 1]),
                   lambda x: next(e for e in x["archive"]["tensors"] if e["name"] == "head.alpha").update(dtype="float32"),
                   lambda x: x["archive"].update(sha256="0"*64))
        for i, change in enumerate(changes):
            with self.subTest(case=i):
                directory = export(learner(), "state-reject")
                value = metadata(directory)
                change(value)
                rewrite(directory, value)
                with self.assertRaises(ValueError):
                    load(directory, backbone_factory=lambda _: self.fail("factory before full archive check"))

    def test_npy_header_shape_checked_after_matching_hashes(self):
        directory = export(learner(), "header")
        value = metadata(directory)
        with zipfile.ZipFile(directory / "state.npz") as archive:
            content = {info.filename: archive.read(info) for info in archive.infolist()}
        entry = value["archive"]["tensors"][0]
        # Same element count and byte length, valid hash, deliberately wrong header shape.
        raw = content[entry["member"]]
        array = np.load(io.BytesIO(raw), allow_pickle=False)
        buf = io.BytesIO()
        np.save(buf, array.reshape((1,) + array.shape), allow_pickle=False)
        content[entry["member"]] = buf.getvalue()
        entry["npy_bytes"] = len(buf.getvalue())
        entry["sha256"] = hashlib.sha256(buf.getvalue()).hexdigest()
        with zipfile.ZipFile(directory / "state.npz", "w", compression=zipfile.ZIP_STORED) as archive:
            for name, raw in content.items():
                archive.writestr(name, raw)
        raw = (directory / "state.npz").read_bytes()
        value["archive"].update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        rewrite(directory, value)
        with self.assertRaisesRegex(ValueError, "NPY header"):
            load(directory, backbone_factory=lambda _: self.fail("factory before header validation"))

    def test_duplicate_json_and_nonfinite_metadata_reject(self):
        for suffix in ('"duplicate":1,"duplicate":2', '"bad":NaN'):
            directory = export(learner(), "invalid-json")
            path = directory / "metadata.json"
            raw = path.read_text(encoding="utf-8").rstrip()
            path.write_text(raw[:-1] + "," + suffix + "}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load(directory, backbone_factory=lambda _: self.fail("factory before JSON check"))

    def test_nonfinite_selected_member_rejects_before_factory(self):
        directory = export(learner(), "nonfinite-state")
        value = metadata(directory)
        with zipfile.ZipFile(directory / "state.npz") as archive:
            content = {info.filename: archive.read(info) for info in archive.infolist()}
        entry = next(e for e in value["archive"]["tensors"] if e["name"] == "head.alpha")
        array = np.load(io.BytesIO(content[entry["member"]]), allow_pickle=False)
        array[0] = np.nan
        buf = io.BytesIO()
        np.save(buf, array, allow_pickle=False)
        content[entry["member"]] = buf.getvalue()
        entry.update(npy_bytes=len(buf.getvalue()), sha256=hashlib.sha256(buf.getvalue()).hexdigest())
        with zipfile.ZipFile(directory / "state.npz", "w", compression=zipfile.ZIP_STORED) as archive:
            for name, raw in content.items():
                archive.writestr(name, raw)
        raw = (directory / "state.npz").read_bytes()
        value["archive"].update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        rewrite(directory, value)
        with self.assertRaisesRegex(ValueError, "finite state"):
            load(directory, backbone_factory=lambda _: self.fail("factory before finite-state check"))

    def test_duplicate_and_compressed_archive_members_reject(self):
        for duplicate in (False, True):
            directory = export(learner(), "zip-members")
            value = metadata(directory)
            with zipfile.ZipFile(directory / "state.npz") as archive:
                content = {info.filename: archive.read(info) for info in archive.infolist()}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(directory / "state.npz", "w",
                        compression=zipfile.ZIP_STORED if duplicate else zipfile.ZIP_DEFLATED) as archive:
                    for name, raw in content.items():
                        archive.writestr(name, raw)
                    if duplicate:
                        name = next(iter(content))
                        archive.writestr(name, content[name])
            raw = (directory / "state.npz").read_bytes()
            value["archive"].update(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            rewrite(directory, value)
            with self.subTest(duplicate=duplicate), self.assertRaises(ValueError):
                load(directory, backbone_factory=lambda _: self.fail("factory before ZIP validation"))

    def test_forbidden_deployment_payload_is_recursive(self):
        model = learner()
        for key in ("counts", "RNA", "masks", "gradients", "optimizer", "training_cache", "e_state", "EState", "training-cache"):
            COUNTS["exports"] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.save_h_only(model, new_directory("payload-reject"),
                    fit_ancestry={"source_pins": [{"id": "invented", key: [1., 2.]}]})

    def test_all_selected_parameters_validate_before_any_mutation(self):
        model = learner()
        original = model.selected_state_dict()
        changed = {n: a + 1 for n, a in original.items()}
        changed["head.eta"] = changed["head.eta"].float()
        with self.assertRaises(ValueError):
            model.load_selected_state_dict(changed)
        for name, value in model.selected_state_dict().items():
            torch.testing.assert_close(value, original[name], rtol=0, atol=0)

    def test_resume_is_separate_numeric_schema_with_references_only(self):
        directory = new_directory("resume")
        expected_metadata, expected_state = resume_metadata(), resume_state()
        COUNTS["resume_exports"] += 1
        p.save_resume(expected_metadata, expected_state, directory)
        COUNTS["resume_loads"] += 1
        actual_metadata, actual_state = p.load_resume(directory)
        self.assertEqual(actual_metadata, expected_metadata)
        for name, value in expected_state.items():
            torch.testing.assert_close(actual_state[name], value, rtol=0, atol=0)
            self.assertEqual(actual_state[name].device.type, "cpu")
        self.assertEqual(metadata(directory)["schema"], p.RESUME_SCHEMA)
        with self.assertRaises(ValueError):
            load(directory, backbone_factory=lambda _: self.fail("resume used for deployment"))
        with self.assertRaises(ValueError):
            COUNTS["resume_loads"] += 1
            p.load_resume(export(learner(), "h-only-not-resume"))

    def test_resume_rejects_payload_nonfinite_and_incomplete_accepted_state(self):
        for key in ("counts", "gradients", "training_cache"):
            state = resume_state()
            state["optimizer." + key] = torch.ones(2, dtype=torch.float64)
            with self.subTest(key=key), self.assertRaises(ValueError):
                COUNTS["resume_exports"] += 1
                p.save_resume(resume_metadata(), state, new_directory("resume-payload"))
        value = resume_metadata()
        value["cache_references"] = [{"id": "cache", "pixels": [1, 2]}]
        with self.assertRaises(ValueError):
            COUNTS["resume_exports"] += 1
            p.save_resume(value, resume_state(), new_directory("resume-cache"))
        state = resume_state()
        state["rms.image"][0] = float("nan")
        with self.assertRaises(ValueError):
            COUNTS["resume_exports"] += 1
            p.save_resume(resume_metadata(), state, new_directory("resume-nan"))
        state = resume_state()
        del state["ridge_anchor.head.alpha"]
        with self.assertRaises(ValueError):
            COUNTS["resume_exports"] += 1
            p.save_resume(resume_metadata(), state, new_directory("resume-anchor"))

    def test_resume_requires_lawful_rms_anchors_and_pinned_h_only(self):
        states = []
        state = resume_state()
        state["rms.image"][0] = -.1
        states.append(state)
        state = resume_state()
        state["ridge_anchor.head.alpha"] = torch.ones(2, dtype=torch.int64)
        states.append(state)
        state = resume_state()
        state["optimizer.image.step"] = torch.tensor(-1, dtype=torch.int64)
        states.append(state)
        for state in states:
            COUNTS["resume_exports"] += 1
            with self.assertRaises(ValueError):
                p.save_resume(resume_metadata(), state, new_directory("resume-lawful"))
        value = resume_metadata()
        del value["h_only_reference"]["sha256"]
        COUNTS["resume_exports"] += 1
        with self.assertRaises(ValueError):
            p.save_resume(value, resume_state(), new_directory("resume-no-pin"))


if __name__ == "__main__":
    unittest.main()
