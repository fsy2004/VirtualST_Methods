"""Behavior tests for the frozen image-only extraction boundary."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src import frozen_kaiko_encoder as encoder
from src import stnet_input


class ImageOnlyFake(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen = 0

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        assert tensor.ndim == 4 and tensor.shape[1:] == (3, 224, 224)
        assert tensor.dtype == torch.float32
        assert float(tensor.min()) >= -1 and float(tensor.max()) <= 1
        self.seen += len(tensor)
        return tensor[:, :1].mean(dim=(2, 3)).repeat(1, encoder.EMBEDDING_DIM)


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> tuple[argparse.Namespace, stnet_input.SectionData]:
    root = tmp_path
    (root / "manifests").mkdir()
    (root / "data/encoders/kaiko-vitb16/0.0.1").mkdir(parents=True)
    (root / "data/runtime/b13_pkgs").mkdir(parents=True)
    (root / "data/derived/fake").mkdir(parents=True)
    (root / "experiments/fake").mkdir(parents=True)
    input_path = root / "manifests/input.json"
    input_path.write_text("{}", encoding="utf-8")
    weight = root / "data/encoders/kaiko-vitb16/0.0.1/vitb16.pth"
    weight.write_bytes(b"fixture-weight")
    license_path = weight.parent / "LICENSE.original.txt"
    license_path.write_text("fixture license", encoding="utf-8")
    resource = {
        "encoder": "Kaiko pathology ViT-B/16", "release_tag": "0.0.1",
        "source_repository_revision": "fixture", "server": False,
        "allowed_sections": ["BC23287_C1"],
        "maximum_pilot_wall_seconds": 600,
        "maximum_initial_batch_size": 8,
        "maximum_image_pixels": 100000000,
        "maximum_selected_count_bytes": 134217728,
        "maximum_torch_threads": 4,
        "outputs": "data/derived/fake and experiments/fake receipts",
        "destination": "data/encoders/kaiko-vitb16/0.0.1/vitb16.pth",
        "bytes": weight.stat().st_size,
        "publisher_sha256": None,
        "license_sha256": _sha(license_path),
        "runtime_target": "data/runtime/b13_pkgs",
        "dependency_artifact": {"version": "1.0.30"},
    }
    (root / "manifests/resource.json").write_text(json.dumps(resource), encoding="utf-8")
    args = argparse.Namespace(
        repository_root=str(root), resource_manifest="manifests/resource.json",
        input_manifest="manifests/input.json", catalog_manifest=None,
        section=["BC23287_C1"], weight_file=resource["destination"],
        expected_weight_sha256=_sha(weight), output_dir="data/derived/fake",
        receipt="experiments/fake/pilot.json", batch_size=2,
        max_wall_seconds=600, max_image_pixels=100000000,
        max_selected_count_bytes=134217728, torch_threads=2, device="cpu",
    )
    spots = (stnet_input.Spot("1x1", 1, 1, 112.5, 113.5),
             stnet_input.Spot("2x2", 2, 2, 300.0, 200.0))
    counts = np.asarray([[99, 1], [0, 25]], dtype=np.int64)
    counts.setflags(write=False)
    data = stnet_input.SectionData(
        section="BC23287_C1", source_patient_label="BC23287", gene_ids=("ENSG1", "ENSG2"),
        spots=spots, counts=counts, excluded_count_ids=("3x3",), repository_root=root,
        image_path=root / "fixture.jpg", image_width=1000, image_height=1000,
        max_image_pixels=100000000, manifest_sha256=_sha(input_path),
        catalog_manifest_sha256=None,
        source_files=tuple({"role": role, "sha256": "a" * 64, "bytes": 1,
                            "destination": f"data/fake/{role}"}
                           for role in ("count_matrix", "histology_image", "spot_coordinates")),
        excluded_coordinate_ids=(),
    )
    return args, data


def _crops(data: stnet_input.SectionData):
    for index, spot in enumerate(data.spots):
        yield stnet_input.Crop(
            spot.source_id, spot.x, spot.y, round(spot.x), round(spot.y),
            (0, 0, 0, 0), Image.new("RGB", (224, 224), (64 + 128 * index, 64, 64)),
        )


class FrozenKaikoEncoderTests(unittest.TestCase):
    def test_run_preserves_source_order_and_excludes_rna_from_embeddings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args, data = _fixture(root)
            fake = ImageOnlyFake()
            with patch.object(encoder.stnet_input, "iter_crops", lambda *_a, **_k: _crops(data)):
                receipt = encoder.run(args, model_loader=lambda *_a: fake,
                                      section_loader=lambda *_a, **_k: data)
            self.assertEqual(receipt["status"], "complete")
            self.assertEqual(fake.seen, 2)
            self.assertEqual(receipt["sections"][0]["excluded_count_id_count"], 1)
            self.assertEqual(receipt["sections"][0]["excluded_coordinate_id_count"], 0)
            self.assertEqual(receipt["sections"][0]["gene_id_sha256"], encoder._hash_gene_ids(data.gene_ids))
            output = root / receipt["sections"][0]["output"]
            record = encoder.load_embeddings(output,
                                             expected_sha256=receipt["sections"][0]["output_sha256"],
                                             expected_spot_ids=[s.source_id for s in data.spots])
            self.assertEqual(record["xy"].tolist(), [[112.5, 113.5], [300.0, 200.0]])
            self.assertEqual(record["center_xy"].tolist(), [[112, 114], [300, 200]])
            self.assertEqual(record["embeddings"].shape, (2, 768))
            self.assertLess(float(record["embeddings"][0, 0]), float(record["embeddings"][1, 0]))
            with np.load(output, allow_pickle=False) as archive:
                self.assertFalse({"counts", "gene_ids", "target_rna"} & set(archive.files))
            self.assertEqual(json.loads((root / args.receipt).read_text(encoding="utf-8"))["status"], "complete")

    def test_wrong_crop_id_fails_and_never_writes_complete_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args, data = _fixture(root)
            wrong = list(_crops(data))
            wrong[1] = stnet_input.Crop("9x9", wrong[1].x, wrong[1].y,
                                       wrong[1].center_col, wrong[1].center_row,
                                       wrong[1].padding_left_top_right_bottom, wrong[1].image)
            with patch.object(encoder.stnet_input, "iter_crops", lambda *_a, **_k: iter(wrong)):
                with self.assertRaisesRegex(ValueError, "crop ID or center"):
                    encoder.run(args, model_loader=lambda *_a: ImageOnlyFake(),
                                section_loader=lambda *_a, **_k: data)
            receipt = json.loads((root / args.receipt).read_text(encoding="utf-8"))
            self.assertEqual(receipt["status"], "failed")
            self.assertFalse((root / args.output_dir / "BC23287_C1.npz").exists())

    def test_weight_hash_mismatch_rejects_before_any_model_or_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args, _ = _fixture(root)
            args.expected_weight_sha256 = "0" * 64
            with self.assertRaisesRegex(ValueError, "weight SHA-256 mismatch"):
                encoder.run(args, model_loader=lambda *_a: self.fail("model must not load"))
            self.assertFalse((root / args.receipt).exists())

    def test_loader_rejects_spot_order_mismatch_and_corrupt_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args, data = _fixture(root)
            with patch.object(encoder.stnet_input, "iter_crops", lambda *_a, **_k: _crops(data)):
                encoder.run(args, model_loader=lambda *_a: ImageOnlyFake(),
                            section_loader=lambda *_a, **_k: data)
            output = root / args.output_dir / "BC23287_C1.npz"
            with self.assertRaisesRegex(ValueError, "spot order"):
                encoder.load_embeddings(output, expected_spot_ids=["2x2", "1x1"])
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                encoder.load_embeddings(output, expected_sha256="0" * 64)


if __name__ == "__main__":
    unittest.main()
