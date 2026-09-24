"""Small generated ST-Net-format fixtures; no scientific data or model fitting."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from src.stnet_input import audit_grid_scale, iter_crops, load_section


SECTION = "BC_fixture_C1"
PATIENT = "BC_fixture"


def fixture(root: Path, *, coordinates=None, count_rows=None, genes=None):
    folder = root / "data" / "STNet" / "mendeley_v5"
    folder.mkdir(parents=True, exist_ok=True)
    image_path = folder / "HE_fixture.png"
    image = Image.new("RGB", (10, 10))
    for y in range(10):
        for x in range(10):
            image.putpixel((x, y), (x, y, 0))
    image.save(image_path)
    coordinates = coordinates if coordinates is not None else [
        ("1x0", 4, 2), ("0x1", 2, 5), ("0x0", 2, 2),
    ]
    count_rows = count_rows if count_rows is not None else [
        ("0x0", "1.0", "2"), ("1x0", "3", "4.0"),
        ("0x1", "5", "6"), ("1x1", "7", "8"),
    ]
    genes = genes if genes is not None else ["ENSG_A", "ENSG_B"]
    coordinate_path = folder / "spots_fixture.csv.gz"
    count_path = folder / "fixture_stdata.tsv.gz"
    with gzip.open(coordinate_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["", "X", "Y"])
        writer.writerows(coordinates)
    with gzip.open(count_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["", *genes])
        writer.writerows(count_rows)

    def descriptor(role, path):
        raw = path.read_bytes()
        return dict(source_patient_label=PATIENT, section=SECTION, role=role,
                    filename=path.name, bytes=len(raw), sha256=sha256(raw).hexdigest(),
                    destination=path.relative_to(root).as_posix())

    files = [descriptor("count_matrix", count_path),
             descriptor("histology_image", image_path),
             descriptor("spot_coordinates", coordinate_path)]
    source_url = "https://example.test/stnet-fixture"
    probe = dict(schema="virtualst.public_structural_probe.v1",
                 selection=f"First source metadata section, {SECTION}, chosen before reading its outcomes",
                 source_url=source_url, files=files,
                 expected_total_bytes=sum(item["bytes"] for item in files))
    catalog = dict(schema_version=1, source_url=source_url, core_files=files)
    probe_path, catalog_path = root / "probe.json", root / "catalog.json"
    probe_path.write_text(json.dumps(probe), encoding="utf-8")
    catalog_path.write_text(json.dumps(catalog), encoding="utf-8")
    return probe_path, catalog_path, image_path


class STNetInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.probe, self.catalog, self.image = fixture(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def load(self, **kwargs):
        return load_section(self.probe, SECTION, repository_root=self.root,
                            catalog_manifest_path=self.catalog, **kwargs)

    def test_coordinate_order_exact_join_and_explicit_exclusion(self):
        data = self.load()
        self.assertEqual([spot.source_id for spot in data.spots], ["1x0", "0x1", "0x0"])
        self.assertEqual(data.counts.tolist(), [[3, 4], [5, 6], [1, 2]])
        self.assertEqual(data.excluded_coordinate_ids, ())
        self.assertEqual(data.excluded_count_ids, ("1x1",))
        self.assertEqual(data.source_patient_label, PATIENT)
        self.assertFalse(data.counts.flags.writeable)
        self.assertEqual(len(data.manifest_sha256), 64)
        self.assertEqual(len(data.catalog_manifest_sha256), 64)

    def test_declared_bytes_hash_and_catalog_identity_are_binding(self):
        raw = self.image.read_bytes()
        self.image.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.load()
        self.image.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError, "byte length mismatch"):
            self.load()
        self.image.write_bytes(raw)
        catalog = json.loads(self.catalog.read_text(encoding="utf-8"))
        catalog["core_files"][0]["sha256"] = "0" * 64
        self.catalog.write_text(json.dumps(catalog), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "probe and catalog disagree"):
            self.load()

    def test_probe_prose_is_not_section_id_but_file_sections_are_binding(self):
        self.assertEqual(self.load().section, SECTION)
        probe = json.loads(self.probe.read_text(encoding="utf-8"))
        probe["files"][1]["section"] = "different_section"
        self.probe.write_text(json.dumps(probe), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "probe file sections differ"):
            self.load()

    def test_duplicate_source_ids_fail_without_remapping(self):
        scenarios = [
            ([("1x0", 4, 2), ("1x0", 2, 5)], None, "duplicate or invalid coordinate"),
            (None, [("1x0", "1", "2"), ("1x0", "3", "4")], "duplicate count source ID"),
        ]
        for coords, rows, message in scenarios:
            with self.subTest(message=message):
                self.probe, self.catalog, self.image = fixture(
                    self.root, coordinates=coords, count_rows=rows)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_partial_inner_join_preserves_coordinate_order_and_both_exclusions(self):
        self.probe, self.catalog, self.image = fixture(self.root,
            coordinates=[("9x9", 1, 1), ("1x0", 4, 2), ("8x8", 8, 8), ("0x0", 2, 2)],
            count_rows=[("0x0", "1", "2"), ("7x7", "100", "0"),
                        ("1x0", "3", "4"), ("1x1", "7", "8")])
        data = self.load()
        self.assertEqual([spot.source_id for spot in data.spots], ["1x0", "0x0"])
        self.assertEqual(data.counts.tolist(), [[3, 4], [1, 2]])
        self.assertEqual(data.excluded_coordinate_ids, ("9x9", "8x8"))
        self.assertEqual(data.excluded_count_ids, ("7x7", "1x1"))
        self.assertEqual([crop.source_id for crop in iter_crops(data, 1)], ["1x0", "0x0"])

    def test_empty_inner_join_and_invalid_excluded_count_fail(self):
        self.probe, self.catalog, self.image = fixture(self.root,
            coordinates=[("9x9", 1, 1)], count_rows=[("0x0", "1", "2")])
        with self.assertRaisesRegex(ValueError, "empty exact coordinate/count ID intersection"):
            self.load()
        self.probe, self.catalog, self.image = fixture(self.root,
            coordinates=[("1x0", 4, 2)],
            count_rows=[("1x0", "3", "4"), ("9x9", "NaN", "0")])
        with self.assertRaisesRegex(ValueError, "counts must be finite nonnegative exact integers"):
            self.load()
        self.probe, self.catalog, self.image = fixture(self.root,
            coordinates=[("9x9", 100, 100), ("1x0", 4, 2)],
            count_rows=[("1x0", "3", "4")])
        self.assertEqual([s.source_id for s in self.load().spots], ["1x0"])

    def test_invalid_counts_and_gene_duplicates_fail(self):
        for bad in ("-1", "NaN", "1.5", "0.99999999999999999", "9223372036854775808"):
            with self.subTest(count=bad):
                rows = [("0x0", bad, "2"), ("1x0", "3", "4"), ("0x1", "5", "6")]
                self.probe, self.catalog, self.image = fixture(self.root, count_rows=rows)
                with self.assertRaisesRegex(ValueError, "counts must be finite nonnegative exact integers"):
                    self.load()
        self.probe, self.catalog, self.image = fixture(self.root, genes=["G", "G"])
        with self.assertRaisesRegex(ValueError, "duplicate gene names"):
            self.load()

    def test_raw_pixel_bounds_and_decode_ceiling(self):
        with self.assertRaisesRegex(ValueError, "decode pixel ceiling"):
            self.load(max_image_pixels=99)
        self.probe, self.catalog, self.image = fixture(
            self.root, coordinates=[("1x0", 10, 2), ("0x1", 2, 5), ("0x0", 2, 2)])
        with self.assertRaisesRegex(ValueError, "outside raw image bounds"):
            self.load()
        self.probe, self.catalog, self.image = fixture(
            self.root, coordinates=[("1x0", 9.8, 2)])
        with self.assertRaisesRegex(ValueError, "rounded pixel center outside image"):
            list(iter_crops(self.load(), 1, border="pad"))

    def test_crop_ties_even_and_border_policy(self):
        self.probe, self.catalog, self.image = fixture(
            self.root, coordinates=[("1x0", 2.5, 2.5), ("0x1", 3.5, 2.5)])
        data = self.load()
        crops = list(iter_crops(data, 1))
        self.assertEqual([(c.center_col, c.center_row) for c in crops], [(2, 2), (4, 2)])
        self.assertEqual([c.image.getpixel((0, 0)) for c in crops], [(2, 2, 0), (4, 2, 0)])
        self.assertEqual((crops[0].x, crops[0].y), (2.5, 2.5))
        self.probe, self.catalog, self.image = fixture(
            self.root, coordinates=[("1x0", 0.2, 2.0)])
        data = self.load()
        with self.assertRaisesRegex(ValueError, "crosses image border"):
            list(iter_crops(data, 3))
        crop = next(iter_crops(data, 3, border="pad"))
        self.assertEqual(crop.padding_left_top_right_bottom, (1, 0, 0, 0))
        self.assertEqual(crop.image.getpixel((0, 1)), (0, 0, 0))
        self.assertEqual(crop.image.getpixel((1, 1)), (0, 2, 0))
        raw = self.image.read_bytes()
        self.image.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            next(iter_crops(data, 3, border="pad"))

    def test_affine_audit_reports_residual_and_nominal_scale(self):
        data = self.load()
        audit = audit_grid_scale(data, nominal_pitch_um=200)
        self.assertAlmostEqual(audit["grid_row_pitch_px"], 2)
        self.assertAlmostEqual(audit["grid_col_pitch_px"], 3)
        self.assertAlmostEqual(audit["anisotropy_ratio"], 1.5)
        self.assertAlmostEqual(audit["axis_angle_deg"], 90)
        self.assertAlmostEqual(audit["residual_rms_px"], 0, places=12)
        self.assertAlmostEqual(audit["mpp_row_estimated_from_nominal_pitch"], 100)
        self.assertIn("not calibrated scanner", audit["interpretation"])


if __name__ == "__main__":
    unittest.main()
