"""Contract tests: topology, orientation, missing truth and ID-only reading."""
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.m1_her2st_geometry import (
    PIN, SECTIONS, STROMA, TUMOR, _count_ids, build_geometry, load_geometry, source_paths,
)


def fixture(compartments=(TUMOR, STROMA, TUMOR, STROMA)):
    coordinates = ((1, 1), (2, 1), (1, 2), (2, 2))
    selections, labels = [], []
    for (x, y), label in zip(coordinates, compartments):
        selections.append({"x": str(x), "y": str(y), "new_x": str(x), "new_y": str(y),
                           "pixel_x": str(x * 100), "pixel_y": str(y * 100), "selected": "1"})
        # Label pixels use a scaled, vertically reversed coordinate frame.
        labels.append({"Row.names": f"source-{x}-{y}", "x": str(x + .02), "y": str(y - .02),
                       "pixel_x": str(x * 50), "pixel_y": str(300 - y * 50), "label": label})
    return selections, labels, [f"{x}x{y}" for x, y in coordinates]


class GeometryContract(unittest.TestCase):
    def test_cardinal_only_orientation_and_fixed_components(self):
        selections, labels, ids = fixture()
        geometry = build_geometry("synthetic", selections, labels, ids)
        self.assertEqual(geometry["spot_ids"], ids)
        self.assertEqual(len(geometry["boundary_edge_indices"]), 2)
        self.assertEqual(len(geometry["within_edge_indices"]), 2)
        self.assertEqual(geometry["boundary_components"], [[0, 1]])
        for plus, minus in geometry["edges"][geometry["boundary_edge_indices"]]:
            self.assertEqual(geometry["compartments"][plus], STROMA)
            self.assertEqual(geometry["compartments"][minus], TUMOR)
        self.assertTrue(np.all(np.abs(geometry["grid_xy"][geometry["edges"][:, 0]] -
                                     geometry["grid_xy"][geometry["edges"][:, 1]]).sum(1) == 1))
        np.testing.assert_allclose(geometry["query_rows"], geometry["query_gamma"] @ geometry["B"])
        np.testing.assert_allclose(geometry["query_rows"].sum(1), 0)
        np.testing.assert_allclose(np.maximum(geometry["query_rows"], 0).sum(1), 1)
        self.assertAlmostEqual(float(2 * geometry["omega"].sum() / len(ids)), 1)
        np.testing.assert_array_equal(geometry["edge_distance_pixels"], np.full(4, 100.))
        np.testing.assert_array_equal(geometry["edge_nominal_center_distance_um"], np.full(4, 200.))
        self.assertIsNone(geometry["microscope_mpp"])
        self.assertIsNone(geometry["capture_diameter_um"])

    def test_absent_truth_never_changes_geometry_or_renormalizes_report(self):
        selections, labels, ids = fixture()
        full = build_geometry("synthetic", selections, labels, ids)
        missing = build_geometry("synthetic", selections, labels, ids[1:])
        np.testing.assert_array_equal(full["edges"], missing["edges"])
        np.testing.assert_array_equal(full["query_rows"], missing["query_rows"])
        self.assertEqual(missing["spot_ids"], ids)
        self.assertEqual(missing["query_definitions"][0]["missing_truth_spot_ids"], ["1x1"])
        self.assertFalse(missing["query_definitions"][0]["truth_available"])
        self.assertEqual(missing["query_definitions"][0]["row"][0], -.5)
        self.assertTrue(missing["query_definitions"][-1]["truth_available"])

    def test_nonfinite_annotation_preserved_without_grid_imputation(self):
        selections, labels, ids = fixture()
        unmatched = {"Row.names": "looks-like-a-location", "x": "NA", "y": "NA",
                     "pixel_x": "NA", "pixel_y": "NA", "label": "adipose tissue"}
        labels.append(unmatched)
        geometry = build_geometry("synthetic", selections, labels, ids)
        self.assertEqual(len(geometry["spot_ids"]), 4)
        self.assertEqual(geometry["unmatched_label_rows"][0]["original_row"], unmatched)
        self.assertEqual(geometry["unmatched_label_rows"][0]["source_row"], 6)

    def test_unknown_and_in_situ_do_not_bridge_tumor_connective(self):
        selections, labels, ids = fixture((TUMOR, "cancer in situ", "undetermined", STROMA))
        geometry = build_geometry("synthetic", selections, labels, ids)
        self.assertEqual(len(geometry["edges"]), 0)
        self.assertFalse(geometry["query_definitions"][0]["geometry_available"])
        self.assertFalse(geometry["query_definitions"][0]["truth_available"])
        np.testing.assert_array_equal(geometry["query_rows"], np.zeros((1, 4)))

    def test_duplicate_or_unmatched_ids_fail_instead_of_silent_repair(self):
        selections, labels, ids = fixture()
        with self.assertRaisesRegex(ValueError, "Duplicate finite label"):
            build_geometry("synthetic", selections, labels + [labels[0]], ids)
        with self.assertRaisesRegex(ValueError, "outside registered geometry"):
            build_geometry("synthetic", selections, labels, ids + ["99x99"])
        with self.assertRaisesRegex(ValueError, "lacks finite morphology"):
            build_geometry("synthetic", selections, labels[1:], ids)

    def test_b1_binary_reader_decodes_ids_without_numeric_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "counts.tsv.gz"
            with gzip.open(path, "wb") as stream:
                stream.write(b"\tGENE\n1x1\tthis-is-not-a-number\n2x1\tNaN\n")
            self.assertEqual(_count_ids({"count_ids_metadata": None, "count_file": path}), ["1x1", "2x1"])

    def test_b1_path_uses_original_source_layout(self):
        paths = source_paths(Path("repo"), "B1")
        self.assertTrue(str(paths["he_image"]).endswith(str(Path("data/HER2ST") / PIN / "B1/BT10737_C1_HE.jpg")))
        self.assertTrue(str(paths["labels"]).endswith(str(Path("work/research_20260929/endpoint/her2st_B1_labeled_coordinates.tsv"))))
        self.assertIsNone(paths["count_ids_metadata"])

    def test_live_rna_blind_geometry_frozen_support(self):
        root = Path(__file__).resolve().parents[1]
        if not source_paths(root, "A1")["selection"].exists():
            self.skipTest("Local ignored sources not distributed")
        expected = {
            "A1": (348, 19, 584, 2), "B1": (295, 12, 356, 0),
            "C1": (177, 11, 279, 1), "D1": (309, 33, 412, 3),
            "E1": (587, 5, 831, 0), "F1": (691, 66, 1108, 0),
            "G2": (467, 43, 499, 0), "H1": (613, 0, 816, 0),
        }
        for section in SECTIONS:
            geometry = load_geometry(root, section)
            self.assertEqual((len(geometry["spot_ids"]), len(geometry["boundary_edge_indices"]),
                              len(geometry["within_edge_indices"]), len(geometry["selection_without_count_row"])),
                             expected[section])
            self.assertLess(geometry["mapping_audit"]["adjusted_grid_to_image"]["max_error_pixels"], .008)
            self.assertLess(geometry["mapping_audit"]["annotation_pixels_to_image"]["max_error_pixels"], .008)
            self.assertEqual(len(geometry["unmatched_label_rows"]), {"F1": 1, "G2": 8}.get(section, 0))
            self.assertEqual(geometry["query_definitions"][0]["truth_available"], section != "H1")
            self.assertEqual(geometry["query_definitions"][0]["missing_truth_spot_ids"], [])


if __name__ == "__main__":
    unittest.main()
