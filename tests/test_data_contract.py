"""Adversarial input contracts, not tests of biological validity."""
import gzip
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_data_contract import audit_counts, audit_positions, match_spots, verify_file


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def counts(self, text):
        path = self.root / "counts.tsv.gz"
        with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
            f.write(text)
        return path

    def test_count_summary_preserves_zero_library_and_identity(self):
        r = audit_counts(self.counts("\tG1\tG2\n1x1\t0\t2\n2x1\t0\t0\n"))
        self.assertEqual(r["spot_ids"], ["1x1", "2x1"])
        self.assertEqual(r["zero_library_spot_ids"], ["2x1"])
        self.assertEqual(r["all_zero_gene_ids"], ["G1"])
        self.assertEqual(r["total_counts"], 2)

    def test_rejects_duplicate_gene_headers_before_parser_can_rename(self):
        with self.assertRaisesRegex(ValueError, "Duplicate gene"):
            audit_counts(self.counts("\tG1\tG1\n1x1\t1\t2\n"))

    def test_rejects_duplicate_spot_ids(self):
        with self.assertRaisesRegex(ValueError, "Duplicate spot"):
            audit_counts(self.counts("\tG1\n1x1\t1\n1x1\t2\n"))

    def test_rejects_noncount_values(self):
        for value in ("NaN", "inf", "-1", "0.5", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit_counts(self.counts("\tG1\n1x1\t" + value + "\n"))

    def test_rejects_ragged_rows(self):
        with self.assertRaisesRegex(ValueError, "width"):
            audit_counts(self.counts("\tG1\tG2\n1x1\t1\n"))

    def test_large_integer_is_not_silently_rounded(self):
        r = audit_counts(self.counts("\tG1\n1x1\t9007199254740993\n"))
        self.assertEqual(r["total_counts"], 9007199254740993)

    def test_duplicate_pixels_do_not_pass_as_unique_geometry(self):
        p = self.root / "positions.tsv"
        p.write_text("x\ty\tpixel_x\tpixel_y\n1\t2\t5\t6\n2\t2\t5\t6\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate pixel"):
            audit_positions(p, width=10, height=10)

    def test_rounding_collision_fails_and_missing_ids_are_reported(self):
        with self.assertRaisesRegex(ValueError, "duplicate spot"):
            match_spots(["1x2"], [{"x": 1.1, "y": 2}, {"x": 1.2, "y": 2}], rule="round_half_even_grid_xy")
        r = match_spots(["1x2", "3x3"], [{"x": 1.1, "y": 2}, {"x": 2, "y": 2}], rule="round_half_even_grid_xy")
        self.assertEqual(r["counts_without_selected_position"], ["3x3"])
        self.assertEqual(r["selected_position_without_counts"], ["2x2"])
        self.assertFalse(r["all_selected_spots_have_counts"])

    def test_positions_do_not_invent_count_id_by_rounding(self):
        p = self.root / "positions.tsv"
        p.write_text("x\ty\tpixel_x\tpixel_y\n1.1\t2\t5\t6\n", encoding="utf-8")
        r = audit_positions(p, width=10, height=10)
        self.assertEqual(r["rows"], 1)
        self.assertEqual(r["count_id_mapping_status"], "not_inferred")
        self.assertNotIn("spot_ids", r)

    def test_out_of_bounds_coordinates_fail(self):
        p = self.root / "positions.tsv"
        for x in (-1, 10, "NaN"):
            p.write_text(f"x\ty\tpixel_x\tpixel_y\n1\t2\t{x}\t6\n", encoding="utf-8")
            with self.subTest(x=x), self.assertRaises(ValueError):
                audit_positions(p, width=10, height=10)

    def test_git_blob_is_not_raw_sha1_and_mismatch_fails(self):
        p = self.root / "data.txt"; p.write_bytes(b"abc")
        blob = hashlib.sha1(b"blob 3\0abc").hexdigest()
        r = verify_file(p, expected_bytes=3, expected_git_blob=blob)
        self.assertEqual(r["sha256"], hashlib.sha256(b"abc").hexdigest())
        with self.assertRaisesRegex(ValueError, "blob"):
            verify_file(p, expected_bytes=3, expected_git_blob=hashlib.sha1(b"abc").hexdigest())
        with self.assertRaisesRegex(ValueError, "size"):
            verify_file(p, expected_bytes=4, expected_git_blob=blob)


if __name__ == "__main__":
    unittest.main()
