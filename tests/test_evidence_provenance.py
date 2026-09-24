"""Historical execution claims remain bound to original bytes after editorial rewriting."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.evidence_provenance import (ARCHIVE_MANIFEST, resolve_historical_source,
                                     verify_recorded_file, verify_english_rewrite_sources)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = b"Original executed protocol\r\n"
        self.digest = hashlib.sha256(self.original).hexdigest()
        self.path = "experiments/protocol.md"
        self.live = self.root / self.path
        self.live.parent.mkdir()
        self.live.write_bytes(b"English editorial reconstruction\n")
        self.snapshot = self.root / "archive/20260924_pre_english" / self.path
        self.snapshot.parent.mkdir(parents=True)
        self.snapshot.write_bytes(self.original)
        self.record = {"path": self.path, "original_snapshot": self.snapshot.relative_to(self.root).as_posix(),
                       "original_sha256": self.digest, "bytes": len(self.original)}
        (self.root / ARCHIVE_MANIFEST).write_text(json.dumps({"files": [self.record]}), encoding="utf-8")

    def test_receipt_resolves_original_and_never_relabels_rewrite_as_executed(self):
        self.assertEqual(resolve_historical_source(self.root, self.path, self.digest), self.snapshot)
        self.assertEqual(verify_english_rewrite_sources(self.root), 1)
        self.live.write_bytes(self.original)
        self.assertEqual(resolve_historical_source(self.root, self.path, self.digest), self.live)

    def test_missing_registration_or_modified_archive_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_historical_source(self.root, self.path, "0" * 64)
        self.snapshot.write_bytes(self.original.replace(b"\r\n", b"\n"))
        with self.assertRaises(ValueError):
            resolve_historical_source(self.root, self.path, self.digest)
        with self.assertRaises(ValueError):
            verify_english_rewrite_sources(self.root)

    def test_active_prompt_remains_independently_hash_bound(self):
        raw = self.live.read_bytes()
        record = {"file": self.path, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                  "characters": len(raw.decode())}
        verify_recorded_file(self.root, record)
        self.live.write_bytes(raw + b"unrecorded edit")
        with self.assertRaises(ValueError):
            verify_recorded_file(self.root, record)

    def test_archive_path_cannot_escape_project(self):
        self.record["original_snapshot"] = "../outside.md"
        (self.root / ARCHIVE_MANIFEST).write_text(json.dumps({"files": [self.record]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            resolve_historical_source(self.root, self.path, self.digest)


if __name__ == "__main__":
    unittest.main()
