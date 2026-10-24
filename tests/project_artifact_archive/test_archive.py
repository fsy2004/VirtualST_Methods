"""Small synthetic-only contracts; all artifacts retained in author work."""
import hashlib
import gzip
import importlib.util
import json
from pathlib import Path
import unittest
import uuid

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('archive', REPO/'tools/project_artifact_archive.py')
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.root = REPO/'work/research_hub_20261016/project_reset_20261024/archive_tool_author'/uuid.uuid4().hex
        (self.root/'closed').mkdir(parents=True)
        (self.root/'protected').mkdir()
        self.rows = []
        for name, raw in [('a', b'duplicate'), ('b', b'duplicate'), ('c', b'unique')]:
            (self.root/'closed'/name).write_bytes(raw)
            self.rows.append(dict(path='closed/'+name, bytes=len(raw), declared_sha256=hashlib.sha256(raw).hexdigest(), bank_manifest='metadata-only'))
        self.plan = dict(schema=archive.PLAN, repo=str(self.root), capsule_id='synthetic',
                         allowed_closed_roots=['closed'], protected_prefixes=['protected'], records=self.rows)

    def prepared(self):
        report = archive.prepare(self.plan, self.root/'catalogue.json')
        return report, archive.read_json(self.root/'catalogue.json')

    def test_duplicate_unique_locate_restore(self):
        report, cat = self.prepared()
        self.assertEqual([x['logical_path'] for x in report['recycle_candidates']], ['closed/b'])
        self.assertEqual(report['recycle_bytes'], 9)
        (self.root/'closed/b').rename(self.root/'retained_simulated_recycle_b')
        self.assertEqual(archive.locate(cat, 'closed/b')[1], self.root/'closed/a')
        self.assertEqual(archive.restore(cat, 'closed/b')['status'], 'RESTORED_FULL_SHA256_VERIFIED')
        self.assertEqual(archive.digest(self.root/'closed/b'), archive.digest(self.root/'closed/a'))

    def test_protected(self):
        self.plan['protected_prefixes'] = ['closed/b']
        with self.assertRaises(ValueError): self.prepared()

    def test_escape(self):
        self.rows[0]['path'] = '../outside'
        with self.assertRaises(ValueError): self.prepared()

    def test_hash_mismatch(self):
        self.rows[0]['declared_sha256'] = '0'*64
        with self.assertRaises(ValueError): self.prepared()

    def test_changed_source_and_no_overwrite(self):
        _, cat = self.prepared()
        (self.root/'closed/b').write_bytes(b'unknown replacement')
        with self.assertRaises(ValueError): archive.verify(cat)
        with self.assertRaises(ValueError): archive.restore(cat, 'closed/b')
        self.assertEqual((self.root/'closed/b').read_bytes(), b'unknown replacement')

    def test_exclusive_catalogue(self):
        self.prepared()
        with self.assertRaises(FileExistsError): self.prepared()

    def test_independent_lookup_and_requested_corruption(self):
        _, cat = self.prepared()
        (self.root/'closed/c').write_bytes(b'corrupt unrelated')
        self.assertEqual(archive.locate(cat, 'closed/b')[1], self.root/'closed/b')
        (self.root/'closed/c').rename(self.root/'retained_missing_c')
        self.assertEqual(archive.locate(cat, 'closed/b')[1], self.root/'closed/b')
        (self.root/'closed/b').write_bytes(b'corrupt requested')
        with self.assertRaises(ValueError): archive.locate(cat, 'closed/b')
        with self.assertRaises(ValueError): archive.verify(cat)

    def test_gzip_roundtrip_and_duplicate_keys(self):
        report = archive.prepare(self.plan, self.root/'catalogue.json.gz')
        cat = archive.read_json(self.root/'catalogue.json.gz')
        self.assertEqual(len(archive.verify(cat)['recycle_candidates']), 1)
        with gzip.open(self.root/'catalogue.json.gz', 'rb') as stream:
            raw = stream.read()
        self.assertEqual(report['catalogue_json']['uncompressed_sha256'], hashlib.sha256(raw).hexdigest())
        with gzip.open(self.root/'duplicate.json.gz', 'wb') as stream:
            stream.write(b'{"x":1,"x":2}')
        with self.assertRaises(ValueError): archive.read_json(self.root/'duplicate.json.gz')

    def test_json_cap(self):
        with gzip.open(self.root/'cap.json.gz', 'wb') as stream:
            stream.write(b' ' * 33)
        old = archive.JSON_CAP
        try:
            archive.JSON_CAP = 32
            with self.assertRaises(ValueError): archive.read_json(self.root/'cap.json.gz')
        finally:
            archive.JSON_CAP = old


if __name__ == '__main__':
    unittest.main(verbosity=2)
