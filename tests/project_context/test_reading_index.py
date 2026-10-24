"""Tiny retained fixtures; no full literature rebuild and no cleanup."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import uuid

REPO=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('reading_index',REPO/'tools/build_reading_index.py')
tool=importlib.util.module_from_spec(spec); spec.loader.exec_module(tool)


class ReadingIndexTests(unittest.TestCase):
    def setUp(self):
        self.root=REPO/'work/research_hub_20261016/project_reset_20261024/archive_tool_author'/('reading_'+uuid.uuid4().hex)
        (self.root/'knowledge').mkdir(parents=True)
        (self.root/'literature/refresh_20260929').mkdir(parents=True)
        (self.root/'knowledge/project.json').write_text('{}')
        (self.root/'literature/studies.jsonl').write_text('{"title":"A real title","read_depth":"selected"}\n')
        (self.root/'literature/refresh_20260929/master_2026_sources_v002.jsonl').write_text('')
        self.manual={'id':'MANUAL_READING','depth':'unchanged','notes':{'source':'original'}}
        self.index=self.root/'knowledge/reading_index.jsonl'
        self.summary=self.root/'knowledge/reading_index_summary.json'
        self.index.write_text(json.dumps(self.manual)+'\n')
        self.summary.write_text('{"date":"2026-10-24"}\n')
    def run_tool(self,*args):
        with patch.object(tool,'ROOT',self.root), patch.object(sys,'argv',['build_reading_index',*args]), contextlib.redirect_stdout(io.StringIO()):
            tool.main()
    def test_missing_project_date_preserves_manual_and_summary_date(self):
        curated={'id':'CURATED_ORIGINAL','title_variants':['A real title'],
                 'source_observations':[{'path':'original.md','read_depth':'selected Methods'}],
                 'manual_note':'retain exact identity and fields'}
        with self.index.open('a') as stream: stream.write(json.dumps(curated)+'\n')
        self.run_tool()
        records=[json.loads(line) for line in self.index.read_text().splitlines()]
        self.assertIn(self.manual,records)
        self.assertIn(curated,records)
        summary=json.loads(self.summary.read_text())
        self.assertEqual(summary['date'],'2026-10-24')
        self.assertEqual(summary['manual_records_preserved'],2)
        self.assertEqual(summary['preserved_curated_title_rows'],1)
        self.assertEqual(summary['preserved_provenance_or_other_rows'],1)
        self.assertEqual(summary['regenerated_title_rows'],1)
        self.assertEqual(summary['total_index_rows'],3)
        self.run_tool('--date','2026-10-25')
        self.assertEqual(json.loads(self.summary.read_text())['date'],'2026-10-25')
        self.assertEqual(sum(json.loads(line)==self.manual for line in self.index.read_text().splitlines()),1)
    def test_malformed_existing_index_fails_before_overwrite(self):
        for malformed in ('{broken\n','[]\n'):
            self.index.write_text(malformed)
            before=self.index.read_bytes(),self.summary.read_bytes()
            with self.assertRaises(ValueError): self.run_tool()
            self.assertEqual((self.index.read_bytes(),self.summary.read_bytes()),before)


if __name__=='__main__': unittest.main()
