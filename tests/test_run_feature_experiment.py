"""One bounded artificial disk run exercises persistence and failure boundaries."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.run_feature_experiment import run, restore_n1
from test_feature_io import disk_fixture


class RunnerTests(unittest.TestCase):
    def test_disk_fit_restore_overwrite_and_snapshot_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);mp,m=disk_fixture(root)
            config=dict(schema='virtualst.feature_run.v1',status='frozen',evidence_kind='artificial_behavior',
                manifest=mp.name,manifest_sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),artifact_id='model',
                max_run_wall_seconds=20.,fit=dict(modes=['conditional','poisson'],max_steps=1,
                max_wall_seconds=10.,max_total_wall_seconds=15.,seed=17,rank=2,hidden_dim=3,device='cpu'))
            cp=root/'config.json';cp.write_text(json.dumps(config),encoding='utf-8')
            result=run(cp,root/'run')
            self.assertEqual(result['result']['status'],'completed')
            self.assertEqual(restore_n1(root/'run','poisson').mode,'poisson')
            with self.assertRaises(FileExistsError):run(cp,root/'run')
            snapshot=root/'run'/'manifest_snapshot.json'
            snapshot.write_text(snapshot.read_text(encoding='utf-8')+' ',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'snapshot'):restore_n1(root/'run','poisson')
            config['fit']['modes']=['invalid'];cp.write_text(json.dumps(config),encoding='utf-8')
            with self.assertRaises(ValueError):run(cp,root/'failed_run')
            status=json.loads((root/'failed_run'/'status.json').read_text(encoding='utf-8'))
            self.assertEqual(status['status'],'failed');self.assertIn('source_sha256',status)
            config['status']='draft';cp.write_text(json.dumps(config),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'frozen'):run(cp,root/'draft_attempt')
            self.assertFalse((root/'draft_attempt').exists())


if __name__=='__main__':unittest.main()
