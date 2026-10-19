"""Actual invented public learning/export/reload workflow, separate from efficacy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch
from response_fixture import make_cases,make_slide,config,BASE_REFERENCE,backbone_factory
from virtualst.native_response_v001.contracts import ResponseFitConfig
from virtualst.native_response_v001.training import fit_response
from virtualst.native_response_v001.persistence import save_h_only,load_h_only,preflight_h_only

class ResponseIntegrationTests(unittest.TestCase):
    def test_actual_RGB_Bfit_Cmix_export_newH_fresh_process_and_forbidden_target_absence(self):
        cases=make_cases();recipe=ResponseFitConfig(warmup_steps=1,initializer_steps=1,joint_steps=1,seconds=240.)
        fit=fit_response(cases[:2],cases[2:],backbone_factory=backbone_factory,
            base_reference=BASE_REFERENCE,config=config(),fit_config=recipe,panel_size=4)
        self.assertIsNotNone(fit.model,fit.report)
        new=make_slide('held_image_only','unseen_patient',offset=.91)
        wanted=fit.model.predict_mean(new)
        with tempfile.TemporaryDirectory(prefix='native_response_public_') as temp:
            directory=Path(temp)/'model';save_h_only(fit.model,directory)
            preflight_h_only(directory)
            loaded=load_h_only(directory,backbone_factory=backbone_factory,device='cpu')
            restored=loaded[0] if isinstance(loaded,tuple) else loaded
            self.assertTrue(torch.equal(wanted,restored.predict_mean(new)))
            script="""from pathlib import Path
import json,torch
from response_fixture import make_slide,backbone_factory
from virtualst.native_response_v001.persistence import load_h_only
torch.set_num_threads(1)
value=load_h_only(Path(DIRECTORY),backbone_factory=backbone_factory,device='cpu')
model=value[0] if isinstance(value,tuple) else value
prediction=model.predict_mean(make_slide('held_image_only','unseen_patient',offset=.91))
Path(OUTPUT).write_text(json.dumps(prediction.tolist()))
""".replace('DIRECTORY',repr(str(directory))).replace('OUTPUT',repr(str(Path(temp)/'prediction.json')))
            env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['OMP_NUM_THREADS']='1';env['MKL_NUM_THREADS']='1'
            completed=subprocess.run([sys.executable,'-B','-c',script],env=env,capture_output=True,timeout=90)
            self.assertEqual(completed.returncode,0,completed.stderr.decode(errors='replace'))
            actual=torch.tensor(json.loads((Path(temp)/'prediction.json').read_text()),dtype=torch.float64)
            self.assertTrue(torch.equal(actual,wanted))
            text=(directory/'metadata.json').read_text()
            for forbidden in ('teacher_targets','raw_counts','optimizer_state','C_targets'):
                self.assertNotIn('"'+forbidden+'"',text)
