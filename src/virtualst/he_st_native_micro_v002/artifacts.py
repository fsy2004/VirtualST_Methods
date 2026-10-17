"""Explicit v002 model admission; frozen prediction/truth numerics remain unchanged."""
from pathlib import Path

from virtualst.he_st_native_execution_v001.artifacts import ArtifactStore as FrozenStore, VALID_STATES as FROZEN_STATES
from virtualst.he_st_native_execution_v001.contracts import ExecutionError
from . import ARM_IDS, FIT_CASES

VALID_STATES = FROZEN_STATES | {'PRECISION_LIMITED'}
LIMITED_STATES = VALID_STATES - {'PASS', 'CONVERGED'}


class ArtifactStore(FrozenStore):
    def model(self, arm, result):
        if (arm not in ARM_IDS or result.get('status') not in VALID_STATES
                or result.get('state_valid') is not True):
            raise ExecutionError('FIT_STATE_INVALID')
        directory = Path(result['artifact_dir'])
        if {path.name for path in directory.iterdir()} != {'metadata.json', 'state.npz', 'training_provenance.json'}:
            raise ExecutionError('PROVENANCE_FILE_SET')
        files = []
        for path in sorted(directory.iterdir()):
            if path.is_symlink() or not path.is_file():
                raise ExecutionError('ARTIFACT_INVALID')
            files.append(self.pin(path))
        value = self._ancestry('model', arm)
        value.update(fitting_case_ids=list(FIT_CASES), status=result['status'], state_valid=True,
            optimization_limited=result['status'] in LIMITED_STATES,
            artifact_files=files, details=result.get('details', {}))
        return self.json('models/'+arm+'/manifest.json', value, 'model', arm_id=arm)

    def verify_ref(self, ref):
        if ref.get('kind') != 'model':
            return super().verify_ref(ref)
        if ref.get('card_id') != self.card['card_id']:
            raise ExecutionError('ARTIFACT_INVALID')
        value = self.read_json(ref)
        arm = ref.get('arm_id')
        if any(value.get(key) != wanted for key, wanted in self._ancestry('model', arm).items()):
            raise ExecutionError('ARTIFACT_INVALID')
        if (arm not in ARM_IDS or value.get('fitting_case_ids') != list(FIT_CASES)
                or value.get('status') not in VALID_STATES or value.get('state_valid') is not True
                or value.get('optimization_limited') is not (value['status'] in LIMITED_STATES)):
            raise ExecutionError('ARTIFACT_INVALID')
        files = value.get('artifact_files', [])
        if len(files) != 3 or {Path(pin['path']).name for pin in files} != {
                'metadata.json', 'state.npz', 'training_provenance.json'}:
            raise ExecutionError('PROVENANCE_FILE_SET')
        for pin in files:
            self.verify_pin(pin)
        return value
