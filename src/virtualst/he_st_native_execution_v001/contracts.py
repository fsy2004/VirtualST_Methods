"""Small standard-library execution/artifact contract; no numerical imports."""
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time

FIT_CASES = ('A1', 'B1', 'C1', 'D1')
SCORE_CASES = ('E1', 'F1', 'G2', 'H1')
CASES = FIT_CASES + SCORE_CASES
ARM_IDS = ('frozen_pooled_mil', 'frozen_token_mil', 'adapted_token_mil',
           'adapted_profile_bp', 'adapted_profile_observed')
CANDIDATE_ARM, PRIMARY_ARM = ARM_IDS[-1], ARM_IDS[1]
OPTIMIZATION_LIMITED_STATES = frozenset(('TIME_LIMIT', 'MAX_OUTER', 'MAX_STEPS', 'WORK_LIMIT',
    'MAX_HEAD', 'MAX_CG', 'PROFILE_ROOT_LIMIT', 'STALLED_LINE_SEARCH', 'IMAGE_GRADIENT_ZERO'))
VALID_MODEL_STATES = frozenset(('PASS', 'CONVERGED')) | OPTIMIZATION_LIMITED_STATES


class ExecutionError(RuntimeError):
    def __init__(self, status, detail=''):
        self.status = status
        super().__init__(status + (': ' + detail if detail else ''))


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def json_write(path, value, *, exclusive=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode()
    if exclusive:
        with path.open('xb') as stream:
            stream.write(raw)
    else:
        temporary = path.with_suffix(path.suffix + '.tmp')
        with temporary.open('wb') as stream:
            stream.write(raw)
        os.replace(temporary, path)
    return path


def file_pin(path):
    """For source/artifact files or AFTER input authorization, never preparation payloads."""
    path = Path(path)
    digest_ = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest_.update(block); size += len(block)
    return {'path': str(path.resolve()), 'bytes': size, 'sha256': digest_.hexdigest()}


@dataclass
class Ledger:
    counts: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    def add(self, key, amount=1):
        self.counts[key] = self.counts.get(key, 0) + amount

    def event(self, stage, **fields):
        self.events.append({'stage': stage, 'elapsed_seconds': time.monotonic() - self.started, **fields})

    def report(self):
        return {'counts': dict(self.counts), 'events': list(self.events),
                'elapsed_seconds': time.monotonic() - self.started}


class ObservationGate:
    """One held observation per case, issued only after all artifacts verify."""
    def __init__(self, card_id, allowed_cases, seal_identity):
        self.card_id, self.allowed_cases = card_id, tuple(allowed_cases)
        self.seal_identity, self.opened = seal_identity, set()

    def consume(self, card_id, case_id):
        if card_id != self.card_id or case_id not in self.allowed_cases or case_id in self.opened:
            raise ExecutionError('HELD_OBSERVATION_ORDER', 'Wrong card/case or repeated held intake')
        self.opened.add(case_id)  # failed decoding still consumes the single attempt


def observation_gate(card_id, models, predictions, *, verify_ref):
    """Validate five models and twenty H-only predictions BEFORE issuing a gate.

    Artifact verification, including their config/source/panel/support ancestry,
    is the caller's explicit callback. No held RNA is opened here.
    """
    if set(models) != set(ARM_IDS) or set(predictions) != set(SCORE_CASES):
        raise ExecutionError('INCOMPLETE_SEAL', 'Five fits and every scoring case required')
    refs = []
    for arm in ARM_IDS:
        if models[arm].get('kind') != 'model' or models[arm].get('arm_id') != arm or models[arm].get('card_id') != card_id:
            raise ExecutionError('INCOMPLETE_SEAL', 'Model reference key/identity mismatch')
        verify_ref(models[arm]); refs.append(models[arm])
    for case in SCORE_CASES:
        if set(predictions[case]) != set(ARM_IDS):
            raise ExecutionError('INCOMPLETE_SEAL', 'Twenty predictions required')
        for arm in ARM_IDS:
            ref = predictions[case][arm]
            if (ref.get('kind') != 'prediction' or ref.get('case_id') != case
                    or ref.get('arm_id') != arm or ref.get('card_id') != card_id):
                raise ExecutionError('INCOMPLETE_SEAL', 'Prediction reference key/identity mismatch')
            verify_ref(predictions[case][arm]); refs.append(predictions[case][arm])
    return ObservationGate(card_id, SCORE_CASES, digest(refs))
