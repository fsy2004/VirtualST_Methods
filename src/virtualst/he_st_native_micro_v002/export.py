"""Verified new training provenance around an explicit frozen-v001 deployment view."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from virtualst.he_st_native_execution_v001.contracts import ExecutionError, digest, json_write
from . import METHOD_ID, POLICY_ID, PROVENANCE_SCHEMA


def file_pin(path):
    path = Path(path)
    raw = path.read_bytes()
    return dict(path=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def effective_sources(card):
    from .card import effective_source_pins
    return effective_source_pins(card)


class _DeploymentEncoder:
    """A serialization view, explicitly naming the frozen future deployment engine."""
    def __init__(self, encoder, ledger):
        self._encoder, self._ledger = encoder, ledger
    def __getattr__(self, name):
        return getattr(self._encoder, name)
    def _source_identity(self, ledger=None):
        from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
        return WindowEncoder._source_identity(self._encoder, ledger)
    def _prefix_identity(self, ledger=None):
        from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
        if not self._encoder.is_valid:
            raise ExecutionError('INVALIDATED_LIVE_BASE')
        # Explicit extra export audit, charged rather than silently memoized.
        return WindowEncoder._prefix_identity(self._encoder, ledger or self._ledger)
    def architecture(self):
        from virtualst.he_st_native_learner_v001.encoder import WindowEncoder
        return WindowEncoder.architecture(self)


class _DeploymentView:
    def __init__(self, learner, ledger):
        self._learner = learner
        self.encoder = _DeploymentEncoder(learner.encoder, ledger)
    def __getattr__(self, name):
        return getattr(self._learner, name)
    def architecture(self):
        from virtualst.he_st_native_learner_v001.model import NativeLearner
        return NativeLearner.architecture(self)
    def selected_state_dict(self):
        return self._learner.selected_state_dict()


def bound_commit(commit, permit, arm_id):
    value = {key: deepcopy(item) for key, item in commit.items() if key != 'commit_id'}
    value.update(card_id=permit.card_id, arm_id=arm_id, source_digest=permit.card['source_digest'], status='VERIFIED')
    value['commit_id'] = digest(value)
    return value


def write_provenance(directory, permit, arm_id, commit, execution):
    directory = Path(directory)
    value = dict(schema=PROVENANCE_SCHEMA, training_method_id=METHOD_ID,
        card_id=permit.card_id, arm_id=arm_id, source_digest=permit.card['source_digest'],
        policy_id=POLICY_ID, policy_pin=deepcopy(permit.card['policy_pin']),
        config_pin=deepcopy(permit.card['config_pin']), effective_source_pins=effective_sources(permit.card),
        last_verified=deepcopy(commit), execution=deepcopy(execution),
        files=dict(metadata=file_pin(directory/'metadata.json'), state=file_pin(directory/'state.npz')),
        deployment_engine='virtualst.he_st_native_learner_v001')
    value['effective_source_digest'] = digest(value['effective_source_pins'])
    json_write(directory/'training_provenance.json', value)
    return value


def finalize_provenance(directory, execution):
    """Metadata-only terminal status; selected bytes/verified commit never change."""
    path = Path(directory)/'training_provenance.json'
    value = json.loads(path.read_text())
    value['execution'] = deepcopy(execution)
    json_write(path, value, exclusive=False)
    return value


def verify_provenance(directory, permit, arm_id):
    """Validate NEW training lineage and selected digest before a base factory."""
    from .transactions import selected_arrays_digest
    from virtualst.he_st_native_learner_v001 import persistence
    directory = Path(directory)
    if directory.is_symlink() or {path.name for path in directory.iterdir()} != {
            'metadata.json', 'state.npz', 'training_provenance.json'}:
        raise ExecutionError('PROVENANCE_FILE_SET')
    limit = permit.card['limits']['max_json_bytes']
    path = directory/'training_provenance.json'
    if path.stat().st_size > limit:
        raise ExecutionError('PROVENANCE_SIZE')
    value = json.loads(path.read_text())
    keys = {'schema', 'training_method_id', 'card_id', 'arm_id', 'source_digest', 'policy_id',
        'policy_pin', 'config_pin', 'effective_source_pins', 'effective_source_digest',
        'last_verified', 'execution', 'files', 'deployment_engine'}
    if (set(value) != keys or value['schema'] != PROVENANCE_SCHEMA or value['training_method_id'] != METHOD_ID
            or value['policy_id'] != POLICY_ID or value['card_id'] != permit.card_id or value['arm_id'] != arm_id
            or value['source_digest'] != permit.card['source_digest']
            or value['policy_pin'] != permit.card['policy_pin'] or value['config_pin'] != permit.card['config_pin']
            or value['effective_source_pins'] != effective_sources(permit.card)
            or value['effective_source_digest'] != digest(value['effective_source_pins'])
            or value['deployment_engine'] != 'virtualst.he_st_native_learner_v001'):
        raise ExecutionError('PROVENANCE_BINDING')
    for key, name in (('metadata', 'metadata.json'), ('state', 'state.npz')):
        if value['files'].get(key) != file_pin(directory/name):
            raise ExecutionError('PROVENANCE_FILE_PIN')
    commit = value['last_verified']
    if (commit.get('commit_id') != digest({key: item for key, item in commit.items() if key != 'commit_id'})
            or commit.get('verified') is not True or commit.get('status') != 'VERIFIED'
            or any(commit.get(key) != value[key] for key in ('card_id', 'arm_id', 'source_digest'))):
        raise ExecutionError('PROVENANCE_COMMIT')
    fence = commit['fence']
    if (fence.get('fence_id') != digest({key: item for key, item in fence.items() if key != 'fence_id'})
            or fence.get('verified') is not True):
        raise ExecutionError('PROVENANCE_FENCE')
    metadata = persistence._read_json(directory/'metadata.json')
    if (metadata['fit_ancestry'].get('method_id') != METHOD_ID
            or metadata['fit_ancestry'].get('config_sha256') != permit.card_id
            or metadata['frozen_base_sha256'] != fence['frozen_prefix_sha256']):
        raise ExecutionError('PROVENANCE_METADATA')
    arrays = persistence._read_archive(directory/'state.npz', metadata['archive'])
    if selected_arrays_digest(arrays) != commit['selected_state_sha256']:
        raise ExecutionError('PROVENANCE_SELECTED_STATE')
    return value


def load_verified(directory, permit, arm_id, view_directory, *, backbone_factory, device, ledger,
                  expected_base_reference):
    """Keep selected3file provenance intact; old reader receives a checked2file view."""
    import shutil
    from virtualst.he_st_native_learner_v001.persistence import load_h_only
    verify_provenance(directory, permit, arm_id)
    view = Path(view_directory)
    view.mkdir(parents=True, exist_ok=False)
    for name in ('metadata.json', 'state.npz'):
        source, target = Path(directory)/name, view/name
        shutil.copyfile(source, target)
        if file_pin(target) != file_pin(source):
            raise ExecutionError('DEPLOYMENT_VIEW_PIN')
        ledger['deployment_view_copy_bytes'] = ledger.get('deployment_view_copy_bytes', 0)+target.stat().st_size
    return load_h_only(view, backbone_factory=backbone_factory, device=device,
        expected_base_reference=expected_base_reference,
        expected_gene_ids=permit.card['panel']['gene_ids'], ledger=ledger)


def save_verified(learner, directory, permit, arm_id, commit, execution, *, budget, ledger):
    from virtualst.he_st_native_learner_v001.persistence import save_h_only
    from .transactions import selected_state_digest
    permit.require('fit_predict_score')
    budget.check()
    if (not learner.encoder.is_valid or commit.get('verified') is not True
            or commit['selected_state_sha256'] != selected_state_digest(learner)):
        raise ExecutionError('UNVERIFIED_EXPORT')
    proof = bound_commit(commit, permit, arm_id)
    sources = effective_sources(permit.card)
    metadata = save_h_only(_DeploymentView(learner, ledger), directory, fit_ancestry=dict(
        fit_id=arm_id, run_id=permit.card_id, method_id=METHOD_ID,
        evidence_kind=('adaptive_engineering_verified_commit' if permit.mode == 'actual'
            else 'constructed_verified_commit_zero_scientific_fit'), config_sha256=permit.card_id,
        source_ids=[permit.case(case)['source_key'] for case in ('A1', 'B1', 'C1', 'D1')],
        seed=permit.card['proposal']['model_proposal']['seed'], source_pins=sources,
        config_refs=[permit.card['policy_pin'], permit.card['config_pin']]))
    budget.check()
    saved = json.loads(Path(metadata).read_text())
    if saved['frozen_base_sha256'] != proof['fence']['frozen_prefix_sha256']:
        learner.encoder.invalidate('EXPORT_PREFIX_MISMATCH')
        raise ExecutionError('EXPORT_PREFIX_MISMATCH')
    provenance = write_provenance(directory, permit, arm_id, proof, execution)
    budget.check()
    return dict(artifact_dir=Path(directory), metadata=Path(metadata), commit=proof, provenance=provenance)
