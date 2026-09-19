"""Hash-bound NPZ adapter. Labels are separate files and never opened at inference.

This checks declared provenance, not the biological truth of that provenance.
It performs no image encoding, fitted preprocessing, download, or pickle loading.
"""
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np
import torch

from .method_contract import audit_contract
from .method_training import FeatureSection, _feature_support, _ids


def _hash(value, label):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError(f'{label} must be lowercase SHA256')
    return value


def _positive_int(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f'{label} must be a positive integer')
    return value


def canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class FeatureStore:
    """One frozen manifest and a bounded external data root, with an access receipt."""
    def __init__(self, manifest_path):
        path = Path(manifest_path).resolve(strict=True)
        if path.stat().st_size > 4 * 1024**2:
            raise ValueError('manifest exceeds 4 MiB')
        raw = path.read_bytes()
        self.manifest_sha256 = sha256(raw).hexdigest()
        self.manifest = json.loads(raw)
        self._manifest_signature = canonical_hash(self.manifest)
        m = self.manifest
        if m.get('schema') != 'virtualst.features.v1':
            raise ValueError('unsupported feature manifest schema')
        if m.get('status') != 'frozen':
            raise ValueError('only an explicitly frozen manifest can load arrays')
        if m.get('evidence_kind') not in ('artificial_behavior', 'real_development'):
            raise ValueError('explicit evidence kind required; confirmation unsupported here')
        root = Path(m['data_root'])
        self.root = (path.parent / root).resolve(strict=True) if not root.is_absolute() else root.resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError('data_root must be a directory')
        self.limit = _positive_int(m['max_archive_bytes'], 'max_archive_bytes')
        self.total_limit = _positive_int(m['max_total_bytes'], 'max_total_bytes')
        self.used_bytes = 0
        self.access_log = []
        p = m['provenance']
        for field in ('source_version', 'identity_audit', 'encoder_version',
                      'license_evidence', 'physical_scale_evidence', 'preprocessing_evidence'):
            _ids([p.get(field)], field)
        _hash(p['encoder_sha256'], 'encoder_sha256')
        if p.get('pretraining_overlap') not in ('confirmed_no_overlap', 'confirmed_overlap', 'unknown'):
            raise ValueError('pretraining_overlap must preserve unknown')
        if p.get('feature_inputs') != ['H&E', 'image_geometry']:
            raise ValueError('feature inputs must declare only H&E and image_geometry')
        if m['evidence_kind'] == 'real_development':
            if p.get('license_verified') is not True or p.get('physical_scale_verified') is not True:
                raise ValueError('real inputs require verified license and physical scale evidence')

    def check_frozen(self):
        if canonical_hash(self.manifest) != self._manifest_signature:
            raise ValueError('loaded manifest changed after its source hash was frozen')

    def archive(self, descriptor, required, optional=()):
        """Checks bytes and ZIP member sizes before NumPy allocation; no extraction."""
        self.check_frozen()
        relative = Path(descriptor['path'])
        if relative.is_absolute() or relative.drive or '..' in relative.parts:
            raise ValueError('archive path must be relative within data_root')
        target = (self.root / relative).resolve(strict=True)
        if not target.is_relative_to(self.root):
            raise ValueError('archive path escapes data_root')
        size = _positive_int(descriptor['bytes'], 'archive bytes')
        expected = _hash(descriptor['sha256'], 'archive sha256')
        if size > self.limit or target.stat().st_size != size:
            raise ValueError('archive size mismatch or budget exceeded')
        if self.used_bytes + size > self.total_limit:
            raise ValueError('cumulative archive budget exceeded')
        raw = target.read_bytes()
        self.used_bytes += len(raw)
        self.access_log.append({'path': relative.as_posix(), 'bytes': len(raw), 'sha256': sha256(raw).hexdigest()})
        if len(raw) != size or sha256(raw).hexdigest() != expected:
            raise ValueError('archive SHA256 mismatch')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = z.namelist()
            if len(names) != len(set(names)):
                raise ValueError('duplicate archive members')
            allowed = set(required) | set(optional)
            if any(n not in {k + '.npy' for k in allowed} for n in names):
                raise ValueError('unexpected archive key; labels cannot be in feature files')
            if not {k + '.npy' for k in required}.issubset(names):
                raise ValueError('required archive keys missing')
            unpacked = sum(x.file_size for x in z.infolist())
            if unpacked > self.limit or self.used_bytes + unpacked > self.total_limit:
                raise ValueError('uncompressed archive budget exceeded')
            self.used_bytes += unpacked
            for member in z.infolist():
                with z.open(member) as handle:
                    version = np.lib.format.read_magic(handle)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(handle)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(handle)
                    else:
                        raise ValueError('unsupported array header version')
                    if dtype.hasobject or dtype.kind in 'OVc' or any(type(n) is not int or n < 0 for n in shape):
                        raise ValueError('unsupported array header dtype/shape')
                    expected_bytes = math.prod(shape) * dtype.itemsize
                    if expected_bytes > self.limit or expected_bytes != member.file_size - handle.tell():
                        raise ValueError('array header size exceeds budget or payload')
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            result = {k: arrays[k] for k in arrays.files}
        for key, value in result.items():
            if value.dtype.kind in 'OVc':
                raise ValueError(f'unsupported array dtype: {key}')
        return result


def _array_ids(array, label, *, allow_empty=False):
    if array.ndim != 1 or array.dtype.kind != 'U':
        raise ValueError(f'{label} must be a one-dimensional Unicode ID array')
    if allow_empty and not array.size:
        return ()
    return _ids(array.tolist(), label)


def _numbers(array):
    if array.ndim != 1 or array.dtype.kind not in 'fi' or not np.isfinite(array).all():
        raise ValueError('finite real numeric vector required')
    return tuple(array.tolist())


def _tensor(array):
    if array.dtype.kind not in 'fi':
        raise ValueError('numeric arrays must be signed integer or floating')
    return torch.from_numpy(array.copy())


def _n1_index(store):
    store.check_frozen()
    m = store.manifest
    if m.get('task') != 'N1':
        raise ValueError('N1 manifest required')
    contract = m['contract']
    audit_contract(contract)
    rows = {r['record_id']: r for r in contract['records']}
    entries = m['sections']
    if not isinstance(entries, list) or len(entries) != len({r['record_id'] for r in entries}):
        raise ValueError('section entries must be unique')
    if set(rows) != {e['record_id'] for e in entries}:
        raise ValueError('section entries differ from contract')
    return contract, rows, {e['record_id']: e for e in entries}


def load_n1_inference(store, record_id):
    """Does not access, resolve, stat or hash the labels descriptor/path."""
    _, rows, entries = _n1_index(store)
    row, entry = rows[record_id], entries[record_id]
    a = store.archive(entry['features'], ('features', 'context', 'spot_ids', 'gene_ids', 'spot_edges', 'gene_edges'))
    spots, genes = _array_ids(a['spot_ids'], 'spot_ids'), _array_ids(a['gene_ids'], 'gene_ids')
    tensors = {k: _tensor(a[k]) for k in ('features', 'context', 'spot_edges', 'gene_edges')}
    _feature_support(tensors['features'], tensors['context'], row, spots, genes,
                     tensors['spot_edges'], tensors['gene_edges'])
    return dict(record=row, spot_ids=spots, gene_ids=genes, **tensors)


def load_n1_training(store, artifact_id):
    contract, rows, entries = _n1_index(store)
    nodes = {a['artifact_id']: a for a in contract['artifacts']}
    node = nodes[artifact_id]
    if node['kind'] != 'train_fit' or artifact_id != contract['prediction_artifact']:
        raise ValueError('only the declared training predictor can read training labels')
    selected = node['fit_record_ids']
    if any(rows[r]['role'] != 'train' for r in selected):
        raise ValueError('training labels must belong to train records')
    result = []
    for rid in selected:
        f = load_n1_inference(store, rid)
        a = store.archive(entries[rid]['labels'], ('counts', 'spot_ids', 'gene_ids'))
        spots, genes = _array_ids(a['spot_ids'], 'count spot_ids'), _array_ids(a['gene_ids'], 'count gene_ids')
        if spots != f['spot_ids'] or genes != f['gene_ids']:
            raise ValueError('count and feature ID order differ')
        result.append(FeatureSection(rid, rows[rid]['section_id'], f['features'], f['context'],
            _tensor(a['counts']), f['spot_ids'], spots, f['gene_ids'], genes,
            f['spot_edges'], f['gene_edges']))
    return result, contract


def n3_plan(store):
    store.check_frozen()
    from .n3_pipeline import N3Plan, audit_plan
    if store.manifest.get('task') != 'N3':
        raise ValueError('N3 manifest required')
    plan = N3Plan(**store.manifest['plan'])
    audit_plan(plan)
    return plan


def _n3_entries(store, role):
    plan = n3_plan(store)
    roles = {'geometry_fit': plan.geometry_fit_patients,
             'calibration': plan.calibration_patients, 'evaluation': plan.evaluation_patients}
    if role not in roles:
        raise ValueError('unknown N3 role')
    all_entries = store.manifest['episodes']
    if len(all_entries) != len({e['episode_id'] for e in all_entries}):
        raise ValueError('duplicate episode ID')
    if any(e['role'] not in roles or e['patient_id'] not in roles[e['role']] for e in all_entries):
        raise ValueError('episode patient differs from declared role')
    if len(all_entries) != len({e['patient_id'] for e in all_entries}):
        raise ValueError('one episode per patient required')
    selected = [e for e in all_entries if e['role'] == role]
    if len(selected) != len(roles[role]) or {e['patient_id'] for e in selected} != set(roles[role]):
        raise ValueError('exactly one episode per declared role patient is required')
    sources = store.manifest['patient_sources']
    patients = list(plan.mean_fit_patients) + list(plan.geometry_fit_patients) + list(plan.calibration_patients) + list(plan.evaluation_patients)
    if set(sources) != set(patients):
        raise ValueError('canonical patient source registry differs from plan')
    seen = set()
    for pid in patients:
        s = sources[pid]
        for k in ('source_accession', 'source_patient', 'identity_evidence'):
            _ids([s.get(k)], k)
        key = (s['source_accession'], s['source_patient'])
        if key in seen:
            raise ValueError('source patient duplicated under canonical aliases')
        seen.add(key)
    return plan, selected


def load_n3_role(store, role, *, include_labels=False):
    """Inference path returns episodes only; labels require an explicit role call.

    Evaluation labels must be requested only after frozen predictions are saved.
    The CLI enforces that sequence; this library is not a security sandbox.
    """
    from .n3_pipeline import N3Episode, N3Labels, _episode
    from .n3_semantic_budget import SemanticCandidate
    if type(include_labels) is not bool:
        raise ValueError('include_labels must be an explicit boolean')
    plan, entries = _n3_entries(store, role)
    episodes, labels = [], []
    for e in entries:
        a = store.archive(e['features'], ('atom_ids', 'reference_atom_ids', 'atom_features',
            'reference_features', 'predicted_contrasts', 'atom_areas'), ('reference_weights',))
        atoms = _array_ids(a['atom_ids'], 'atom_ids', allow_empty=True)
        references = _array_ids(a['reference_atom_ids'], 'reference_atom_ids')
        kwargs = dict(patient_id=e['patient_id'], episode_id=e['episode_id'], atom_ids=atoms,
            reference_atom_ids=references, atom_features=_tensor(a['atom_features']),
            reference_features=_tensor(a['reference_features']),
            predicted_contrasts=_numbers(a['predicted_contrasts']), atom_areas=_numbers(a['atom_areas']),
            candidates=tuple(SemanticCandidate(c['candidate_id'], tuple(c['atom_ids'])) for c in e['candidates']),
            candidate_order=tuple(e['candidate_order']),
            **{k: e[k] for k in ('mean_model_sha256', 'program_sha256', 'episode_rule_sha256')})
        if 'reference_weights' in a:
            kwargs['reference_weights'] = _numbers(a['reference_weights'])
        episode = N3Episode(**kwargs)
        _episode(episode, plan, role)
        episodes.append(episode)
        if include_labels:
            label_meta = e['labels']
            for key in ('program_sha256', 'episode_rule_sha256', 'contrast_transform_sha256'):
                _hash(e[key], key)
                if label_meta.get(key) != e[key]:
                    raise ValueError('label contrast semantics differ from image episode: ' + key)
            if tuple(label_meta.get('reference_atom_ids', ())) != references:
                raise ValueError('label reference support differs from image episode')
            y = store.archive(e['labels'], ('atom_ids', 'observed_contrasts'))
            if _array_ids(y['atom_ids'], 'label atom_ids', allow_empty=True) != atoms:
                raise ValueError('label and feature atom ID order differ')
            labels.append(N3Labels(e['patient_id'], e['episode_id'], atoms, _numbers(y['observed_contrasts'])))
    return (episodes, labels, plan) if include_labels else (episodes, plan)


def preflight(manifest_path):
    """Metadata-only status; does not load arrays or even stat a label path."""
    m = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    missing = list(m.get('unresolved', []))
    if m.get('status') != 'frozen':
        missing.append('manifest_not_frozen')
    return {'task': m.get('task'), 'evidence_kind': m.get('evidence_kind'),
            'ready_for_adapter': not missing, 'unresolved': missing,
            'arrays_read': 0, 'scientific_validity_checked': False}
