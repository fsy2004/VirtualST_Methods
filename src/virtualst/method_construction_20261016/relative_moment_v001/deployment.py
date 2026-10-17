"""Immutable H-only D/S inference and bounded no-pickle state reconstruction.

The deployment snapshot holds no RNA, marginal regressions, observed totals or
balancing state. Nuisance/evaluator artifacts have a separate persistence seam.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from ..h_only_arrangement_v001.contract import HOnlySection, InputAncestry
from ..h_only_arrangement_v001.kernel import KERNEL_RULE, prepare_overlap_kernel
from ..h_only_arrangement_v001.scaler import HScaler
from ..h_only_arrangement_v001.utils import array_hash, digest, frozen, plain, readonly
from .contract import FixedBalancedProgram, _read_archive, _write_archive
from .model import (CenteredKernelNet, EndpointTransposeDirectNet, FixedZeroAssociation,
                    LearnedConstantAssociation, MAX_STATE_BYTES)

_SCHEMA = 'relative_moment_h_only_kernel.v1'
_PREPARED_TOKEN = object()
_FAMILY = (CenteredKernelNet, EndpointTransposeDirectNet, LearnedConstantAssociation, FixedZeroAssociation)
_ARCH_KEYS = {'mode', 'input_dim', 'n_genes', 'width', 'rank', 'seed'}
_FIT_KEYS = {'options', 'cost', 'source_boundary', 'input_ancestry', 'status', 'evidence_kind', 'fold_policy'}
_SCALER_KEYS = {'schema', 'input_dim', 'feature_producer_id', 'assay', 'graph_rule', 'gene_ids',
                'evidence_kind', 'allowed_fit_sources', 'held_sources', 'weight_policy',
                'descriptor_rule', 'zero_scale_columns', 'fitting_records', 'input_ancestry'}


def _bind(obj, names):
    return names, tuple(getattr(obj, name) for name in names)


def _check(obj, binding):
    if any(getattr(obj, name) is not value for name, value in zip(*binding)):
        raise ValueError('Immutable H-only deployment field replaced after binding')


def _safe_json(value):
    """Metadata is JSON scalars/containers, never opaque or numerical arrays."""
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if (type(key) is not str or key.lower() in {'rna', 'counts', 'count_array', 'margins',
                    'row_margins', 'column_margins', 'nuisance', 'nuisance_model', 'predictions', 'tables'}):
                raise ValueError('RNA/margin/model payloads are outside deployment metadata')
            result[key] = _safe_json(item)
        return result
    if isinstance(value, (tuple, list)):
        # Fit metadata needs lists of IDs or records, not hidden numerical data.
        if value and all(type(item) in (int, float) for item in value):
            raise ValueError('Numerical arrays are outside fit metadata')
        return [_safe_json(item) for item in value]
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and np.isfinite(value):
        return value
    raise ValueError('Finite plain JSON-only deployment metadata required')


def _scaler_provenance(scaler):
    if type(scaler) is not HScaler:
        raise TypeError('Exact fit-only HScaler required')
    scaler.validate_binding(); metadata = plain(scaler.metadata)
    if set(metadata) != _SCALER_KEYS:
        raise ValueError('Exact H-only scaler provenance schema required')
    allowed, held = tuple(metadata['allowed_fit_sources']), tuple(metadata['held_sources'])
    if (not allowed or len(set(allowed)) != len(allowed) or len(set(held)) != len(held)
            or set(allowed) & set(held) or any(type(v) is not str or not v for v in allowed + held)
            or metadata['descriptor_rule'] != 'standardized_full_H; whole_section_mean; closed_neighbor_mean'
            or metadata['weight_policy'] != 'source_equal_section_equal_support_uniform'):
        raise ValueError('Explicit disjoint fit-only H source boundary required')
    ancestry = tuple(InputAncestry(**a) for a in metadata['input_ancestry'])
    records = metadata['fitting_records']
    record_keys = {'source_group', 'section_id', 'H_identity', 'H_input_identity', 'H_array_hash',
                   'n_supports', 'source_section_weight'}
    if (not ancestry or not records or any(a.modality != 'h_only' or a.source_group not in allowed for a in ancestry)
            or len({a.input_id for a in ancestry}) != len(ancestry)
            or any(set(r) != record_keys or r['source_group'] not in allowed
                   or type(r['n_supports']) is not int or r['n_supports'] < 1
                   or not np.isfinite(r['source_section_weight']) or r['source_section_weight'] <= 0 for r in records)
            or {(a.source_group, a.input_id) for a in ancestry}
            != {(r['source_group'], r['H_input_identity']) for r in records}):
        raise ValueError('Scaler must preserve fitting-only H ancestry and records')
    return metadata


def _fit_metadata(fit_info, scaler):
    if not isinstance(fit_info, Mapping) or not set(fit_info) <= _FIT_KEYS:
        raise ValueError('Only the explicit H-only fit metadata allowlist may deploy')
    result = _safe_json(fit_info)
    if 'input_ancestry' in result:
        ancestry = tuple(InputAncestry(**a) for a in result['input_ancestry'])
        if (any(a.modality != 'h_only' for a in ancestry)
                or result['input_ancestry'] != plain(scaler.metadata['input_ancestry'])):
            raise ValueError('Deployment fit ancestry must equal the fit-only H scaler ancestry')
    if 'source_boundary' in result:
        boundary = result['source_boundary']
        if (not isinstance(boundary, dict) or set(boundary) != {'allowed_fit_sources', 'held_sources', 'H_identities'}
                or sorted(boundary['allowed_fit_sources']) != sorted(scaler.metadata['allowed_fit_sources'])
                or sorted(boundary['held_sources']) != sorted(scaler.metadata['held_sources'])
                or set(boundary['H_identities']) != {r['H_identity'] for r in scaler.metadata['fitting_records']}):
            raise ValueError('Fit metadata and scaler H source boundary differ')
    return result


def _shapes(architecture, scaler_dim, n_genes):
    """Validate sizes before constructing a network or allocating its state."""
    a = architecture
    if (not isinstance(a, Mapping) or set(a) != _ARCH_KEYS
            or any(type(a[k]) is not int for k in _ARCH_KEYS - {'mode'})
            or a['n_genes'] != n_genes or n_genes < 2
            or not 0 <= a['seed'] < 2 ** 63):
        raise ValueError('Exact bounded relative-moment architecture required')
    D, G, W, R, mode = (a[k] for k in ('input_dim', 'n_genes', 'width', 'rank', 'mode'))
    if mode in ('field', 'direct_pair'):
        if D != 3 * scaler_dim or D < 1 or W < 1 or (R < 1 if mode == 'field' else R != 0):
            raise ValueError('Network architecture differs from H descriptors/catalogue')
        shapes = {'encoder.0.weight': (W, D), 'encoder.0.bias': (W,),
                  'encoder.2.weight': (W, W), 'encoder.2.bias': (W,)}
        if mode == 'field':
            shapes.update({'head.weight': (G * R, W), 'head.bias': (G * R,)})
        else:
            shapes.update({'pair_hidden.weight': (W, 2 * W + 1), 'pair_hidden.bias': (W,),
                           'pair_head.weight': (G * G, W), 'pair_head.bias': (G * G,)})
    elif mode in ('constant', 'zero'):
        if (D, W, R) != (0, 0, 0) or (mode == 'zero' and a['seed'] != 0):
            raise ValueError('H-independent model architecture mismatch')
        shapes = {'raw': (G, G)} if mode == 'constant' else {}
    else:
        raise ValueError('Foreign association model architecture')
    if 8 * (sum(int(np.prod(s)) for s in shapes.values()) + 2 * scaler_dim) > MAX_STATE_BYTES:
        raise ValueError('Numerical deployment allocation exceeds its cap')
    return shapes


def _network(a):
    if a['mode'] == 'field':
        return CenteredKernelNet(**{k: a[k] for k in ('input_dim', 'n_genes', 'width', 'rank', 'seed')})
    if a['mode'] == 'direct_pair':
        return EndpointTransposeDirectNet(**{k: a[k] for k in ('input_dim', 'n_genes', 'width', 'seed')})
    if a['mode'] == 'constant':
        return LearnedConstantAssociation(a['n_genes'], seed=a['seed'])
    return FixedZeroAssociation(a['n_genes'])


@dataclass(frozen=True, slots=True, eq=False)
class PreparedKernel:
    image: HOnlySection
    kernel: object
    model: object = field(repr=False)
    loadings: np.ndarray | None = field(repr=False)
    encoded: np.ndarray | None = field(repr=False)
    _token: object = field(default=None, repr=False)
    edge_ids: tuple = field(init=False)
    identity: str = field(init=False)
    _binding: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if self._token is not _PREPARED_TOKEN:
            raise TypeError('PreparedKernel is constructed only by KernelModel.prepare')
        self.image.validate_binding(); self.kernel.validate_binding(); self.model.validate_binding()
        if self.kernel.image is not self.image:
            raise ValueError('Prepared overlap kernel requires the exact full H section')
        for name in ('loadings', 'encoded'):
            value = getattr(self, name)
            if value is not None:
                if not np.isfinite(value).all():
                    raise ValueError('Nonfinite prepared H association features')
                object.__setattr__(self, name, readonly(value))
        object.__setattr__(self, 'edge_ids', tuple((self.image.support_ids[int(i)],
            self.image.support_ids[int(j)]) for i, j in self.image.edges))
        object.__setattr__(self, 'identity', digest({'model': self.model.identity, 'H': self.image.identity,
            'kernel': self.kernel.identity, 'edges': self.edge_ids,
            'loadings': None if self.loadings is None else array_hash(self.loadings),
            'encoded': None if self.encoded is None else array_hash(self.encoded)}))
        object.__setattr__(self, '_binding', _bind(self,
            ('image', 'kernel', 'model', 'loadings', 'encoded', 'edge_ids', 'identity', '_token')))

    def validate_binding(self):
        _check(self, self._binding); self.image.validate_binding()
        self.kernel.validate_binding(); self.model.validate_binding()


@dataclass(frozen=True, slots=True, eq=False, init=False)
class KernelModel:
    parameters: Mapping
    architecture: Mapping
    scaler: HScaler
    programs: tuple[FixedBalancedProgram, ...]
    fit_info: Mapping
    identity: str
    _binding: tuple = field(repr=False)

    def __init__(self, network, scaler, programs, fit_info):
        if type(network) not in _FAMILY:
            raise TypeError('Exact relative-moment network type required')
        _scaler_provenance(scaler)
        architecture = plain(network.architecture)
        shapes = _shapes(architecture, scaler.input_dim, len(scaler.metadata['gene_ids']))
        state = network.state_dict()
        if set(state) != set(shapes) or any(tuple(v.shape) != shapes[k]
                or v.device.type != 'cpu' or v.dtype != torch.float64
                or not bool(torch.isfinite(v).all()) for k, v in state.items()):
            raise ValueError('Exact finite CPU float64 architecture state required')
        programs = tuple(programs)
        if (not programs or len(programs) > 128 or any(type(p) is not FixedBalancedProgram
                or p.gene_ids != tuple(scaler.metadata['gene_ids']) for p in programs)
                or len({p.program_id for p in programs}) != len(programs)):
            raise ValueError('Unique fixed gene-aligned balanced programs required')
        parameters = {k: readonly(v.detach().numpy()) for k, v in state.items()}
        if sum(v.nbytes for v in parameters.values()) + 2 * scaler.mean.nbytes + sum(p.weights.nbytes for p in programs) > MAX_STATE_BYTES:
            raise ValueError('Total deployment state exceeds its allocation cap')
        for name, value in (('parameters', frozen(parameters)), ('architecture', frozen(architecture)),
                ('scaler', scaler), ('programs', programs), ('fit_info', frozen(_fit_metadata(fit_info, scaler)))):
            object.__setattr__(self, name, value)
        object.__setattr__(self, 'identity', digest({'schema': _SCHEMA, 'architecture': self.architecture,
            'parameters': {k: array_hash(v) for k, v in parameters.items()}, 'scaler': scaler.identity,
            'programs': [p.identity for p in programs], 'fit_info': self.fit_info, 'kernel_rule': KERNEL_RULE}))
        object.__setattr__(self, '_binding', _bind(self,
            ('parameters', 'architecture', 'scaler', 'programs', 'fit_info', 'identity')))

    cost = property(lambda self: self.fit_info.get('cost', {}))

    def validate_binding(self):
        _check(self, self._binding); self.scaler.validate_binding()
        for program in self.programs:
            if program.identity != digest({'genes': program.gene_ids,
                    'weights': array_hash(program.weights), 'program_id': program.program_id}):
                raise ValueError('Fixed program changed after deployment binding')

    def _restore_network(self):
        network = _network(self.architecture)
        network.load_state_dict({k: torch.tensor(np.array(v), dtype=torch.float64)
                                 for k, v in self.parameters.items()}, strict=True)
        network.eval()
        for p in network.parameters():
            p.requires_grad_(False)
        return network

    def prepare(self, image):
        self.validate_binding()
        if type(image) is not HOnlySection:
            raise TypeError('Exact count-free HOnlySection required for deployment')
        kernel = prepare_overlap_kernel(image)
        X = torch.tensor(np.array(self.scaler.transform(image, kernel)), dtype=torch.float64)
        network = self._restore_network(); loadings = encoded = None
        with torch.no_grad():
            if self.architecture['mode'] == 'field':
                loadings = network(X).numpy()
            elif self.architecture['mode'] == 'direct_pair':
                encoded = network.encode(X).numpy()
        return PreparedKernel(image, kernel, self, loadings, encoded, _token=_PREPARED_TOKEN)

    def query(self, prepared, edge_ids, left_program_id, right_program_id=None):
        self.validate_binding()
        if type(prepared) is not PreparedKernel or prepared.model is not self:
            raise ValueError('Exact prepared H context from this deployment snapshot required')
        prepared.validate_binding()
        if isinstance(edge_ids, (str, bytes)):
            raise ValueError('An ordered sequence of fixed native edge ID pairs required')
        edges = tuple(tuple(e) for e in edge_ids)
        catalogue = set(prepared.edge_ids) | {(j, i) for i, j in prepared.edge_ids}
        if (any(len(e) != 2 or any(type(v) is not str for v in e) for e in edges)
                or len(set(edges)) != len(edges) or any(e not in catalogue for e in edges)):
            raise ValueError('Query edge outside fixed H-only native edge catalogue')
        programs = {p.program_id: p for p in self.programs}
        right_program_id = left_program_id if right_program_id is None else right_program_id
        if left_program_id not in programs or right_program_id not in programs:
            raise ValueError('Only fixed deployment program IDs may be queried')
        sites = {name: i for i, name in enumerate(prepared.image.support_ids)}
        indices = np.asarray([(sites[i], sites[j]) for i, j in edges], dtype=np.int64).reshape(-1, 2)
        k = np.asarray(prepared.kernel.values(indices[:, 0], indices[:, 1]))
        with torch.no_grad():
            if self.architecture['mode'] == 'field':
                U = prepared.loadings
                D = k[:, None, None] * np.matmul(U[indices[:, 0]], U[indices[:, 1]].transpose(0, 2, 1))
            elif self.architecture['mode'] == 'direct_pair':
                D = self._restore_network().scores_from_encoded(
                    torch.tensor(np.array(prepared.encoded), dtype=torch.float64),
                    torch.tensor(indices, dtype=torch.int64), torch.tensor(k.copy(), dtype=torch.float64)).numpy()
            else:
                D = self._restore_network()(len(edges)).numpy()
        S = np.einsum('g,egh,h->e', programs[left_program_id].weights, D, programs[right_program_id].weights)
        if not np.isfinite(D).all() or not np.isfinite(S).all():
            raise ValueError('Nonfinite association prediction; no numeric fallback')
        return {'D': readonly(D), 'S': readonly(S), 'edge_ids': edges,
                'left_program_id': left_program_id, 'right_program_id': right_program_id,
                'model_identity': self.identity, 'prepared_identity': prepared.identity}

    def save(self, directory):
        self.validate_binding(); directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        keys = sorted(self.parameters)
        arrays = {'scaler_mean': self.scaler.mean, 'scaler_scale': self.scaler.scale}
        arrays.update({f'parameter_{i}': self.parameters[k] for i, k in enumerate(keys)})
        arrays.update({f'program_{i}': p.weights for i, p in enumerate(self.programs)})
        path = directory / 'state.npz'; specs = _write_archive(path, arrays)
        metadata = {'schema': _SCHEMA, 'architecture': plain(self.architecture), 'kernel_rule': KERNEL_RULE,
            'scaler_metadata': plain(self.scaler.metadata), 'scaler_identity': self.scaler.identity,
            'fit_info': plain(self.fit_info), 'parameter_keys': keys, 'identity': self.identity,
            'programs': [{'program_id': p.program_id, 'gene_ids': p.gene_ids, 'identity': p.identity}
                         for p in self.programs], 'arrays': specs, 'archive_sha256': sha256(path.read_bytes()).hexdigest()}
        metadata['metadata_hash'] = digest(metadata)
        meta = directory / 'kernel.json'
        meta.write_text(json.dumps(metadata, sort_keys=True, allow_nan=False), encoding='utf-8')
        return meta

    @classmethod
    def load(cls, directory):
        directory = Path(directory); meta, path = directory / 'kernel.json', directory / 'state.npz'
        if meta.stat().st_size > 8 * 1024 ** 2 or path.stat().st_size > MAX_STATE_BYTES:
            raise ValueError('Deployment metadata/numerical allocation cap exceeded')
        metadata = json.loads(meta.read_text(encoding='utf-8'))
        if not isinstance(metadata, dict) or metadata.pop('metadata_hash', None) != digest(metadata):
            raise ValueError('Deployment metadata integrity mismatch')
        expected_keys = {'schema', 'architecture', 'kernel_rule', 'scaler_metadata', 'scaler_identity',
                         'fit_info', 'parameter_keys', 'identity', 'programs', 'arrays', 'archive_sha256'}
        if (set(metadata) != expected_keys or metadata['schema'] != _SCHEMA
                or metadata['kernel_rule'] != KERNEL_RULE
                or sha256(path.read_bytes()).hexdigest() != metadata['archive_sha256']):
            raise ValueError('Deployment schema/kernel/archive integrity mismatch')
        sm = metadata['scaler_metadata']; dim = sm.get('input_dim')
        if type(dim) is not int or not 1 <= dim <= MAX_STATE_BYTES // 16:
            raise ValueError('Bounded scaler input dimension required before allocation')
        genes = sm.get('gene_ids', ())
        shapes = _shapes(metadata['architecture'], dim, len(genes))
        keys, programs, specs = metadata['parameter_keys'], metadata['programs'], metadata['arrays']
        if keys != sorted(shapes) or not isinstance(programs, list) or not 1 <= len(programs) <= 128:
            raise ValueError('Exact model parameter/program schema required')
        expected = {'scaler_mean': (dim,), 'scaler_scale': (dim,)}
        expected.update({f'parameter_{i}': shapes[k] for i, k in enumerate(keys)})
        expected.update({f'program_{i}': (len(genes),) for i in range(len(programs))})
        if (set(specs) != set(expected) or any(set(specs[k]) != {'shape', 'dtype', 'hash'}
                or specs[k]['shape'] != list(shape) or specs[k]['dtype'] != np.dtype(np.float64).str
                for k, shape in expected.items())
                or sum(int(np.prod(shape)) * 8 for shape in expected.values()) > MAX_STATE_BYTES):
            raise ValueError('Exact float64 architecture/array allocation schema required')
        arrays = _read_archive(path, specs)
        if any(not np.isfinite(v).all() for v in arrays.values()):
            raise ValueError('Nonfinite deployment numerical payload')
        scaler = HScaler(arrays['scaler_mean'], arrays['scaler_scale'], sm)
        if scaler.identity != metadata['scaler_identity']:
            raise ValueError('Scaler identity differs from its saved H provenance')
        fixed = []
        for i, record in enumerate(programs):
            if set(record) != {'program_id', 'gene_ids', 'identity'}:
                raise ValueError('Exact fixed program metadata required')
            program = FixedBalancedProgram(tuple(record['gene_ids']), arrays[f'program_{i}'], record['program_id'])
            if program.identity != record['identity']:
                raise ValueError('Program identity changed on recovery')
            fixed.append(program)
        network = _network(metadata['architecture'])
        network.load_state_dict({key: torch.tensor(np.array(arrays[f'parameter_{i}']), dtype=torch.float64)
                                 for i, key in enumerate(keys)}, strict=True)
        result = cls(network, scaler, tuple(fixed), metadata['fit_info'])
        if result.identity != metadata['identity']:
            raise ValueError('H-only deployment identity changed on recovery')
        return result
