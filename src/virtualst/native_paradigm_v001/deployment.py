"""Lawful five-arm H-only handles, own full-F direct leaf and exclusive bundle.

Frozen JCO/control schemas are delegated intact. The independent direct arm owns
its schema and retains the genuine empty compiled operator, without a basis.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import torch

from virtualst.native_query_v001.persistence import (
    MAX_ARCHIVE_BYTES, MAX_ELEMENTS, MAX_HEADER_BYTES, MAX_MEMBERS, MAX_METADATA_BYTES,
    _CONVENTIONAL_ENCODER, _DTYPES, _array_spec, _hash, _integer, _json_domain,
    _keys, _plain_path, _read_arrays, _read_file, _sha, _unique_pairs,
)
from virtualst.native_joint_operator_v001 import persistence as _jco
from virtualst.native_joint_controls_v001 import persistence as _control
from virtualst.native_joint_operator_v001.model import (
    NativeJointOperatorModel, NativeJointOperatorPredictor, canonical_flags_check,
    prediction_state_spec, prediction_identity_from_state,
)
from virtualst.native_joint_operator_v001.contracts import CompiledJointState
from virtualst.native_joint_controls_v001.controls import NativeExplanationPredictor
from .contracts import (
    ARM_IDS, BUNDLE_SCHEMA, COMPOSITION_RECIPE, SCENARIO_RECIPE, NativeHOnlyBatch,
    NativeImageEncoder, FittedPreprocessing, JointOperatorConfig, canonical,
    identity, checked_sha, checked_ids, checked_arm, deadline_check, source_pins,
)

DIRECT_SCHEMA = 'virtualst.native_paradigm.full_f_direct.h_only.v001'
HANDLE_SCHEMA = 'virtualst.native_paradigm.fitted_arm_handle.v001'
_DIRECT_PROV = {'mode', 'F_patient_ids', 'F_case_ids', 'panel_B_patient_ids',
    'panel_B_case_ids', 'panel_gene_ids', 'panel_identity', 'study_identity', 'arm_id', 'fit_ancestry_identity'}
_HANDLE_PROV = {'study_identity', 'panel_identity', 'panel_B_patient_ids', 'panel_B_case_ids',
    'F_patient_ids', 'F_case_ids', 'composition_identity', 'training_recipe_identity', 'fit_ancestry'}
_COMMON = _HANDLE_PROV - {'training_recipe_identity', 'fit_ancestry'}
_DIRECT_ARCH = {'schema', 'kind', 'base_architecture', 'base_prediction_identity',
    'compiled_empty', 'gene_ids', 'operator_ids', 'provenance', 'source_pins'}
_DIRECT_TOP = {'schema', 'kind', 'direct_architecture', 'direct_architecture_sha256',
    'source_pins', 'preprocessing', 'adapt_late', 'ancestry', 'base_prediction_identity',
    'compiled_empty_identity', 'prediction_identity', 'arrays', 'archive', 'identity'}
_COMPILED = {'operator_ids', 'training_patient_ids', 'gene_ids', 'code_width', 'model_identity', 'metadata', 'identity'}
_BUNDLE_TOP = {'schema', 'composition_recipe', 'scenario_recipe', 'study_identity',
    'input_recipe', 'input_recipe_identity', 'panel_gene_ids', 'common_provenance',
    'source_pins', 'arms', 'ancestry', 'complete_predictor', 'identity'}
_HANDLE_ARCH = {'schema', 'arm_id', 'family', 'gene_ids', 'operator_ids',
    'input_recipe_id', 'leaf_prediction_identity', 'provenance', 'source_pins'}
_FILES = {'metadata.json', 'state.npz'}


def _plain(value, name='metadata'):
    if type(value) is not dict: raise ValueError('Plain ID/hash-only ' + name + ' required')
    _json_domain(value)
    pending = [value]
    forbidden = {'raw_counts', 'targets', 'images', 'rgb', 'pixels', 'local_views', 'context_views',
        'optimizer', 'optimizers', 'teacher', 'teachers', 'callback', 'callbacks', 'state_dict',
        'checkpoint', 'pickle', 'operator_gram', 'calibration_gram', 'cross', 'beta', 'scenario_bank'}
    while pending:
        row = pending.pop()
        if type(row) is dict:
            for key, child in row.items():
                if key == 'image_sha256':
                    _keys(child, {'local_views', 'context_views', 'native_weights', 'token_positions', 'geometry'}, 'image identity')
                    for digest in child.values(): _hash(digest, 'image array')
                    continue
                if key.casefold() in forbidden: raise ValueError('Forbidden deployment fitting payload')
                if key.casefold() in {'counts', 'observed', 'geometry', 'native_weights', 'token_positions'}:
                    if type(child) is not dict or set(child) != {'shape', 'dtype', 'sha256'}:
                        raise ValueError('Numerical input provenance must contain only array identity')
                    _hash(child['sha256'], 'input array'); _array_spec({k: child[k] for k in ('shape', 'dtype')}, 'input identity')
                else: pending.append(child)
        elif type(row) is list: pending.extend(row)
    return json.loads(canonical(value))


def _pins(value):
    if type(value) is not dict or not value or value != source_pins():
        raise ValueError('Exact current paradigm source closure required')


def _ids(value, name):
    if type(value) is not list: raise ValueError('Plain ordered ' + name + ' list required')
    return checked_ids(value, name)


def _ancestry(value):
    value = _plain(value, 'fit ancestry')
    _keys(value, {'schema', 'original_F_inputs', 'restricted_preprocessing_identity',
        'training_recipe_identity', 'composition_identity'}, 'fit ancestry')
    if value['schema'] != 'virtualst.native_paradigm.fit_ancestry.v001': raise ValueError('Own fit ancestry schema required')
    for key in ('restricted_preprocessing_identity', 'training_recipe_identity', 'composition_identity'): _hash(value[key], key)
    records = value['original_F_inputs']
    if type(records) is not list or not records: raise ValueError('Original full-F input identities required')
    for row in records:
        _keys(row, {'case_id', 'patient_id', 'gene_ids', 'support_ids', 'counts', 'observed', 'image_sha256'}, 'original fitting case')
        _ids([row['case_id']], 'case'); _ids([row['patient_id']], 'patient')
        genes = _ids(row['gene_ids'], 'original genes'); supports = _ids(row['support_ids'], 'original supports')
        for key, dtype in (('counts', 'float64'), ('observed', 'bool')):
            record = row[key]; _keys(record, {'shape', 'dtype', 'sha256'}, 'original array identity')
            if record['shape'] != [len(supports), len(genes)] or record['dtype'] != dtype:
                raise ValueError('Original full-F array identity axes/dtype mismatch')
            _hash(record['sha256'], 'original array')
    if (records != sorted(records, key=lambda row: (row['patient_id'], row['case_id']))
            or len({row['case_id'] for row in records}) != len(records)):
        raise ValueError('Unique stable patient/case ordered original F identities required')
    return value


def _bind_ancestry(ancestry, base, F_patient_ids, F_case_ids):
    ancestry = _ancestry(ancestry); records = ancestry['original_F_inputs']
    if (set(F_case_ids) != {row['case_id'] for row in records}
            or set(F_patient_ids) != {row['patient_id'] for row in records}
            or ancestry['restricted_preprocessing_identity'] != base['preprocessing_identity']):
        raise ValueError('Actual original/restricted F ancestry mismatch')
    lookup = {row['case_id']: row for row in records}
    for row in base['preprocessing_metadata']['training_cases']:
        original = lookup.get(row['case_id'])
        if original is None or any(original[key] != row[key] for key in ('patient_id', 'support_ids', 'image_sha256')):
            raise ValueError('Actual fitted H/support/patient ancestry differs from original F')
    return ancestry


def _direct_provenance(value, base):
    value = _plain(value, 'direct provenance'); _keys(value, _DIRECT_PROV, 'direct provenance')
    if value['mode'] != 'FULL_F_DIRECT' or value['arm_id'] != 'full_F_direct':
        raise ValueError('Independent FULL_F_DIRECT provenance required')
    for key in ('F_patient_ids', 'F_case_ids', 'panel_B_patient_ids', 'panel_B_case_ids', 'panel_gene_ids'):
        _ids(value[key], key)
    for key in ('panel_identity', 'study_identity', 'fit_ancestry_identity'): _hash(value[key], key)
    pp = base['preprocessing_metadata']; records = pp['training_cases']
    if (value['F_patient_ids'] != pp['training_patient_ids']
            or set(value['F_case_ids']) != {row['case_id'] for row in records}
            or not set(value['panel_B_patient_ids']) <= set(value['F_patient_ids'])
            or not set(value['panel_B_case_ids']) <= set(value['F_case_ids'])
            or set(value['panel_gene_ids']) != set(base['gene_ids'])):
        raise ValueError('Direct full-F fit and original B-panel ancestry disagree')
    expected_B = {row['case_id'] for row in records if row['patient_id'] in value['panel_B_patient_ids']}
    if set(value['panel_B_case_ids']) != expected_B: raise ValueError('Direct B-case patient ancestry mismatch')
    return value


def _base_spec(architecture):
    head = prediction_state_spec(architecture); encoder = architecture['encoder']
    _keys(encoder, set(_CONVENTIONAL_ENCODER) | {'embedding_dim', 'base_reference',
        'frozen_base_fingerprint', 'selected_state_spec', 'adapt_late'}, 'image architecture')
    for key, value in _CONVENTIONAL_ENCODER.items():
        if type(encoder[key]) is not type(value) or encoder[key] != value:
            raise ValueError('Unsupported image convention')
    _integer(encoder['embedding_dim'], 1, 8192, 'embedding dimension')
    if type(encoder['adapt_late']) is not bool: raise ValueError('Explicit adaptation flag required')
    _hash(encoder['frozen_base_fingerprint'], 'frozen image'); _plain(encoder['base_reference'], 'base reference')
    if not encoder['base_reference']: raise ValueError('Explicit base reference required')
    selected = encoder['selected_state_spec']
    if type(selected) is not dict or not selected: raise ValueError('Exact selected image spec required')
    spec = {}
    for prefix, inventory in (('head.', head), ('image.', selected)):
        for name, record in inventory.items():
            if (type(name) is not str or not name or len(name) > 110
                    or any(char not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.' for char in name)
                    or prefix == 'head.' and name.startswith('encoder.')
                    or prefix == 'image.' and not NativeImageEncoder._selected(name)):
                raise ValueError('Undeclared base prediction tensor')
            spec[prefix + name + '.npy'] = _array_spec(record, 'base state')
    return spec


def _direct_architecture(value):
    value = _plain(value, 'direct architecture'); _keys(value, _DIRECT_ARCH, 'direct architecture')
    if value['schema'] != DIRECT_SCHEMA or value['kind'] != 'full_F_direct' or value['operator_ids'] != []:
        raise ValueError('Own full-F direct schema and genuine empty operator required')
    base = value['base_architecture']; _base_spec(base)
    if base['config']['mode'] != 'direct' or value['gene_ids'] != base['gene_ids']:
        raise ValueError('Exact direct base and ordered genes required')
    _hash(value['base_prediction_identity'], 'direct base'); _direct_provenance(value['provenance'], base)
    record = value['compiled_empty']; _keys(record, _COMPILED, 'compiled empty state')
    pp = base['preprocessing_metadata']; metadata = record['metadata']
    required = {'schema', 'kind', 'preprocessing_identity', 'fitting_case_ids', 'compiler',
        'operator_input_identity', 'operator_solve_identity', 'operator_ridge', 'operator_pooling'}
    _keys(metadata, required, 'genuine direct compiler metadata')
    if (record['operator_ids'] != [] or record['training_patient_ids'] != pp['training_patient_ids']
            or record['gene_ids'] != base['gene_ids'] or record['code_width'] != base['config']['code_width']
            or record['model_identity'] != value['base_prediction_identity']
            or metadata['schema'] != 'virtualst.native_joint_operator.compiled.v001'
            or metadata['kind'] != 'direct' or metadata['compiler'] != 'current_fullgram_partialpool_v001'
            or metadata['preprocessing_identity'] != base['preprocessing_identity']
            or metadata['operator_input_identity'] is not None or metadata['operator_solve_identity'] is not None
            or metadata['operator_ridge'] != base['config']['operator_ridge']
            or metadata['operator_pooling'] != base['config']['operator_pooling']
            or metadata['fitting_case_ids'] != [row['case_id'] for row in sorted(pp['training_cases'],
                key=lambda row: (row['patient_id'], row['case_id']))]):
        raise ValueError('Genuine complete full-F empty compilation binding mismatch')
    _hash(record['identity'], 'empty compiled'); return value


def direct_state_spec(architecture):
    value = _direct_architecture(architecture); base = value['base_architecture']
    spec = _base_spec(base); g, r = len(value['gene_ids']), base['config']['code_width']
    spec['compiled.codes.npy'] = ([0, g, r], 'float64')
    spec['compiled.available.npy'] = ([0, g], 'bool')
    if len(spec) > MAX_MEMBERS or sum(math.prod(shape) for shape, _ in spec.values()) > MAX_ELEMENTS:
        raise ValueError('Bounded direct prediction inventory required')
    return {name: dict(shape=shape, dtype=dtype) for name, (shape, dtype) in spec.items()}


def _direct_identity(architecture, base_identity, compiled_identity):
    return identity(dict(architecture=architecture, base_prediction_identity=base_identity,
        compiled_empty_identity=compiled_identity))


def direct_identity_from_state(architecture, heads, selected_image, empty_codes, empty_available):
    value = _direct_architecture(architecture); base = value['base_architecture']; record = value['compiled_empty']
    base_id = prediction_identity_from_state(base, heads, selected_image)
    compiled = CompiledJointState([], record['training_patient_ids'], record['gene_ids'],
        torch.from_numpy(empty_codes), torch.from_numpy(empty_available), base_id, record['metadata'])
    if (base_id != value['base_prediction_identity'] or compiled.identity != record['identity']
            or list(empty_codes.shape) != [0, len(value['gene_ids']), record['code_width']]
            or list(empty_available.shape) != [0, len(value['gene_ids'])]):
        raise ValueError('Empty direct arrays and full model identity mismatch')
    return _direct_identity(value, base_id, compiled.identity)


class FullFDirectPredictor:
    def __init__(self, base_model, *, provenance):
        if type(base_model) is not NativeJointOperatorModel or type(base_model.encoder) is not NativeImageEncoder:
            raise TypeError('Exact genuine full-F direct model/encoder required')
        canonical_flags_check(base_model); state = base_model.compiled_state
        if base_model.config.mode != 'direct' or state.operator_ids: raise ValueError('Genuine empty direct compilation required')
        self._base = base_model
        record = dict(operator_ids=[], training_patient_ids=list(state.training_patient_ids), gene_ids=list(state.gene_ids),
            code_width=state.codes.shape[2], model_identity=state.model_identity, metadata=state.metadata, identity=state.identity)
        architecture = _direct_architecture(dict(schema=DIRECT_SCHEMA, kind='full_F_direct',
            base_architecture=base_model.architecture(), base_prediction_identity=base_model.prediction_identity(),
            compiled_empty=record, gene_ids=list(base_model.gene_ids), operator_ids=[],
            provenance=provenance, source_pins=source_pins()))
        self._architecture_json = canonical(architecture).decode(); self._versions = base_model._versions()
        self._identity = _direct_identity(architecture, state.model_identity, state.identity); self._costs = {}

    @property
    def base_model(self): return self._base
    @property
    def gene_ids(self): return tuple(json.loads(self._architecture_json)['gene_ids'])
    @property
    def operator_ids(self): return ()
    @property
    def provenance(self): return json.loads(self._architecture_json)['provenance']
    @property
    def costs(self): return json.loads(canonical(self._costs))

    def _check(self):
        canonical_flags_check(self._base); state = self._base.compiled_state
        architecture = json.loads(self._architecture_json); _pins(architecture['source_pins'])
        if (self._versions != self._base._versions() or state.operator_ids
                or self._base.architecture() != architecture['base_architecture']
                or state.model_identity != self._base.prediction_identity()
                or state.identity != architecture['compiled_empty']['identity']):
            raise ValueError('Stale direct base/empty compiled/source state')
        return architecture

    def architecture(self): return self._check()
    def prediction_identity(self): self._check(); return self._identity

    def predict_mean(self, H_batch, *, gene_ids=None):
        self._check()
        if not isinstance(H_batch, NativeHOnlyBatch): raise TypeError('Only NativeHOnlyBatch prediction input')
        genes = self.gene_ids if gene_ids is None else checked_ids(gene_ids, 'requested genes')
        result = self._base.predict_mean(H_batch, gene_ids=genes).detach().cpu().to(torch.float64).contiguous().clone()
        if not bool(torch.isfinite(result).all()) or bool((result < 0).any()): raise ValueError('Finite nonnegative direct means required')
        self._check(); self._costs['prediction_calls'] = self._costs.get('prediction_calls', 0) + 1
        self._costs['cpu_output_bytes'] = self._costs.get('cpu_output_bytes', 0) + result.numel() * 8
        return result


def _leaf(arm_id, predictor):
    checked_arm(arm_id)
    if arm_id in ARM_IDS[:2]:
        if type(predictor) is not NativeJointOperatorPredictor: raise TypeError('Exact JCO predictor required')
        base = predictor.base_model
        if base.config.mode != ('query' if arm_id == 'jco_query' else 'readout'):
            raise ValueError('JCO family/config mismatch')
    elif arm_id in ARM_IDS[2:4]:
        if type(predictor) is not NativeExplanationPredictor: raise TypeError('Exact own control predictor required')
        dictionary = predictor.dictionary; base = dictionary.base_model
        if dictionary.kind != arm_id: raise ValueError('Control family/kind mismatch')
    else:
        if type(predictor) is not FullFDirectPredictor: raise TypeError('Own full-F direct predictor required')
        base = predictor.base_model
    predictor.prediction_identity(); return base


def _handle_provenance(value):
    value = _plain(value, 'handle provenance'); _keys(value, _HANDLE_PROV, 'handle provenance')
    for key in ('study_identity', 'panel_identity', 'composition_identity', 'training_recipe_identity'): _hash(value[key], key)
    for key in ('panel_B_patient_ids', 'panel_B_case_ids', 'F_patient_ids', 'F_case_ids'): _ids(value[key], key)
    if (len(value['F_patient_ids']) < 3 or len(value['panel_B_patient_ids']) < 2
            or not set(value['panel_B_patient_ids']) < set(value['F_patient_ids'])
            or not set(value['panel_B_case_ids']) < set(value['F_case_ids'])):
        raise ValueError('Complete five-arm F>=3, B>=2 and excluded C required')
    value['fit_ancestry'] = _ancestry(value['fit_ancestry']); return value


def _bind_handle(arm_id, genes, provenance, base, leaf_provenance):
    pp = base['preprocessing_metadata']; records = pp['training_cases']
    patients = provenance['panel_B_patient_ids'] if arm_id in ARM_IDS[:3] else provenance['F_patient_ids']
    cases = provenance['panel_B_case_ids'] if arm_id in ARM_IDS[:3] else provenance['F_case_ids']
    if (set(genes) != set(base['gene_ids']) or patients != pp['training_patient_ids']
            or set(cases) != {row['case_id'] for row in records}):
        raise ValueError('Outer common panel/B/F ancestry differs from actual fitted leaf')
    ancestry = _bind_ancestry(provenance['fit_ancestry'], base, provenance['F_patient_ids'], provenance['F_case_ids'])
    if (ancestry['training_recipe_identity'] != provenance['training_recipe_identity']
            or ancestry['composition_identity'] != provenance['composition_identity']):
        raise ValueError('Fit ancestry and outer training/composition recipe mismatch')
    if arm_id in ARM_IDS[:3]:
        if (leaf_provenance['B_patient_ids'] != provenance['panel_B_patient_ids']
                or set(leaf_provenance['B_case_ids']) != set(provenance['panel_B_case_ids'])
                or set(leaf_provenance['C_patient_ids']) != set(provenance['F_patient_ids']) - set(provenance['panel_B_patient_ids'])
                or set(leaf_provenance['C_case_ids']) != set(provenance['F_case_ids']) - set(provenance['panel_B_case_ids'])):
            raise ValueError('Actual leaf calibration B/C differs from outer original F split')
    elif arm_id == 'fixed_extra_read':
        if (leaf_provenance['F_patient_ids'] != provenance['F_patient_ids']
                or set(leaf_provenance['F_case_ids']) != set(provenance['F_case_ids'])
                or leaf_provenance['B_patient_ids'] != provenance['panel_B_patient_ids']
                or set(leaf_provenance['B_case_ids']) != set(provenance['panel_B_case_ids'])
                or leaf_provenance['panel_gene_ids'] != list(genes)):
            raise ValueError('Fixed full-F/common B panel provenance differs from outer handle')
    if arm_id == 'full_F_direct':
        expected = dict(mode='FULL_F_DIRECT', F_patient_ids=provenance['F_patient_ids'], F_case_ids=provenance['F_case_ids'],
            panel_B_patient_ids=provenance['panel_B_patient_ids'], panel_B_case_ids=provenance['panel_B_case_ids'],
            panel_gene_ids=list(genes), panel_identity=provenance['panel_identity'], study_identity=provenance['study_identity'],
            arm_id=arm_id, fit_ancestry_identity=identity(provenance['fit_ancestry']))
        if leaf_provenance != expected: raise ValueError('Direct leaf and outer ancestry hash disagree')


class FittedArmHandle:
    def __init__(self, arm_id, family, predictor, *, panel_gene_ids, provenance):
        checked_arm(arm_id)
        if family != arm_id: raise ValueError('Closed family must equal exact arm_id')
        base = _leaf(arm_id, predictor); genes = checked_ids(panel_gene_ids, 'common panel')
        provenance = _handle_provenance(provenance)
        _bind_handle(arm_id, genes, provenance, base.architecture(), predictor.provenance)
        architecture = dict(schema=HANDLE_SCHEMA, arm_id=arm_id, family=family, gene_ids=list(genes),
            operator_ids=list(predictor.operator_ids), input_recipe_id=base.input_recipe_id,
            leaf_prediction_identity=predictor.prediction_identity(), provenance=provenance, source_pins=source_pins())
        self._predictor = predictor; self._architecture_json = canonical(architecture).decode()
        self._identity = identity(architecture)

    @property
    def predictor(self): return self._predictor
    @property
    def arm_id(self): return json.loads(self._architecture_json)['arm_id']
    @property
    def family(self): return self.arm_id
    @property
    def gene_ids(self): return tuple(json.loads(self._architecture_json)['gene_ids'])
    @property
    def operator_ids(self): return tuple(json.loads(self._architecture_json)['operator_ids'])
    @property
    def provenance(self): return json.loads(self._architecture_json)['provenance']
    @property
    def costs(self): return self._predictor.costs

    def architecture(self):
        value = json.loads(self._architecture_json); _pins(value['source_pins']); base = _leaf(self.arm_id, self._predictor)
        _bind_handle(self.arm_id, self.gene_ids, value['provenance'], base.architecture(), self._predictor.provenance)
        if self._predictor.prediction_identity() != value['leaf_prediction_identity']:
            raise ValueError('Stale leaf predictor in uniform handle')
        return value

    def prediction_identity(self): self.architecture(); return self._identity

    def predict_mean(self, H_batch, *, gene_ids=None):
        self.architecture()
        if not isinstance(H_batch, NativeHOnlyBatch): raise TypeError('Only NativeHOnlyBatch inputs')
        genes = self.gene_ids if gene_ids is None else checked_ids(gene_ids, 'requested common genes')
        if any(gene not in self.gene_ids for gene in genes): raise ValueError('Unknown common-panel gene')
        # Preserve complete-G leaf arithmetic; output subsetting happens afterwards.
        value = self._predictor.predict_mean(H_batch)
        source_order = {gene: index for index, gene in enumerate(self._predictor.gene_ids)}
        result = value.detach().cpu().to(torch.float64)[:, [source_order[gene] for gene in genes]].contiguous().clone()
        if result.shape != (H_batch.n_supports, len(genes)) or not bool(torch.isfinite(result).all()) or bool((result < 0).any()):
            raise ValueError('Owned finite nonnegative common-order CPU64 means required')
        self.architecture(); return result


def predictor_handle(arm_id, family, predictor, *, panel_gene_ids, provenance):
    return FittedArmHandle(arm_id, family, predictor, panel_gene_ids=panel_gene_ids, provenance=provenance)


def _read_json(path):
    try:
        value = json.loads(_read_file(path, MAX_METADATA_BYTES), object_pairs_hook=_unique_pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    except (UnicodeError, RecursionError) as error: raise ValueError('Invalid bounded UTF8 JSON') from error
    _json_domain(value); return value


def _record(array):
    buffer = io.BytesIO(); np.lib.format.write_array(buffer, array, version=(1, 0), allow_pickle=False)
    raw = buffer.getvalue()
    return raw, dict(shape=list(array.shape), dtype=str(array.dtype), bytes=len(raw), sha256=_sha(raw),
        data_sha256=_sha(array.tobytes(order='C')))


def _failure(directory, error, phase):
    try:
        directory = _plain_path(directory, directory=True)
        if directory.is_dir():
            with (directory / 'failure.json').open('xb') as handle:
                handle.write(canonical(dict(schema='virtualst.native_paradigm.export_failure.v001',
                    phase=phase, error_type=type(error).__name__, complete_predictor=False)))
    except (OSError, ValueError): pass


def _direct_metadata(metadata):
    _json_domain(metadata); _keys(metadata, _DIRECT_TOP, 'direct metadata')
    if metadata['schema'] != DIRECT_SCHEMA or metadata['kind'] != 'full_F_direct': raise ValueError('Own direct leaf required')
    if metadata['identity'] != identity({k: v for k, v in metadata.items() if k != 'identity'}): raise ValueError('Direct metadata identity mismatch')
    _pins(metadata['source_pins']); arch = _direct_architecture(metadata['direct_architecture'])
    if (arch['source_pins'] != metadata['source_pins'] or metadata['direct_architecture_sha256'] != identity(arch)
            or metadata['base_prediction_identity'] != arch['base_prediction_identity']
            or metadata['compiled_empty_identity'] != arch['compiled_empty']['identity']
            or metadata['prediction_identity'] != _direct_identity(arch, arch['base_prediction_identity'], arch['compiled_empty']['identity'])):
        raise ValueError('Direct architecture/state metadata bindings disagree')
    ancestry = _ancestry(metadata['ancestry'])
    if identity(ancestry) != arch['provenance']['fit_ancestry_identity']: raise ValueError('Direct fit ancestry hash mismatch')
    base = arch['base_architecture']; pp = metadata['preprocessing']
    _bind_ancestry(ancestry, base, arch['provenance']['F_patient_ids'], arch['provenance']['F_case_ids'])
    _keys(pp, {'gene_ids', 'metadata', 'identity', 'global_scale_squared'}, 'direct preprocessing')
    if (pp['gene_ids'] != base['gene_ids'] or pp['metadata'] != base['preprocessing_metadata']
            or pp['identity'] != base['preprocessing_identity'] or pp['global_scale_squared'] != base['global_scale_squared']
            or type(metadata['adapt_late']) is not bool or metadata['adapt_late'] != base['encoder']['adapt_late']):
        raise ValueError('Direct preprocessing/encoder binding mismatch')
    spec = {name: _array_spec(row, 'direct array') for name, row in direct_state_spec(arch).items()}
    _keys(metadata['arrays'], spec, 'direct array manifest'); total = 0
    for name, (shape, dtype) in spec.items():
        row = metadata['arrays'][name]; _keys(row, {'shape', 'dtype', 'bytes', 'sha256', 'data_sha256'}, 'array record')
        if (type(row['shape']) is not list or any(type(axis) is not int for axis in row['shape'])
                or row['shape'] != shape or type(row['dtype']) is not str or row['dtype'] != dtype):
            raise ValueError('Direct array shape/dtype mismatch')
        size = _integer(row['bytes'], 1, MAX_ARCHIVE_BYTES, 'NPY bytes'); data = math.prod(shape) * _DTYPES[dtype].itemsize
        if not data + 10 <= size <= data + MAX_HEADER_BYTES + 12: raise ValueError('Direct NPY size bound')
        _hash(row['sha256'], 'array'); _hash(row['data_sha256'], 'array data'); total += size
    _keys(metadata['archive'], {'name', 'bytes', 'sha256'}, 'direct archive')
    if metadata['archive']['name'] != 'state.npz' or total > _integer(metadata['archive']['bytes'], 1, MAX_ARCHIVE_BYTES, 'archive bytes'):
        raise ValueError('Direct archive bounds mismatch')
    _hash(metadata['archive']['sha256'], 'archive'); return spec


def _direct_state(arrays, metadata):
    arch = metadata['direct_architecture']; pp = metadata['preprocessing']; record = arch['compiled_empty']
    preprocessing = FittedPreprocessing.from_state(pp['gene_ids'],
        {name: torch.from_numpy(arrays['head.' + name + '.npy']) for name in ('group_index', 'scales', 'initial_means')},
        global_scale_squared=pp['global_scale_squared'], metadata=pp['metadata'])
    if preprocessing.identity != pp['identity'] or not torch.equal(preprocessing.group_index, torch.arange(len(pp['gene_ids']))):
        raise ValueError('Direct preprocessing actual array mismatch')
    heads = {name[5:-4]: torch.from_numpy(value) for name, value in arrays.items() if name.startswith('head.')}
    selected = {name[6:-4]: torch.from_numpy(value) for name, value in arrays.items() if name.startswith('image.')}
    if direct_identity_from_state(arch, heads, selected, arrays['compiled.codes.npy'], arrays['compiled.available.npy']) != metadata['prediction_identity']:
        raise ValueError('Direct actual prediction identity mismatch')
    compiled = CompiledJointState([], record['training_patient_ids'], record['gene_ids'],
        torch.from_numpy(arrays['compiled.codes.npy']), torch.from_numpy(arrays['compiled.available.npy']),
        record['model_identity'], record['metadata'])
    return preprocessing, compiled


def preflight_full_f_direct_h_only(directory):
    directory = _plain_path(directory, directory=True)
    if {path.name for path in directory.iterdir()} != _FILES: raise ValueError('Exact two-file direct leaf required')
    metadata = _read_json(directory / 'metadata.json'); spec = _direct_metadata(metadata)
    payload = _read_file(directory / 'state.npz', MAX_ARCHIVE_BYTES)
    if len(payload) != metadata['archive']['bytes'] or _sha(payload) != metadata['archive']['sha256']:
        raise ValueError('Direct archive byte/hash mismatch')
    arrays = _read_arrays(payload, metadata, spec)
    return directory, metadata, arrays, _direct_state(arrays, metadata)


def save_full_f_direct_h_only(model, directory, *, ancestry=None, deadline=math.inf):
    if type(model) is not FullFDirectPredictor: raise TypeError('Own full-F direct predictor required')
    deadline_check(deadline); ancestry = _ancestry(ancestry); arch = model.architecture(); base = model.base_model
    if identity(ancestry) != model.provenance['fit_ancestry_identity']: raise ValueError('Actual direct fit ancestry required')
    pp = base.preprocessing; compiled = base.compiled_state; spec = direct_state_spec(arch)
    arrays = {'head.' + name + '.npy': value.detach().cpu().contiguous().clone().numpy()
        for name, value in base.state_dict().items() if not name.startswith('encoder.')}
    arrays.update({'image.' + name + '.npy': value.numpy() for name, value in base.encoder.selected_state_dict().items()})
    arrays.update({'compiled.codes.npy': compiled.codes.numpy(), 'compiled.available.npy': compiled.available.numpy()})
    if set(arrays) != set(spec): raise ValueError('Exact own direct prediction arrays required')
    if sum(value.nbytes + MAX_HEADER_BYTES + 256 for value in arrays.values()) > MAX_ARCHIVE_BYTES:
        raise ValueError('Direct arrays exceed bounded export size')
    metadata = dict(schema=DIRECT_SCHEMA, kind='full_F_direct', direct_architecture=arch,
        direct_architecture_sha256=identity(arch), source_pins=source_pins(),
        preprocessing=dict(gene_ids=list(pp.gene_ids), metadata=pp.metadata, identity=pp.identity,
            global_scale_squared=pp.global_scale_squared), adapt_late=base.encoder.adapt_late, ancestry=ancestry,
        base_prediction_identity=arch['base_prediction_identity'], compiled_empty_identity=compiled.identity,
        prediction_identity=model.prediction_identity(), arrays={}, archive={})
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name, value in sorted(arrays.items()):
            deadline_check(deadline); shape, dtype = _array_spec(spec[name], 'direct save array')
            if list(value.shape) != shape or value.dtype != _DTYPES[dtype] or not np.isfinite(value).all(): raise ValueError('Finite direct array required')
            raw, row = _record(value); metadata['arrays'][name] = row; archive.writestr(name, raw)
    payload = stream.getvalue(); metadata['archive'] = dict(name='state.npz', bytes=len(payload), sha256=_sha(payload))
    metadata['identity'] = identity(metadata); _direct_metadata(metadata); _direct_state(arrays, metadata)
    if model.architecture() != arch or model.prediction_identity() != metadata['prediction_identity']: raise ValueError('Changing direct state during export')
    encoded = canonical(metadata)
    if len(encoded) > MAX_METADATA_BYTES or len(payload) > MAX_ARCHIVE_BYTES: raise ValueError('Direct export exceeds bounds')
    deadline_check(deadline); destination = _plain_path(directory, directory=True); destination.mkdir(exist_ok=False)
    try:
        with (destination / 'state.npz').open('xb') as handle: handle.write(payload)
        deadline_check(deadline)
        with (destination / 'metadata.json').open('xb') as handle: handle.write(encoded)
        deadline_check(deadline)
    except Exception as error: _failure(destination, error, 'direct_export'); raise
    return metadata


def load_full_f_direct_h_only(directory, *, backbone_factory, device='cpu'):
    destination, metadata, arrays, state = preflight_full_f_direct_h_only(directory)
    if not callable(backbone_factory): raise TypeError('Explicit backbone factory required')
    target = torch.device(device)
    if target.type not in ('cpu', 'cuda'): raise ValueError('CPU/CUDA deployment required')
    if preflight_full_f_direct_h_only(destination)[1] != metadata: raise ValueError('Direct leaf changed before factory')
    preprocessing, compiled = state; architecture = metadata['direct_architecture']['base_architecture']; declared = architecture['encoder']
    encoder = NativeImageEncoder(backbone_factory(json.loads(canonical(declared['base_reference']))),
        base_reference=declared['base_reference'], adapt_late=metadata['adapt_late'], device=target)
    if encoder.architecture() != declared: raise ValueError('Direct factory frozen image architecture mismatch')
    encoder.load_selected_state_dict({name[6:-4]: torch.from_numpy(value) for name, value in arrays.items() if name.startswith('image.')})
    base = NativeJointOperatorModel(encoder, preprocessing, config=JointOperatorConfig(**architecture['config']))
    current = {name: value for name, value in base.state_dict().items() if not name.startswith('encoder.')}
    heads = {name[5:-4]: torch.from_numpy(value).to(target) for name, value in arrays.items() if name.startswith('head.')}
    if set(current) != set(heads): raise ValueError('Constructed direct head inventory mismatch')
    for name, value in current.items():
        other = heads[name]
        if value.shape != other.shape or value.dtype != other.dtype or value.device != other.device: raise ValueError('Constructed direct head mismatch')
    with torch.no_grad():
        for name, value in current.items(): value.copy_(heads[name])
    canonical_flags_check(base)
    if base.architecture() != architecture or base.prediction_identity() != compiled.model_identity: raise ValueError('Restored direct base identity mismatch')
    base.install_codes(compiled); base.eval()
    model = FullFDirectPredictor(base, provenance=metadata['direct_architecture']['provenance'])
    if model.architecture() != metadata['direct_architecture'] or model.prediction_identity() != metadata['prediction_identity']:
        raise ValueError('Restored full-F direct identity mismatch')
    return model, metadata


def _recipe(value):
    from .image_views import NativeViewRecipe
    if type(value) is NativeViewRecipe: value = value.metadata()
    value = _plain(value, 'input recipe')
    if NativeViewRecipe(value.get('side_pixels')).metadata() != value: raise ValueError('Exact locked native input recipe required')
    return value, identity(value)


def _shared_model_recipe(base):
    return dict(config={key: value for key, value in base['config'].items() if key != 'mode'},
        encoder=base['encoder'], input_recipe_id=base['input_recipe_id'],
        geometry_feature_names=base['geometry_feature_names'])


def _prepared_leaf(arm_id, directory):
    if arm_id in ARM_IDS[:2]:
        _, metadata, _, _ = _jco._preflight(directory)
        base = metadata['architecture']; prov = metadata['predictor_architecture']['provenance']
        if base['config']['mode'] != ('query' if arm_id == 'jco_query' else 'readout'): raise ValueError('JCO leaf family mismatch')
        operators = metadata['compiled']['operator_ids']
    elif arm_id in ARM_IDS[2:4]:
        _, metadata, _, _ = _control._preflight(directory)
        if metadata['kind'] != arm_id: raise ValueError('Control leaf family mismatch')
        base = metadata['dictionary_architecture']['base_architecture']; prov = metadata['predictor_architecture']['provenance']
        operators = metadata['dictionary_architecture']['operator_ids']
    else:
        _, metadata, _, _ = preflight_full_f_direct_h_only(directory)
        base = metadata['direct_architecture']['base_architecture']; prov = metadata['direct_architecture']['provenance']; operators = []
    return metadata, base, prov, operators


@dataclass(frozen=True)
class PreparedBundle:
    directory: Path
    _manifest_json: str

    @property
    def manifest(self): return json.loads(self._manifest_json)


def preflight_h_only_bundle(directory):
    directory = _plain_path(directory, directory=True)
    if {path.name for path in directory.iterdir()} != {'manifest.json', 'arms'}: raise ValueError('Exact complete bundle inventory required')
    arms = _plain_path(directory / 'arms', directory=True)
    if {path.name for path in arms.iterdir()} != set(ARM_IDS): raise ValueError('All five exact arm leaves required')
    manifest = _read_json(directory / 'manifest.json'); _keys(manifest, _BUNDLE_TOP, 'bundle manifest')
    if (manifest['schema'] != BUNDLE_SCHEMA or manifest['composition_recipe'] != COMPOSITION_RECIPE
            or manifest['scenario_recipe'] != SCENARIO_RECIPE or manifest['complete_predictor'] is not True
            or manifest['identity'] != identity({k: v for k, v in manifest.items() if k != 'identity'})):
        raise ValueError('Complete own bundle schema/recipe/identity required')
    _pins(manifest['source_pins']); _hash(manifest['study_identity'], 'study')
    recipe, recipe_id = _recipe(manifest['input_recipe'])
    if recipe_id != manifest['input_recipe_identity']: raise ValueError('Input recipe identity mismatch')
    genes = _ids(manifest['panel_gene_ids'], 'bundle panel'); common = manifest['common_provenance']
    _keys(common, _COMMON, 'bundle common provenance'); _plain(manifest['ancestry'], 'bundle ancestry')
    if type(manifest['arms']) is not list or len(manifest['arms']) != len(ARM_IDS): raise ValueError('Ordered exact five arm records required')
    shared_model = None
    for arm_id, row in zip(ARM_IDS, manifest['arms']):
        _keys(row, {'arm_id', 'family', 'architecture', 'prediction_identity', 'leaf_schema', 'files'}, 'bundle arm')
        architecture = row['architecture']; _keys(architecture, _HANDLE_ARCH, 'handle architecture')
        provenance = _handle_provenance(architecture['provenance'])
        if (row['arm_id'] != arm_id or row['family'] != arm_id or architecture['arm_id'] != arm_id
                or architecture['family'] != arm_id or architecture['schema'] != HANDLE_SCHEMA
                or architecture['gene_ids'] != list(genes) or architecture['source_pins'] != manifest['source_pins']
                or {key: provenance[key] for key in _COMMON} != common
                or provenance['study_identity'] != manifest['study_identity']
                or architecture['input_recipe_id'] != recipe_id or row['prediction_identity'] != identity(architecture)):
            raise ValueError('Outer arm source/study/recipe/panel/provenance mismatch')
        leaf = _plain_path(arms / arm_id, directory=True); _keys(row['files'], _FILES, 'leaf file pins')
        for name in sorted(_FILES):
            record = row['files'][name]; _keys(record, {'bytes', 'sha256'}, 'leaf file pin')
            limit = MAX_METADATA_BYTES if name == 'metadata.json' else MAX_ARCHIVE_BYTES
            raw = _read_file(leaf / name, limit)
            if len(raw) != record['bytes'] or _sha(raw) != record['sha256']: raise ValueError('Bundle leaf file pin mismatch')
        metadata, base, leaf_provenance, operators = _prepared_leaf(arm_id, leaf)
        actual_model_recipe = _shared_model_recipe(base)
        if shared_model is None: shared_model = actual_model_recipe
        elif actual_model_recipe != shared_model: raise ValueError('Five-arm image/non-mode model recipe mismatch')
        if (row['leaf_schema'] != metadata['schema'] or architecture['leaf_prediction_identity'] != metadata['prediction_identity']
                or architecture['operator_ids'] != operators or base['input_recipe_id'] != recipe_id):
            raise ValueError('Actual leaf identity/operator/input recipe binding mismatch')
        _bind_handle(arm_id, genes, provenance, base, leaf_provenance)
        if arm_id == 'full_F_direct' and metadata['ancestry'] != provenance['fit_ancestry']:
            raise ValueError('Self-contained direct fit ancestry differs from handle')
    return PreparedBundle(directory, canonical(manifest).decode())


class HOnlyBundleWriter:
    """Serial arm export retaining only JSON metadata, never a fitted object."""
    def __init__(self, directory, *, study_identity, input_recipe, deadline=math.inf, ancestry=None):
        deadline_check(deadline); checked_sha(study_identity); recipe, recipe_id = _recipe(input_recipe)
        self._deadline = deadline; self._failed = False; self._finished = False; self._shared_model = None
        self._manifest = dict(schema=BUNDLE_SCHEMA, composition_recipe=COMPOSITION_RECIPE, scenario_recipe=SCENARIO_RECIPE,
            study_identity=study_identity, input_recipe=recipe, input_recipe_identity=recipe_id,
            panel_gene_ids=[], common_provenance={}, source_pins=source_pins(), arms=[],
            ancestry={} if ancestry is None else _plain(ancestry, 'bundle ancestry'), complete_predictor=True)
        self.directory = _plain_path(directory, directory=True); self.directory.mkdir(exist_ok=False)
        try: (self.directory / 'arms').mkdir()
        except Exception as error: self.fail(error, phase='bundle_initialization'); raise

    def fail(self, error, phase='bundle_export'):
        self._failed = True; _failure(self.directory, error, phase)

    def add(self, handle):
        if self._failed or self._finished: raise ValueError('Bundle writer is closed')
        try:
            deadline_check(self._deadline)
            index = len(self._manifest['arms'])
            if index >= len(ARM_IDS) or type(handle) is not FittedArmHandle or handle.arm_id != ARM_IDS[index]:
                raise ValueError('Exact five arms must be exported once in declared order')
            architecture = handle.architecture(); provenance = architecture['provenance']
            model_recipe = _shared_model_recipe(_leaf(handle.arm_id, handle.predictor).architecture())
            common = {key: provenance[key] for key in _COMMON}
            if index == 0:
                self._manifest['panel_gene_ids'] = architecture['gene_ids']; self._manifest['common_provenance'] = common
                self._shared_model = model_recipe
            if (architecture['gene_ids'] != self._manifest['panel_gene_ids']
                    or architecture['input_recipe_id'] != self._manifest['input_recipe_identity']
                    or provenance['study_identity'] != self._manifest['study_identity']
                    or common != self._manifest['common_provenance'] or model_recipe != self._shared_model):
                raise ValueError('Inconsistent five-arm study/panel/image/config/recipe/ancestry')
            leaf = self.directory / 'arms' / handle.arm_id
            if handle.arm_id in ARM_IDS[:2]: metadata = _jco.save_h_only(handle.predictor, leaf, deadline=self._deadline)
            elif handle.arm_id in ARM_IDS[2:4]: metadata = _control.save_h_only(handle.predictor, leaf, deadline=self._deadline)
            else: metadata = save_full_f_direct_h_only(handle.predictor, leaf,
                ancestry=provenance['fit_ancestry'], deadline=self._deadline)
            files = {}
            for name in sorted(_FILES):
                raw = _read_file(leaf / name, MAX_METADATA_BYTES if name == 'metadata.json' else MAX_ARCHIVE_BYTES)
                files[name] = dict(bytes=len(raw), sha256=_sha(raw))
            row = dict(arm_id=handle.arm_id, family=handle.family, architecture=architecture,
                prediction_identity=handle.prediction_identity(), leaf_schema=metadata['schema'], files=files)
            if handle.architecture() != architecture: raise ValueError('Changing handle during serial export')
            # Roundtrip detaches every stored value from caller-owned metadata.
            row = json.loads(canonical(row)); self._manifest['arms'].append(row)
            deadline_check(self._deadline); return json.loads(canonical(row))
        except Exception as error: self.fail(error); raise

    def finish(self):
        if self._failed or self._finished: raise ValueError('Bundle writer is closed')
        try:
            if len(self._manifest['arms']) != len(ARM_IDS): raise ValueError('Incomplete five-arm bundle')
            manifest = json.loads(canonical(self._manifest)); manifest['identity'] = identity(manifest)
            encoded = canonical(manifest)
            if len(encoded) > MAX_METADATA_BYTES: raise ValueError('Bundle metadata exceeds bound')
            deadline_check(self._deadline)
            with (self.directory / 'manifest.json').open('xb') as stream: stream.write(encoded)
            preflight_h_only_bundle(self.directory); deadline_check(self._deadline)
            self._finished = True; return manifest
        except Exception as error: self.fail(error, phase='bundle_finalization'); raise


def save_h_only_bundle(handles, directory, *, study_identity, input_recipe, deadline=math.inf, ancestry=None):
    deadline_check(deadline)
    if type(handles) is dict:
        if set(handles) != set(ARM_IDS): raise ValueError('Exact five handles required')
        handles = tuple(handles[arm] for arm in ARM_IDS)
    else: handles = tuple(handles)
    if len(handles) != len(ARM_IDS) or any(type(handle) is not FittedArmHandle for handle in handles):
        raise TypeError('Five exact uniform handles required')
    writer = HOnlyBundleWriter(directory, study_identity=study_identity, input_recipe=input_recipe, deadline=deadline, ancestry=ancestry)
    for handle in handles: writer.add(handle)
    return writer.finish()


def _construct_handle(prepared, row, *, backbone_factory, device):
    arm_id = row['arm_id']; leaf = prepared.directory / 'arms' / arm_id
    if arm_id in ARM_IDS[:2]: predictor, _ = _jco.load_h_only(leaf, backbone_factory=backbone_factory, device=device)
    elif arm_id in ARM_IDS[2:4]: predictor, _ = _control.load_h_only(leaf, backbone_factory=backbone_factory, device=device)
    else: predictor, _ = load_full_f_direct_h_only(leaf, backbone_factory=backbone_factory, device=device)
    handle = predictor_handle(arm_id, arm_id, predictor, panel_gene_ids=prepared.manifest['panel_gene_ids'],
        provenance=row['architecture']['provenance'])
    if handle.architecture() != row['architecture'] or handle.prediction_identity() != row['prediction_identity']:
        raise ValueError('Restored uniform handle identity mismatch')
    return handle


def load_h_only_arm(directory_or_prepared, arm_id, *, backbone_factory, device='cpu'):
    checked_arm(arm_id)
    previous = directory_or_prepared if type(directory_or_prepared) is PreparedBundle else None
    prepared = preflight_h_only_bundle(previous.directory if previous is not None else directory_or_prepared)
    if previous is not None and previous.manifest != prepared.manifest: raise ValueError('Prepared bundle changed before factory')
    if not callable(backbone_factory): raise TypeError('Explicit caller backbone factory required')
    row = prepared.manifest['arms'][ARM_IDS.index(arm_id)]
    return _construct_handle(prepared, row, backbone_factory=backbone_factory, device=device)


def load_h_only_bundle(directory, *, backbone_factory, device='cpu'):
    prepared = preflight_h_only_bundle(directory)
    if not callable(backbone_factory): raise TypeError('Explicit caller backbone factory required')
    if preflight_h_only_bundle(prepared.directory).manifest != prepared.manifest: raise ValueError('Bundle changed before factory')
    result = []
    for row in prepared.manifest['arms']:
        result.append(_construct_handle(prepared, row, backbone_factory=backbone_factory, device=device))
    return tuple(result)
