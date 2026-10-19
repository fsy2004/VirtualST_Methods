"""Explicit study identities, native fitting admission and separate held truth.

Reported patient labels define conservative model groups; they do not establish
global donor independence. This module opens no original input or held reader.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
import math

import numpy as np
import torch

from virtualst.native_relation_v002.preprocessing import fit_preprocessing
from .contracts import (ARM_IDS, NativeHOnlyBatch, NativeTrainingCase, canonical,
    identity, checked_ids, checked_sha, array_identity, fitting_case_record)

_CASE_SCHEMA = 'virtualst.native_paradigm.case_identity.v001'
_PLAN_SCHEMA = 'virtualst.native_paradigm.study_plan.v001'
_PANEL_SCHEMA = 'virtualst.native_paradigm.common_panel.v001'
_TRUTH_SCHEMA = 'virtualst.native_paradigm.truth.v001'
_ROLES = ('B', 'C', 'HELD')
_PROTOCOL_KEYS = {'assessment_kind', 'aggregation', 'primary_arm', 'comparator_arm',
    'primary_contrast', 'allow_unknown_independence'}


def _label(value, name, *, optional=False):
    if value is None and optional: return None
    if (type(value) is not str or not value or len(value) > 512
            or value.casefold() == 'unknown'):
        raise ValueError('Explicit bounded ' + name + '; unknown IDs must be null plus status')
    return value


def _status(value, name):
    if type(value) is not str or not value or len(value) > 128 or value != value.upper():
        raise ValueError('Explicit bounded ' + name + ' status required')
    return value


def _plain(value):
    raw = canonical(value)
    if len(raw) > 1024 * 1024: raise ValueError('Bounded plain metadata required')
    return json.loads(raw)


class CaseIdentity:
    """Owned ID/status-only case record; role is B, C, or outer HELD."""
    def __init__(self, case_id, patient_id, source_id, *, role, assay_id,
                 native_support_convention, support_ids=(), input_recipe_id=None,
                 slide_id=None, alias_ids=(), split_group_id=None,
                 patient_identity_status='UNKNOWN', source_identity_status='UNKNOWN',
                 global_donor_alias_status='UNKNOWN', adaptive_history_status='UNKNOWN',
                 clinical_join_status='UNKNOWN', pretraining_overlap_status='UNKNOWN'):
        if role not in _ROLES: raise ValueError('Explicit B/C/HELD role required')
        patient = _label(patient_id, 'reported patient ID', optional=True)
        source = _label(source_id, 'source ID', optional=True)
        split = _label(split_group_id, 'conservative split group ID', optional=True)
        patient_status = _status(patient_identity_status, 'patient identity')
        source_status = _status(source_identity_status, 'source identity')
        if patient is None and (patient_status != 'UNKNOWN' or split is None):
            raise ValueError('Unknown patient needs null ID, UNKNOWN status and explicit conservative split group')
        if source is None and source_status != 'UNKNOWN':
            raise ValueError('Null source ID must retain UNKNOWN source identity')
        record = dict(schema=_CASE_SCHEMA, case_id=_label(case_id, 'case ID'), patient_id=patient,
            source_id=source, model_patient_id=patient if patient is not None else split,
            role=role, assay_id=_label(assay_id, 'assay ID'),
            native_support_convention=_label(native_support_convention, 'native support convention'),
            support_ids=list(checked_ids(support_ids, 'support', empty=True)),
            input_recipe_id=None if input_recipe_id is None else checked_sha(input_recipe_id),
            slide_id=_label(slide_id, 'slide ID', optional=True),
            alias_ids=list(checked_ids(alias_ids, 'known alias', empty=True)), split_group_id=split,
            patient_identity_status=patient_status, source_identity_status=source_status,
            global_donor_alias_status=_status(global_donor_alias_status, 'global donor alias'),
            adaptive_history_status=_status(adaptive_history_status, 'adaptive history'),
            clinical_join_status=_status(clinical_join_status, 'clinical join'),
            pretraining_overlap_status=_status(pretraining_overlap_status, 'pretraining overlap'))
        if any(value.casefold() == 'unknown' for value in record['alias_ids']):
            raise ValueError('UNKNOWN cannot be a shared alias group ID')
        self._json = canonical(record).decode(); self._identity = identity(record)

    def metadata(self): return json.loads(self._json)
    def to_jsonable(self): return self.metadata()
    @property
    def identity(self):
        if identity(self.metadata()) != self._identity: raise ValueError('Case metadata changed')
        return self._identity
    @property
    def case_id(self): return self.metadata()['case_id']
    @property
    def patient_id(self): return self.metadata()['patient_id']
    @property
    def model_patient_id(self): return self.metadata()['model_patient_id']
    @property
    def source_id(self): return self.metadata()['source_id']
    @property
    def role(self): return self.metadata()['role']
    @property
    def support_ids(self): return tuple(self.metadata()['support_ids'])
    @property
    def input_recipe_id(self): return self.metadata()['input_recipe_id']
    @property
    def slide_id(self): return self.metadata()['slide_id']
    @property
    def alias_ids(self): return tuple(self.metadata()['alias_ids'])
    @property
    def split_group_id(self): return self.metadata()['split_group_id']
    @property
    def assay_id(self): return self.metadata()['assay_id']
    @property
    def native_support_convention(self): return self.metadata()['native_support_convention']

    @classmethod
    def from_metadata(cls, record):
        if type(record) is not dict or record.get('schema') != _CASE_SCHEMA:
            raise ValueError('Exact case identity metadata required')
        fields = dict(record); fields.pop('schema'); group = fields.pop('model_patient_id', None)
        result = cls(**fields)
        if result.model_patient_id != group or result.metadata() != record:
            raise ValueError('Case model group or exact fields disagree')
        return result


def _components(cases):
    parents = list(range(len(cases))); owners = {}
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]; i = parents[i]
        return i
    for index, case in enumerate(cases):
        keys = [('patient', case.patient_id), ('slide', case.slide_id), ('split', case.split_group_id)]
        keys += [('alias', value) for value in case.alias_ids]
        for key in keys:
            if key[1] is None: continue
            if key in owners: parents[root(index)] = root(owners[key])
            else: owners[key] = index
    groups = {}
    for index, case in enumerate(cases): groups.setdefault(root(index), []).append(case)
    result = []
    for members in groups.values():
        if len({case.role for case in members}) != 1:
            raise ValueError('Known patient/slide/alias/split component crosses B/C/HELD roles')
        if len({case.model_patient_id for case in members}) != 1:
            raise ValueError('Known alias component needs one COMMON model_patient_id; no independent remapping')
        result.append(sorted(case.case_id for case in members))
    return sorted(result)


def _protocol(value, cases):
    if type(value) is not dict or set(value) != _PROTOCOL_KEYS:
        raise ValueError('Exact explicit six-field assessment protocol required; no primary defaults')
    value = _plain(value)
    if (value['assessment_kind'] not in ('CONSTRUCTED', 'ADAPTIVE_DEVELOPMENT', 'CONFIRMATION')
            or value['aggregation'] not in ('CASE', 'PATIENT', 'SOURCE')
            or value['primary_arm'] not in ARM_IDS or value['comparator_arm'] not in ARM_IDS
            or value['primary_arm'] == value['comparator_arm']
            or value['primary_contrast'] not in ('MEAN_CASE_RELATIVE', 'RELATIVE_OF_AGGREGATE')
            or type(value['allow_unknown_independence']) is not bool):
        raise ValueError('Explicit closed assessment/aggregation/arm/contrast protocol required')
    if value['primary_contrast'] == 'MEAN_CASE_RELATIVE' and value['aggregation'] != 'CASE':
        raise ValueError('MEAN_CASE_RELATIVE requires explicit CASE aggregation')
    unknown = []
    for case in cases:
        row = case.metadata()
        if (row['patient_id'] is None or row['source_id'] is None
                or any(row[name] == 'UNKNOWN' for name in ('patient_identity_status',
                    'source_identity_status', 'global_donor_alias_status', 'pretraining_overlap_status'))):
            unknown.append(case.case_id)
    if unknown and (not value['allow_unknown_independence'] or value['assessment_kind'] == 'CONFIRMATION'):
        raise ValueError('UNKNOWN independence is unsupported by this assessment protocol')
    if value['assessment_kind'] == 'CONFIRMATION':
        if value['allow_unknown_independence']:
            raise ValueError('CONFIRMATION cannot allow unknown independence')
        if any(case.metadata()['adaptive_history_status'] not in ('UNTOUCHED', 'PROSPECTIVELY_HELD')
                for case in cases):
            raise ValueError('CONFIRMATION rejects unknown or adaptively reused cases')
    return value


class NativeStudyPlan:
    """Pure metadata plan; no original truth reader or payload is retained."""
    def __init__(self, case_identities, *, study_id, protocol=None):
        if type(case_identities) not in (tuple, list) or not case_identities:
            raise TypeError('Ordered case identity records required')
        if any(type(case) is not CaseIdentity for case in case_identities):
            raise TypeError('Exact CaseIdentity records required')
        cases = tuple(CaseIdentity.from_metadata(case.metadata()) for case in case_identities)
        checked_ids([case.case_id for case in cases], 'study case')
        if any(not case.support_ids or case.input_recipe_id is None for case in cases):
            raise ValueError('Every original case needs exact support order and input recipe identity')
        if len({case.input_recipe_id for case in cases}) != 1:
            raise ValueError('Every study H input must share the exact image recipe')
        if len({(case.assay_id, case.native_support_convention) for case in cases}) != 1:
            raise ValueError('Explicit common assay/native support convention required')
        components = _components(cases)
        B = {case.model_patient_id for case in cases if case.role == 'B'}
        C = {case.model_patient_id for case in cases if case.role == 'C'}
        held = {case.model_patient_id for case in cases if case.role == 'HELD'}
        if B & C or (B | C) & held:
            raise ValueError('Original conservative model groups must be disjoint in B/C/HELD')
        if len(B) < 2 or not C or len(B | C) < 3:
            raise ValueError('Complete core five requires F>=3 groups, B>=2 and nonempty C')
        self._cases = cases
        record = dict(schema=_PLAN_SCHEMA, study_id=_label(study_id, 'study ID'),
            cases=[case.metadata() for case in cases], protocol=_protocol(protocol, cases),
            known_components=components)
        self._json = canonical(record).decode(); self._identity = identity(record)

    def metadata(self): return json.loads(self._json)
    def to_jsonable(self): return self.metadata()
    @property
    def identity(self):
        if identity(self.metadata()) != self._identity: raise ValueError('Study metadata changed')
        return self._identity
    @property
    def protocol(self): return self.metadata()['protocol']
    @property
    def study_id(self): return self.metadata()['study_id']
    @property
    def cases(self): return tuple(self.case(case_id) for case_id in self.case_ids)
    @property
    def input_recipe_id(self): return self._cases[0].input_recipe_id
    @property
    def case_ids(self): return tuple(case.case_id for case in self._cases)
    def _roster(self, roles): return tuple(case.case_id for case in self._cases if case.role in roles)
    def _patients(self, roles): return tuple(sorted({case.model_patient_id for case in self._cases if case.role in roles}))
    @property
    def F_case_ids(self): return self._roster(('B', 'C'))
    @property
    def B_case_ids(self): return self._roster(('B',))
    @property
    def C_case_ids(self): return self._roster(('C',))
    @property
    def held_case_ids(self): return self._roster(('HELD',))
    @property
    def F_patient_ids(self): return self._patients(('B', 'C'))
    @property
    def B_patient_ids(self): return self._patients(('B',))
    @property
    def C_patient_ids(self): return self._patients(('C',))
    @property
    def held_patient_ids(self): return self._patients(('HELD',))
    def case(self, case_id):
        for case in self._cases:
            if case.case_id == case_id: return CaseIdentity.from_metadata(case.metadata())
        raise ValueError('Unknown study case ID')

    @classmethod
    def from_metadata(cls, record):
        if (type(record) is not dict or set(record) != {'schema', 'study_id', 'cases', 'protocol', 'known_components'}
                or record['schema'] != _PLAN_SCHEMA or type(record['cases']) is not list):
            raise ValueError('Exact plain study plan metadata required')
        result = cls([CaseIdentity.from_metadata(case) for case in record['cases']],
            study_id=record['study_id'], protocol=record['protocol'])
        if result.metadata() != record: raise ValueError('Study components or original metadata disagree')
        return result


def _check_H(case, image):
    if type(image) is not NativeHOnlyBatch: raise TypeError('H-only NativeHOnlyBatch required, without targets')
    image.validate()
    if (image.case_id != case.case_id or image.patient_id != case.model_patient_id
            or image.support_ids != case.support_ids or image.input_recipe_id != case.input_recipe_id):
        raise ValueError('Original case/model-patient/support/input-recipe identity changed')
    if (image.geometry_feature_names != ('log_native_mass', 'valid_fraction')
            or bool((image.geometry[:, 1] <= 0).any()) or bool((image.geometry[:, 1] > 1).any())
            or not torch.allclose(image.native_weights.sum(1),
                torch.ones(image.n_supports, dtype=torch.float64), atol=1e-12, rtol=0)):
        raise ValueError('Exact clipped-average image geometry names, valid fraction and unit bag mass required')


def _ordered_inputs(values, expected_ids, label):
    if isinstance(values, Mapping):
        if set(values) != set(expected_ids): raise ValueError('Exact original ' + label + ' roster required')
        rows = tuple(values[key] for key in expected_ids)
        if any(getattr(row, 'case_id', None) != key for key, row in zip(expected_ids, rows)):
            raise ValueError('Mapping key and actual case identity differ')
        return rows
    if type(values) not in (tuple, list): raise TypeError('Ordered ' + label + ' inputs required')
    lookup = {getattr(row, 'case_id', None): row for row in values}
    if len(lookup) != len(values) or set(lookup) != set(expected_ids):
        raise ValueError('Exact original ' + label + ' roster without held/duplicate/missing cases required')
    return tuple(lookup[key] for key in expected_ids)


def admit_fitting_cases(plan, F_cases):
    if type(plan) is not NativeStudyPlan: raise TypeError('Exact NativeStudyPlan required')
    plan.identity
    rows = _ordered_inputs(F_cases, plan.F_case_ids, 'F fitting')
    for row in rows:
        if type(row) is not NativeTrainingCase: raise TypeError('Separate NativeTrainingCase fitting objects required')
        row.validate(); _check_H(plan.case(row.case_id), row.image)
        values = row.counts[row.observed]
        if bool((values != values.floor()).any()): raise ValueError('Original native observed counts must be integer')
    return rows


def admit_held_inputs(plan, H_batches):
    if type(plan) is not NativeStudyPlan: raise TypeError('Exact NativeStudyPlan required')
    plan.identity
    rows = _ordered_inputs(H_batches, plan.held_case_ids, 'HELD H-only')
    for row in rows: _check_H(plan.case(row.case_id), row)
    return rows


class TrainingPopulation:
    """Original fitting objects and an owned original-B common-panel receipt."""
    def __init__(self, plan, F_cases, panel_metadata):
        self._plan = plan; self._F = tuple(F_cases)
        self._panel_json = canonical(panel_metadata).decode()
        self._records = [fitting_case_record(case) for case in self._F]
        self._identity = identity(dict(study_identity=plan.identity, original_F=self._records,
            panel=panel_metadata))
    @property
    def F_cases(self): return self._F
    @property
    def B_cases(self): return tuple(case for case in self._F if case.case_id in self._plan.B_case_ids)
    @property
    def C_cases(self): return tuple(case for case in self._F if case.case_id in self._plan.C_case_ids)
    @property
    def study_identity(self): return self._plan.identity
    @property
    def panel_metadata(self): return json.loads(self._panel_json)
    @property
    def panel_gene_ids(self): return tuple(self.panel_metadata['gene_ids'])
    @property
    def panel_identity(self): return identity(self.panel_metadata)
    @property
    def original_F_records(self): return _plain(self._records)
    @property
    def identity(self):
        current = [fitting_case_record(case) for case in self._F]
        if current != self._records: raise ValueError('Original fitting population changed')
        return self._identity


def bind_training_population(plan, F_cases, *, panel_size):
    """Validate original F, then fit the unchanged panel rule on B only.

    Original F domain validation is not a claim that no C input was accessed.
    Panel selection and every panel statistic below use original B alone.
    """
    rows = admit_fitting_cases(plan, F_cases)
    B = tuple(case for case in rows if case.case_id in plan.B_case_ids)
    pp = fit_preprocessing(B, panel_size=panel_size)
    record = dict(schema=_PANEL_SCHEMA, study_identity=plan.identity,
        gene_ids=list(pp.gene_ids), panel_B_patient_ids=list(plan.B_patient_ids),
        panel_B_case_ids=list(plan.B_case_ids), preprocessing_identity=pp.identity,
        preprocessing_metadata=pp.metadata,
        rule='accepted_original_B_patient_equal_mean_rank_gene_id_tie_v001')
    return TrainingPopulation(plan, rows, record)


def validate_native_truth(Y, M, *, support_ids, gene_ids, require_observed=True):
    """Separate post-seal truth-domain check; opens no original source."""
    supports, genes = checked_ids(support_ids, 'truth support'), checked_ids(gene_ids, 'truth gene')
    shape = (len(supports), len(genes))
    if (type(Y) is not np.ndarray or Y.dtype != np.dtype('float64') or Y.shape != shape
            or type(M) is not np.ndarray or M.dtype != np.dtype('bool') or M.shape != shape):
        raise ValueError('Exact CPU numpy float64 truth and bool mask with declared axes required')
    if type(require_observed) is not bool: raise ValueError('Explicit truth observation requirement required')
    observed = Y[M]
    if (not np.array_equal(np.isnan(Y), ~M) or not np.isfinite(observed).all()
            or np.any(observed < 0) or np.any(observed != np.floor(observed))
            or require_observed and not M.any()):
        raise ValueError('Observed native integer counts including zero; NaN exactly off mask and nonempty held truth required')
    return np.array(Y, order='C', copy=True), np.array(M, order='C', copy=True)


class NativeTruth:
    """Owned truth arrays, constructed by the evaluator only after its seal."""
    def __init__(self, Y, M, *, case_id, support_ids, gene_ids, source_id=None):
        self._Y, self._M = validate_native_truth(Y, M, support_ids=support_ids, gene_ids=gene_ids)
        self._metadata = dict(schema=_TRUTH_SCHEMA, case_id=_label(case_id, 'truth case ID'),
            support_ids=list(checked_ids(support_ids, 'truth support')),
            gene_ids=list(checked_ids(gene_ids, 'truth gene')),
            source_id=_label(source_id, 'truth source', optional=True),
            counts=array_identity(self._Y), observed=array_identity(self._M))
        self._identity = identity(self._metadata)
    @property
    def Y(self): return self._Y.copy()
    @property
    def M(self): return self._M.copy()
    @property
    def case_id(self): return self._metadata['case_id']
    @property
    def source_id(self): return self._metadata['source_id']
    @property
    def support_ids(self): return tuple(self._metadata['support_ids'])
    @property
    def gene_ids(self): return tuple(self._metadata['gene_ids'])
    def metadata(self): return _plain(self._metadata)
    def to_jsonable(self): return self.metadata()
    @property
    def identity(self):
        if (array_identity(self._Y) != self._metadata['counts']
                or array_identity(self._M) != self._metadata['observed']
                or identity(self._metadata) != self._identity):
            raise ValueError('Owned truth changed')
        return self._identity
