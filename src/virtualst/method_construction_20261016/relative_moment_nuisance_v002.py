"""Check original RNA support exclusion before the immutable v001 nuisance fit.

Physical keys are (training_truth.input_id, original native support_id). Callers
must retain canonical RNA-origin identities across H/section views: view-local
renaming is not an origin mapping. These are checked provenance declarations;
the guard cannot certify unknown aliases, independence or real-data validity.
One RNA input may supply disjoint original support blocks in buffer mode.
Independent-field mode retains the stricter prohibition on a shared RNA input.

This entry remains constructed-only. The historical v001 buffer entry does not
perform this physical-RNA check and must not be used as the safe entry point.
"""
from __future__ import annotations

from collections.abc import Mapping
from time import perf_counter

import numpy as np

from .relative_moment_v001.contract import RawMomentSection
from .relative_moment_v001.nuisance import (
    PairMarginArtifact, PredeterminedFoldPlan, fit_nuisance as _base_fit_nuisance)
from .h_only_arrangement_v001.utils import array_hash, digest, frozen, plain

GUARD_KEY = 'rna_physical_support_guard_v002'
_COST_KEY = 'rna_physical_support_guard_seconds'
_SCHEMA = 'relative_rna_physical_support_guard.v002'


def _seal(receipt):
    receipt = dict(receipt)
    receipt['identity'] = digest(receipt)
    return frozen(receipt)


def _fail(message, receipt):
    error = ValueError(message)
    error.receipt = _seal(dict(receipt, status='REJECTED_BEFORE_BASE_FIT', reason=message))
    raise error


def validate_rna_support_exclusion(records, plan):
    """Pure H/ID/ancestry validation, with an immutable exact binding receipt.

For a record with several declared truth inputs, every support is conservatively
paired with every truth input. A finer per-support origin map is unavailable in
v001; this guard does not invent one. No counts are used to choose exclusions.
Physical-overlap ValueErrors carry a frozen ``.receipt``; no fitter is called.
"""
    if type(plan) is not PredeterminedFoldPlan:
        raise TypeError('Exact predetermined v001 H/ID fold plan required')
    plan.validate_binding()
    if plan.identity != digest(plan.metadata()):
        raise ValueError('Predetermined fold metadata no longer matches its exact plan identity')
    records = tuple(records)
    if not records or any(type(r) is not RawMomentSection for r in records):
        raise TypeError('Exact nonempty raw moment record sequence required')
    bank = {r.section_id: r for r in records}
    if len(bank) != len(records) or set(bank) != set(plan.images):
        raise ValueError('Guard requires the complete exact original section bank')
    truth = {}
    bindings = []
    for record in records:
        record.validate_binding()
        key = record.section_id
        if (record.image.identity != plan.images[key].identity
                or not np.array_equal(record.edge_pairs, plan.edge_pairs[key])):
            raise ValueError('Guard record H/edge binding differs from the predetermined plan')
        truth[key] = frozenset(a.input_id for a in record.input_ancestry
                               if a.modality == 'training_truth')
        if not truth[key]:
            raise ValueError('Each raw record must declare its original RNA input identity')
        bindings.append({'section_id': key, 'source_group': record.source_group,
            'record_identity': record.identity, 'H_identity': record.image.identity,
            'H_input_identity': record.image.input_identity,
            'original_support_catalogue_hash': digest(record.image.support_ids),
            'original_support_count': len(record.image.support_ids),
            'edge_pairs_hash': array_hash(record.edge_pairs), 'edge_count': len(record.edge_pairs),
            'training_truth_input_ids': sorted(truth[key])})
    receipt = {'schema': _SCHEMA, 'status': 'PASSED_DECLARED_ORIGIN_EXCLUSION',
        'plan_identity': plan.identity, 'policy_id': plan.policy_id,
        'record_bindings': bindings, 'record_count': len(records),
        'physical_key_rule': '(training_truth.input_id, original native support_id)',
        'multiple_truth_inputs_rule': 'conservative Cartesian product of declared RNA inputs and record supports',
        'provenance_boundary': 'Canonical physical RNA input/support IDs are caller declarations; mutable view names are invalid origins. Unknown aliases and independence are not certified.',
        'folds': []}

    def endpoints(refs):
        return {(key, bank[key].image.support_ids[int(i)])
                for key, edge in refs for i in bank[key].edge_pairs[edge]}

    def physical(supports):
        return {(input_id, support_id) for key, support_id in supports for input_id in truth[key]}

    def fingerprint(keys):
        return {'unique_physical_key_count': len(keys), 'physical_key_hash': digest(sorted(keys))}

    for fold in plan.folds:
        train_endpoints = endpoints(fold.train_refs)
        score_endpoints = endpoints(fold.score_refs)
        buffer_supports = set(fold.excluded_support_ids)
        train_keys = physical(train_endpoints)
        score_keys = physical(score_endpoints)
        buffer_keys = physical(buffer_supports)
        score_overlap = train_keys & score_keys
        buffer_overlap = train_keys & buffer_keys
        train_inputs = {i for key, _ in fold.train_refs for i in truth[key]}
        score_inputs = {i for key, _ in fold.score_refs for i in truth[key]}
        fold_receipt = {'fold_id': fold.fold_id, 'independence_kind': fold.independence_kind,
            'train_edge_ref_count': len(fold.train_refs), 'score_edge_ref_count': len(fold.score_refs),
            'train_endpoint_ref_count': len(train_endpoints), 'score_endpoint_ref_count': len(score_endpoints),
            'declared_buffer_support_ref_count': len(buffer_supports),
            'train': fingerprint(train_keys), 'score': fingerprint(score_keys), 'buffer': fingerprint(buffer_keys),
            'train_score_overlap': fingerprint(score_overlap), 'train_buffer_overlap': fingerprint(buffer_overlap),
            'shared_train_score_RNA_input_count': len(train_inputs & score_inputs),
            'shared_train_score_RNA_input_hash': digest(sorted(train_inputs & score_inputs))}
        receipt['folds'].append(fold_receipt)
        if score_overlap or buffer_overlap:
            _fail('RNA physical supports cross the scored/buffer exclusion boundary in fold '
                  + fold.fold_id + ': score=' + str(len(score_overlap))
                  + ', buffer=' + str(len(buffer_overlap)), receipt)
        if fold.independence_kind == 'independent_fields' and train_inputs & score_inputs:
            _fail('Independent-field folds cannot share an original RNA input, even on disjoint supports', receipt)
    return _seal(receipt)


def validate_guard_receipt(receipt, records, plan):
    """Reject stale, altered or foreign persisted guard/plan/record bindings."""
    if not isinstance(receipt, Mapping):
        raise TypeError('A persisted physical-support guard receipt is required')
    actual = plain(receipt)
    identity = actual.pop('identity', None)
    if identity != digest(actual):
        raise ValueError('RNA support guard receipt integrity mismatch')
    expected = validate_rna_support_exclusion(records, plan)
    if plain(receipt) != plain(expected):
        raise ValueError('RNA support guard receipt belongs to different plan/records/physical origins')
    return expected


def fit_nuisance_safe(records, plan, *, scaler, allowed_fit_sources, held_sources=(),
                      options=None, evidence_kind='constructed'):
    """Guard first, then use the unchanged engine and copy its immutable result.

The guard has no fit/model/optimizer side effects. All v001 fitter checks,
including its constructed-only boundary, remain applicable after this guard.
The returned artifact keeps the original margins/models/status/cost fields and
adds the bound guard receipt plus separately charged guard wall time.
"""
    if evidence_kind != 'constructed':
        raise ValueError('v002 remains constructed-only; no actual-data fit is released')
    records = tuple(records)
    started = perf_counter()
    guard = validate_rna_support_exclusion(records, plan)
    seconds = perf_counter() - started
    artifact = _base_fit_nuisance(records, plan, scaler=scaler,
        allowed_fit_sources=allowed_fit_sources, held_sources=held_sources,
        options=options, evidence_kind=evidence_kind)
    if type(artifact) is not PairMarginArtifact:
        raise TypeError('Unchanged v001 fitter must return an exact PairMarginArtifact')
    info, cost = plain(artifact.fit_info), plain(artifact.cost)
    if GUARD_KEY in info or _COST_KEY in cost:
        raise ValueError('Base artifact already contains a foreign or duplicate v002 guard')
    info[GUARD_KEY] = plain(guard)
    cost[_COST_KEY] = seconds
    return PairMarginArtifact(artifact.status, artifact.margins, artifact.models, cost, info)


fit_nuisance = fit_nuisance_safe
