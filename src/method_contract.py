"""Declared source/fit/deployment boundaries for the B05 numerical prototypes.

This validates a supplied lineage graph; it cannot establish biological identity,
prove a submitted feature was derived only from H&E, or audit external pretraining.
Unknown identities remain in source manifests but cannot enter this runnable API.
"""
from collections import defaultdict

ROLES = {'train', 'selection', 'calibration', 'development_test', 'sealed_confirmation'}
KINDS = {'fixed_rule', 'external', 'train_fit', 'selection_fit', 'calibration_fit'}
MODEL_INPUTS = {'image_features', 'coordinates_um', 'image_context'}
PAYLOAD_KEYS = MODEL_INPUTS | {'record_ids', 'section_ids'}
UNKNOWN = {'', 'unknown', 'not_audited', 'none', 'null', 'nan', 'unresolved', 'na', 'n/a', 'unk', '?'}


def _name(value, label):
    if not isinstance(value, str) or value.strip().lower() in UNKNOWN or value != value.strip():
        raise ValueError(f'{label} must be an explicit nonempty identifier')
    return value


def _names(values, label):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f'{label} must be an explicit list')
    result = [_name(v, label) for v in values]
    if len(result) != len(set(result)):
        raise ValueError(f'duplicate {label}')
    return result


def validate_inference_payload(payload):
    """Reject extra keys rather than silently dropping target-RNA-derived inputs."""
    if not isinstance(payload, dict) or 'image_features' not in payload:
        raise ValueError('image_features is required for this inference API')
    unknown = set(payload) - PAYLOAD_KEYS
    if unknown:
        raise ValueError('undeclared inference inputs: ' + ', '.join(sorted(unknown)))
    for key in ('record_ids', 'section_ids'):
        if key in payload:
            # Repeated section IDs are expected at spot level.
            if not isinstance(payload[key], (list, tuple)):
                raise ValueError(f'{key} must be a list')
            for value in payload[key]:
                _name(value, key)
    return {'accepted_keys': sorted(payload), 'scope': 'key contract only; array checks occur in numerical APIs'}


def fit_row_groups(contract, artifact_id, row_record_ids):
    """Bind numerical rows to the declared section records before calling fit.

    Repeated record IDs represent multiple spots of that section. Every declared
    fit record must contribute and no undeclared record may enter the fit. The
    caller must keep these IDs aligned to the actual arrays; this is no sandbox.
    """
    audit_contract(contract)
    _name(artifact_id, 'artifact_id')
    if not isinstance(row_record_ids, (list, tuple)) or not row_record_ids:
        raise ValueError('nonempty row_record_ids required')
    for rid in row_record_ids:
        _name(rid, 'row_record_id')
    nodes = {a['artifact_id']: a for a in contract['artifacts']}
    if artifact_id not in nodes:
        raise ValueError('unknown fitted artifact')
    if set(row_record_ids) != set(nodes[artifact_id]['fit_record_ids']):
        raise ValueError('numerical row records differ from declared fit records')
    by_id = {r['record_id']: r for r in contract['records']}
    return [by_id[rid]['source_group'] for rid in row_record_ids]


def audit_contract(contract):
    """Validate one frozen fold's supplied canonical source and artifact lineage.

    source_group is the pre-audited cross-accession patient key. Neither this
    function nor a model may infer that key from section names or image hashes.
    A different inner fold requires a newly audited contract, including nuisance
    fits. This routine reads metadata only and does not access any labels.
    """
    if not isinstance(contract, dict):
        raise ValueError('contract must be a mapping')
    records = contract.get('records')
    artifacts = contract.get('artifacts')
    if not isinstance(records, list) or not records or not isinstance(artifacts, list) or not artifacts:
        raise ValueError('nonempty records and artifacts are required')
    by_id, source_mapping, section_mapping, group_roles = {}, {}, {}, {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError('record must be a mapping')
        rid = _name(row.get('record_id'), 'record_id')
        if rid in by_id:
            raise ValueError('duplicate record_id')
        patient = row.get('source_patient')
        if not isinstance(patient, str) or patient.strip().lower() in UNKNOWN:
            raise ValueError('unknown patient cannot enter a runnable fold; preserve it in the source manifest')
        _name(patient, 'source_patient')
        accession = _name(row.get('source_accession'), 'source_accession')
        group = _name(row.get('source_group'), 'source_group')
        section = _name(row.get('section_id'), 'section_id')
        _name(row.get('identity_evidence'), 'identity_evidence')
        role = row.get('role')
        if role not in ROLES:
            raise ValueError('unknown record role')
        source_key = (accession, patient)
        if source_key in source_mapping and source_mapping[source_key] != group:
            raise ValueError('source patient mapping changed across records')
        source_mapping[source_key] = group
        section_key = (accession, section)
        if section_key in section_mapping and section_mapping[section_key] != group:
            raise ValueError('section mapping conflicts with patient identity')
        if section_key in section_mapping:
            raise ValueError('duplicate source section under record aliases; deduplicate before fitting')
        section_mapping[section_key] = group
        if group in group_roles and group_roles[group] != role:
            raise ValueError('source group crosses fold roles: ' + group)
        group_roles[group] = role
        by_id[rid] = row

    nodes = {}
    for node in artifacts:
        if not isinstance(node, dict):
            raise ValueError('artifact must be a mapping')
        aid = _name(node.get('artifact_id'), 'artifact_id')
        if aid in nodes:
            raise ValueError('duplicate artifact_id')
        kind = node.get('kind')
        if kind not in KINDS:
            raise ValueError('unknown artifact kind')
        fitted = _names(node.get('fit_record_ids'), 'fit_record_ids')
        dependencies = _names(node.get('dependencies'), 'dependencies')
        inputs = _names(node.get('inference_inputs'), 'inference_inputs')
        if set(inputs) - MODEL_INPUTS:
            raise ValueError('forbidden inference inputs in artifact: ' + aid)
        if any(rid not in by_id for rid in fitted):
            raise ValueError('fit refers to unknown record')
        if kind in ('fixed_rule', 'external'):
            if fitted:
                raise ValueError('fixed/external artifact cannot hide a local fitted operation')
        else:
            expected = kind.removesuffix('_fit')
            if not fitted or any(by_id[rid]['role'] != expected for rid in fitted):
                raise ValueError('artifact fit role violates this fold: ' + aid)
        if kind == 'external':
            _name(node.get('external_source_version'), 'external_source_version')
            if node.get('pretraining_overlap') not in {'confirmed_no_overlap', 'confirmed_overlap', 'unknown'}:
                raise ValueError('external pretraining overlap must be explicit; unknown is allowed')
        nodes[aid] = dict(kind=kind, dependencies=dependencies, source=node)

    active, done = set(), {}
    def ancestors(aid):
        if aid not in nodes:
            raise ValueError('unknown artifact dependency: ' + aid)
        if aid in active:
            raise ValueError('artifact dependency cycle')
        if aid in done:
            return done[aid]
        active.add(aid)
        found = {aid}
        for dep in nodes[aid]['dependencies']:
            found.update(ancestors(dep))
        active.remove(aid)
        done[aid] = found
        return found
    for aid in nodes:
        ancestors(aid)
    prediction = _name(contract.get('prediction_artifact'), 'prediction_artifact')
    pred_nodes = ancestors(prediction)
    if any(nodes[a]['kind'] == 'calibration_fit' for a in pred_nodes):
        raise ValueError('prediction has a hidden calibration dependency')
    calibration = contract.get('calibration_artifact')
    if calibration is not None:
        _name(calibration, 'calibration_artifact')
        ancestors(calibration)
        if nodes[calibration]['kind'] != 'calibration_fit':
            raise ValueError('calibration root must identify its calibration fit')
        if prediction not in ancestors(calibration):
            raise ValueError('calibration must declare the exact predictor dependency')
    by_role = defaultdict(list)
    for group, role in group_roles.items():
        by_role[role].append(group)
    return {
        'status': 'declared_contract_passed',
        'record_count': len(records),
        'source_groups_by_role': {role: sorted(groups) for role, groups in sorted(by_role.items())},
        'prediction_lineage': sorted(pred_nodes),
        'external_overlap': {a: n['source']['pretraining_overlap'] for a,n in nodes.items() if n['kind']=='external'},
        'scope': 'declared identity/fit/dependency boundaries only; not proof of data independence or biological validity'
    }
