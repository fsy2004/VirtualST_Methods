"""Four finite protocol callbacks; no real payload, learner, forward or solve."""
from copy import deepcopy
from src import run_m1_aligned_relation_historical_v1 as entry


def rejected(function, *args):
    try:
        function(*args)
    except ValueError as exc:
        return str(exc)
    raise AssertionError('Required protocol rejection did not occur')


def fixture():
    sha = 'a' * 64
    def pin(path):
        return {'path': path, 'sha256': sha, 'bytes': 10}
    contract = {'software_versions': {'python': '3.12.5', 'numpy': '2.4.6'},
                'inputs': {}, 'row': {}, 'measurement': pin('work/mock/measurement.json')}
    for p in entry.PATIENTS:
        contract['inputs'][p] = {k: pin(f'work/mock/{p}/{k}') for k in ('encoder', 'geometry', 'rna')}
        contract['row'][p] = {k: pin(f'work/mock/{p}/fixed_row.{k}') for k in ('npz', 'json')}
    historical = {f'work/mock/{p}/historical_selected.npz':
                  pin(f'work/mock/{p}/historical_selected.npz') for p in entry.PATIENTS}
    native_path = f'experiments/{entry.KIND}/native_reader_card_v001.json'
    manifest = {'kind': 'EXPLICIT_TINY_METADATA_MOCK', 'synthetic': True}
    caps = {'wall_cap_seconds': 2400, 'cpu_cap_seconds': 1200,
            'memory_cap_bytes': 2 * 1024**3, 'output_cap_bytes': 256 * 1024**2,
            'numerical_call_caps': {'callbacks_started': 103, 'historical_payload_opens': 8}}
    budget = {'kind': 'HISTORICAL_ALIGNED_FRESH_SCIENTIFIC_BUDGET_V1',
              'scientific_assessment_released': True, 'decision': 'MOCK_ONLY_FUTURE_DECISION',
              'experiment_kind': entry.KIND, 'fit_attempt_cap': 103,
              'invocations_max': 1, 'scientific_retries': 0, **caps}
    sources = dict(entry.FROZEN_SOURCES)
    for path in ('PLAN.md', 'USER_RESEARCH_PROMPT.md',
                 'src/run_m1_aligned_relation_historical_v1.py', 'src/m1_historical_row_comparator_v1.py',
                 'manifests/mock_historical.json', 'manifests/mock_native.json', native_path,
                 'protocols/mock_fresh_budget.json'):
        sources[path] = sha
    source_bytes = {p: {'sha256': v, 'bytes': 10} for p, v in sources.items()}
    old = entry.native_inputs(contract)
    selected = {p: {'sha256': v['sha256'], 'bytes': v['bytes']} for p, v in historical.items()}
    inputs = {**old, **selected}
    card = {'kind': entry.RELEASE_KIND, 'experiment_kind': entry.KIND, 'payload_release': True,
            'invocations_max': 1, 'scientific_retries': 0, 'patients': list(entry.PATIENTS),
            'primary_patients': list(entry.PRIMARY_PATIENTS), 'lambda_menu': list(entry.MENU),
            'candidate': entry.CANDIDATE, 'required_rivals': [entry.HISTORICAL_ROW, *entry.FRESH],
            'comparator_interpretation': 'HISTORICAL_REUSE', 'historical_floor': entry.HISTORICAL_FLOOR,
            'score_tolerance': entry.SCORE_TOLERANCE, 'fit_attempt_cap': 103,
            'baseline_fit_attempt_cap': 15, 'correction_fit_attempt_cap': 88,
            'gate': {'relative_mse_reduction': .1, 'strict_wins': 4, 'patients': 6},
            'fresh_budget_sha256': entry.canonical_sha(budget), 'source_locks': sources,
            'source_byte_locks': source_bytes,
            'input_locks': {p: v['sha256'] for p, v in inputs.items()}, 'input_byte_locks': inputs,
            'historical_manifest': 'manifests/mock_historical.json', 'data_contract': 'manifests/mock_native.json',
            'historical_manifest_canonical_sha256': entry.canonical_sha(manifest),
            'data_contract_sha256': entry.canonical_sha(contract), 'native_reader_card': pin(native_path),
            'fresh_budget': 'protocols/mock_fresh_budget.json',
            'software_versions': contract['software_versions'], 'processes_max': 1, 'native_threads_max': 1,
            'native_order_bridge_accepted': True, **caps}
    native = {'kind': entry.NATIVE_RELEASE_KIND, 'experiment_kind': entry.KIND,
              'payload_release': True, 'fit_release': False, 'parent_experiment_kind': entry.KIND,
              'data_contract_sha256': entry.canonical_sha(contract),
              'software_versions': contract['software_versions'],
              'input_locks': {p: v['sha256'] for p, v in old.items()},
              'source_locks': {p: v for p, v in sources.items() if p != native_path}}
    return card, native, contract, manifest, budget, historical


def callback_1_new_budget_and_treatment_identity():
    values = fixture()
    good = entry.validate_protocol_metadata(*values)
    assert len(good['native_inputs']) == 41 and len(good['historical_inputs']) == 8
    bad = deepcopy(values)
    bad[0]['required_rivals'][0] = 'AUDITED_TUNED_ROW'
    alias = rejected(entry.validate_protocol_metadata, *bad)
    bad = deepcopy(values)
    bad[4]['decision'] = 'D144'
    bad[0]['fresh_budget_sha256'] = entry.canonical_sha(bad[4])
    old_budget = rejected(entry.validate_protocol_metadata, *bad)
    return {'positive_bridge': 'PASS', 'old_false_alias_rejected': alias,
            'closed_D144_fit_budget_rejected': old_budget}


def callback_2_native_subcard_and_input_identity():
    values = fixture()
    bad = deepcopy(values)
    bad[0]['native_reader_card']['path'] = 'experiments/M1_ALIGNED_RELATION_REAL_V1/card_v001.json'
    consumed = rejected(entry.validate_protocol_metadata, *bad)
    bad = deepcopy(values)
    bad[1]['source_locks'] = dict(bad[0]['source_locks'])
    self_lock = rejected(entry.validate_protocol_metadata, *bad)
    bad = deepcopy(values)
    name = next(iter(bad[5]))
    bad[0]['input_byte_locks'][name]['sha256'] = 'b' * 64
    bad[0]['input_locks'][name] = 'b' * 64
    substitution = rejected(entry.validate_protocol_metadata, *bad)
    return {'consumed_card_rejected': consumed, 'self_reference_rejected': self_lock,
            'selected_input_substitution_rejected': substitution}


class FakeComparator:
    def __init__(self, certificate, events):
        self.certificate, self.events = certificate, events

    def certify_all(self):
        self.events.append('certify_all')
        return deepcopy(self.certificate)


def certificate():
    # Historical scalar references only; there is no field/truth/operator array.
    errors = dict(zip(entry.PRIMARY_PATIENTS, (.00019697599676579689, .7188623299116803,
                  .001275191683232155, .3308197812555145, .06106777164195666, .2681514671063847)))
    scores = {}
    for p in entry.PATIENTS:
        scores[p] = {'available': p in errors, 'prediction_available': p != 'H1'}
        if p in errors:
            scores[p]['squared_error'] = errors[p]
        else:
            scores[p].update(native_field_available=True, reason='data_defined_primary_unavailable')
    return {'scores': scores, 'available_patients': list(entry.PRIMARY_PATIENTS),
            'mean': entry.HISTORICAL_FLOOR,
            'metadata': {'status': 'MOCK_PROTOCOL_ONLY', 'evaluator_only': True, 'raw_fields_exposed': False}}


def callback_3_pre_engine_rejection():
    events = []
    def factory():
        events.append('engine_constructed')
        return object()
    wrong = certificate()
    wrong['mean'] = .24404049825807758
    floor = rejected(entry.enter_after_certification, FakeComparator(wrong, events), factory)
    assert events == ['certify_all']
    wrong = certificate()
    wrong['scores']['C1']['available'] = True
    available = rejected(entry.enter_after_certification, FakeComparator(wrong, events), factory)
    wrong = certificate()
    wrong['scores']['A1']['raw_field'] = [0.1]
    leaked = rejected(entry.enter_after_certification, FakeComparator(wrong, events), factory)
    assert 'engine_constructed' not in events
    return {'fixed_floor_rejected_before_engine': floor, 'C1_availability_rejected': available,
            'historical_array_receipt_rejected': leaked, 'engine_constructions': 0}


def callback_4_ordered_evaluator_to_engine_boundary():
    events = []
    marker = object()
    def factory():
        events.append('engine_constructed_without_historical_arguments')
        return marker
    rows, certified, engine = entry.enter_after_certification(FakeComparator(certificate(), events), factory)
    assert events == ['certify_all', 'engine_constructed_without_historical_arguments']
    assert tuple(rows) == entry.PATIENTS and engine is marker
    assert tuple(p for p in rows if rows[p]['data_available']) == entry.PRIMARY_PATIENTS
    assert all(tuple(row['arms']) == (entry.HISTORICAL_ROW,) for row in rows.values())
    assert certified['metadata']['raw_fields_exposed'] is False
    return {'ordered_all8_and_V6': 'PASS', 'certification_before_mock_engine': 'PASS',
            'fit_forward_solve_payload_actions': 0, 'source_engine': 'UNCHANGED_BASE_ENGINE_NOT_INVOKED'}


CALLBACKS = (callback_1_new_budget_and_treatment_identity,
             callback_2_native_subcard_and_input_identity,
             callback_3_pre_engine_rejection,
             callback_4_ordered_evaluator_to_engine_boundary)
