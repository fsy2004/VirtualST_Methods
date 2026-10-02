"""Prospective historical-ROW assessment entry, without a present fit release.

The accepted learner and Engine remain byte-for-byte frozen. This entry changes
only comparator treatment identity and the independently gated input bridge.
Importing this file neither opens data nor constructs a learner/Engine.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import run_m1_aligned_relation_real_v2 as Base

KIND = 'M1_ALIGNED_RELATION_HISTORICAL_ASSESSMENT_V1'
RELEASE_KIND = 'ALIGNED_RELATION_HISTORICAL_NEW_CARD_RELEASE_V1'
NATIVE_RELEASE_KIND = 'ALIGNED_RELATION_NEW_CARD_RELEASE_V1'
HISTORICAL_ROW = 'HISTORICAL_SELECTED_SOFT_ROW'
PATIENTS, PRIMARY_PATIENTS = Base.PATIENTS, Base.PRIMARY_PATIENTS
CANDIDATE, FRESH, MENU = Base.CANDIDATE, Base.FRESH, Base.MENU
HISTORICAL_FLOOR = .23006225293258906
SCORE_TOLERANCE = 1e-14
FROZEN_SOURCES = {
    'src/m1_aligned_relation_v2.py': '67a150f487ff5e55724cb6ce81216ff51b23e2cf7c18c99d03968750af96edc0',
    'src/m1_aligned_relation_data_v1.py': 'baa03e13d17d39f1c7bb53b2ec819a4e2120b99bbb0f22c8da58045e761641b4',
    'src/run_m1_aligned_relation_real_v2.py': 'c79e15a563e8ebbec8f598becd8889b0e18ed694258d2c6cb3a77eb1d5e1c0d5',
}


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def _tables(card):
    for prefix in ('source', 'input'):
        table = card[prefix + '_byte_locks']
        if card[prefix + '_locks'] != {p: v['sha256'] for p, v in table.items()}:
            raise ValueError('SHA and byte lock tables disagree: ' + prefix)
        for name, lock in table.items():
            p = Path(name)
            if (p.is_absolute() or '..' in p.parts or
                    type(lock['bytes']) is not int or lock['bytes'] < 1 or
                    len(lock['sha256']) != 64 or
                    any(c not in '0123456789abcdef' for c in lock['sha256'])):
                raise ValueError('Confined positive byte lock required')


def native_inputs(contract):
    """Pure projection of the unchanged native contract's 41 input pins."""
    pins = {}
    for entry in contract['inputs'].values():
        for key in ('encoder', 'geometry', 'rna'):
            v = entry[key]
            pins[v['path']] = {'sha256': v['sha256'], 'bytes': v['bytes']}
    for entry in contract['row'].values():
        for key in ('npz', 'json'):
            v = entry[key]
            pins[v['path']] = {'sha256': v['sha256'], 'bytes': v['bytes']}
    v = contract['measurement']
    pins[v['path']] = {'sha256': v['sha256'], 'bytes': v['bytes']}
    return pins


def validate_protocol_metadata(card, native_card, contract, manifest, budget,
                               historical_inputs):
    """Metadata-only new-entry validation; no file, payload, model or solver.

    historical_inputs is the adapter's eight original selected-field triples,
    independently derived from the canonical, source-locked manifest.
    """
    if (card['kind'] != RELEASE_KIND or card['experiment_kind'] != KIND or
            card['payload_release'] is not True or card['invocations_max'] != 1 or
            card['scientific_retries'] != 0 or tuple(card['patients']) != PATIENTS or
            tuple(card['primary_patients']) != PRIMARY_PATIENTS or
            tuple(card['lambda_menu']) != MENU or card['candidate'] != CANDIDATE or
            tuple(card['required_rivals']) != (HISTORICAL_ROW,) + FRESH or
            card['comparator_interpretation'] != 'HISTORICAL_REUSE' or
            card['historical_floor'] != HISTORICAL_FLOOR or
            card['score_tolerance'] != SCORE_TOLERANCE or
            card['fit_attempt_cap'] != 103 or card['baseline_fit_attempt_cap'] != 15 or
            card['correction_fit_attempt_cap'] != 88 or
            card['gate'] != {'relative_mse_reduction': .1, 'strict_wins': 4, 'patients': 6}):
        raise ValueError('New treatment/unchanged roles, menu, schedule or gate missing')
    # D144 authorizes protocol work only. The old 103/37 numbers are closed.
    if (budget.get('kind') != 'HISTORICAL_ALIGNED_FRESH_SCIENTIFIC_BUDGET_V1' or
            budget.get('scientific_assessment_released') is not True or
            budget.get('decision') in (None, 'D141', 'D142', 'D143', 'D144') or
            budget.get('experiment_kind') != KIND or
            budget.get('fit_attempt_cap') != 103 or budget.get('invocations_max') != 1 or
            budget.get('scientific_retries') != 0 or
            card['fresh_budget_sha256'] != canonical_sha(budget)):
        raise ValueError('A separately prospective fresh scientific budget is required')
    _tables(card)
    if any(card['source_locks'].get(p) != sha for p, sha in FROZEN_SOURCES.items()):
        raise ValueError('Frozen learner/data/Engine identity changed')
    mandatory = {'PLAN.md', 'USER_RESEARCH_PROMPT.md',
                 'src/run_m1_aligned_relation_historical_v1.py',
                 'src/m1_historical_row_comparator_v1.py',
                 card['historical_manifest'], card['data_contract'],
                 card['native_reader_card']['path'], card['fresh_budget']}
    if not mandatory.issubset(card['source_locks']):
        raise ValueError('New source/manifest/subcard/budget must be source-locked')
    if (card['software_versions'] != contract['software_versions'] or
            card['data_contract_sha256'] != canonical_sha(contract) or
            card['historical_manifest_canonical_sha256'] != canonical_sha(manifest)):
        raise ValueError('Canonical data or historical treatment identity changed')
    old_inputs = native_inputs(contract)
    selected = {p: {'sha256': v['sha256'], 'bytes': v['bytes']}
                for p, v in historical_inputs.items()}
    if len(old_inputs) != 41 or len(selected) != 8 or set(old_inputs) & set(selected):
        raise ValueError('Distinct native41 and original historical selected8 required')
    if card['input_byte_locks'] != {**old_inputs, **selected}:
        raise ValueError('Exact native and selected historical input locks required')
    # This is a NEW subordinate card for the frozen native reader API. It is
    # never the consumed old scientific card, nor an independent fit release.
    expected_native = f'experiments/{KIND}/native_reader_card_v001.json'
    if (card['native_reader_card']['path'] != expected_native or
            native_card.get('kind') != NATIVE_RELEASE_KIND or
            native_card.get('experiment_kind') != KIND or
            native_card.get('payload_release') is not True or
            native_card.get('fit_release') is not False or
            native_card.get('parent_experiment_kind') != KIND or
            native_card.get('data_contract_sha256') != canonical_sha(contract) or
            native_card.get('software_versions') != card['software_versions'] or
            native_card.get('input_locks') != {p: v['sha256'] for p, v in old_inputs.items()} or
            native_card.get('source_locks') != {p: v for p, v in card['source_locks'].items()
                                               if p != expected_native}):
        raise ValueError('New native-only subordinate card bridge is not exact')
    if (card['native_reader_card']['sha256'] !=
            card['source_byte_locks'][expected_native]['sha256'] or
            card['native_reader_card']['bytes'] !=
            card['source_byte_locks'][expected_native]['bytes']):
        raise ValueError('Subordinate card pin differs from its source lock')
    if native_card['source_locks'].get(expected_native) is not None:
        raise ValueError('Subordinate card cannot contain a self-referential byte lock')
    for key in ('wall_cap_seconds', 'cpu_cap_seconds', 'memory_cap_bytes', 'output_cap_bytes'):
        if (not isinstance(card[key], (int, float)) or not math.isfinite(card[key]) or
                card[key] <= 0 or card[key] != budget[key]):
            raise ValueError('Fresh positive stopping caps must match budget')
    if (card['processes_max'] != 1 or card['native_threads_max'] != 1 or
            not isinstance(card['numerical_call_caps'], dict) or not card['numerical_call_caps'] or
            card['numerical_call_caps'] != budget['numerical_call_caps'] or
            card['native_order_bridge_accepted'] is not True):
        raise ValueError('Fresh thread/counter/order-bridge contract required')
    return {'native_inputs': old_inputs, 'historical_inputs': selected,
            'manifest_canonical_sha256': canonical_sha(manifest)}


def certified_rows(comparator):
    """Complete evaluator certification must finish before constructing Engine."""
    certificate = comparator.certify_all()
    scores = certificate['scores']
    if (tuple(scores) != PATIENTS or
            tuple(certificate['available_patients']) != PRIMARY_PATIENTS or
            not math.isfinite(certificate['mean']) or
            abs(certificate['mean'] - HISTORICAL_FLOOR) > SCORE_TOLERANCE):
        raise ValueError('Historical all8/vector/strong floor certification missing')
    rows = {}
    for held, score in scores.items():
        if (score.get('available') is not (held in PRIMARY_PATIENTS) or
                score.get('native_field_available', held in PRIMARY_PATIENTS) is not True or
                score.get('raw_field_diagnostic') is not None):
            raise ValueError('Historical availability/complete field/raw absence changed')
        if held in PRIMARY_PATIENTS and (
                not math.isfinite(score['squared_error']) or score['squared_error'] < 0):
            raise ValueError('Finite original historical error required')
        # Only evaluator scalars/metadata leave the comparator. No original
        # field, RNA, response or validity value is handed to Engine.
        if any(k in score for k in ('field', 'raw_field', 'clipped_field', 'y_fraction', 'valid', 'operator')):
            raise ValueError('Historical evaluator receipt leaked a fitting input')
        rows[held] = {'data_available': score['available'],
                      'arms': {HISTORICAL_ROW: deepcopy(score)}}
    return rows, certificate


def enter_after_certification(comparator, engine_factory):
    rows, certificate = certified_rows(comparator)
    return rows, certificate, engine_factory()


def validate_release(release_arg):
    """Future-only source/input byte preflight; currently no release exists."""
    release_path = Base.contained(release_arg)
    release = json.loads(release_path.read_text(encoding='utf-8-sig'))
    if (release.get('kind') != RELEASE_KIND or
            release.get('root_scientific_release') is not True or
            release.get('invocations_max') != 1 or release.get('scientific_retries') != 0):
        raise ValueError('An external root release of the NEW historical card is required')
    pin = release['card']
    if pin['path'] != f'experiments/{KIND}/card_v001.json':
        raise ValueError('Consumed or differently named card cannot authorize this entry')
    card_path = Base.contained(pin['path'])
    b = card_path.read_bytes()
    if len(b) != pin['bytes'] or hashlib.sha256(b).hexdigest() != pin['sha256']:
        raise ValueError('New externally released card changed')
    card = json.loads(b.decode('utf-8-sig'))
    _tables(card)
    validation = {'opaque_source_files': 0, 'opaque_source_bytes': 0,
                  'opaque_input_files': 0, 'opaque_input_bytes': 0,
                  'JSON_metadata_parses': 6}
    # Only a genuinely released future assessment can reach these opaque
    # payload hashes. Protocol mocks never call validate_release or run.
    for name, lock in card['source_byte_locks'].items():
        item = Base.contained(name)
        if item.stat().st_size != lock['bytes'] or Base.digest(item) != lock['sha256']:
            raise ValueError('Fresh source byte identity changed: ' + name)
        validation['opaque_source_files'] += 1
        validation['opaque_source_bytes'] += lock['bytes']
    def metadata(name):
        if name not in card['source_locks']:
            raise ValueError('Metadata must be source locked: ' + name)
        return json.loads(Base.contained(name).read_text(encoding='utf-8-sig'))
    manifest = metadata(card['historical_manifest'])
    contract = metadata(card['data_contract'])
    native_card = metadata(card['native_reader_card']['path'])
    budget = metadata(card['fresh_budget'])
    from src.m1_historical_row_comparator_v1 import validate_manifest
    validate_manifest(manifest, expected_canonical_sha256=card['historical_manifest_canonical_sha256'])
    historical_inputs = {entry['selected_payload']['path']: entry['selected_payload']
                         for entry in manifest['rows']}
    bridge = validate_protocol_metadata(card, native_card, contract, manifest, budget, historical_inputs)
    out = Base.contained(card['output_dir'])
    if out != ROOT / 'experiments' / KIND / 'run01' or (out.exists() and any(out.iterdir())):
        raise ValueError('One exclusive new output only; no retry or replay')
    # Schema/fresh-budget/native subcard/treatment/output checks precede even
    # opaque input hashing. Original data cannot open for a stale authorization.
    for name, lock in card['input_byte_locks'].items():
        item = Base.contained(name)
        if item.stat().st_size != lock['bytes'] or Base.digest(item) != lock['sha256']:
            raise ValueError('Fresh input byte identity changed: ' + name)
        validation['opaque_input_files'] += 1
        validation['opaque_input_bytes'] += lock['bytes']
    native_release = {'kind': NATIVE_RELEASE_KIND, 'card': deepcopy(card['native_reader_card'])}
    historical_release = {'kind': RELEASE_KIND, 'status': 'RELEASED',
                          'repository': str(ROOT), 'new_card_sha256': pin['sha256'],
                          'manifest_canonical_sha256': bridge['manifest_canonical_sha256'],
                          'native_order_bridge_accepted': True,
                          'historical_inputs': [{k: v[k] for k in ('path', 'sha256', 'bytes')}
                                                for v in historical_inputs.values()],
                          'new_card_inputs': [{'path': p, **v} for p, v in card['input_byte_locks'].items()],
                          'max_historical_payload_bytes': sum(v['bytes'] for v in historical_inputs.values())}
    return (release_path, release, card_path, card, contract, manifest, out, validation,
            native_release, historical_release)


def run(release_arg):
    (release_path, release, card_path, card, contract, treatment, out, validation,
     native_release, historical_release) = validate_release(release_arg)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'invocation.json').open('x', encoding='utf-8') as f:
        json.dump({'release_sha256': Base.digest(release_path), 'card_sha256': Base.digest(card_path),
                   'started_utc': datetime.now(timezone.utc).isoformat(),
                   'invocations': 1, 'scientific_retries': 0, 'experiment_kind': KIND}, f)
    started, cpu_started = time.monotonic(), time.process_time()
    provider = engine = proc = None
    rows, counters, historical_ledger = {}, {}, {}
    certificate = None
    sampled, peak = 0, None

    def counts():
        values = dict(counters)
        if provider is not None:
            values.update({'data_' + k: v for k, v in provider.stats()['counters'].items()
                           if type(v) is int})
        values.update({k: v for k, v in historical_ledger.items() if type(v) is int})
        if engine is not None:
            values.update(preparations=len(engine.prep_journal), correction_attempts=len(engine.fit_journal),
                          prediction_attempts=len(engine.prediction_journal), outer_selections=len(engine.selections))
        return values

    def guard():
        nonlocal sampled, peak
        if proc is not None:
            mem = proc.memory_info()
            sampled = max(sampled, mem.rss)
            reported = getattr(mem, 'peak_wset', None)
            if reported is not None:
                peak = max(peak or 0, reported)
        if (time.monotonic() - started > card['wall_cap_seconds'] or
                time.process_time() - cpu_started > card['cpu_cap_seconds'] or
                max(sampled, peak or 0) > card['memory_cap_bytes']):
            raise RuntimeError('Fresh assessment resource stopping cap exceeded')
        if sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) > card['output_cap_bytes']:
            raise RuntimeError('Fresh assessment output cap exceeded')
        current = counts()
        for name, cap in card['numerical_call_caps'].items():
            if current.get(name, 0) > cap:
                raise RuntimeError('Fresh observable stopping cap exceeded: ' + name)
        for name, cap in (('callbacks_started', 103), ('baseline_fit_callbacks', 15),
                          ('correction_fit_callbacks', 88)):
            if current.get(name, 0) > cap:
                raise RuntimeError('Fresh finite fit schedule exceeded: ' + name)

    def output_manifest():
        files = {p.relative_to(ROOT).as_posix(): {'sha256': Base.digest(p), 'bytes': p.stat().st_size}
                 for p in out.rglob('*') if p.is_file() and p.name != 'output_manifest.json'}
        Base.save(out / 'output_manifest.json', {'files': files,
                  'bytes_without_manifest': sum(v['bytes'] for v in files.values())})

    def finish(status, result):
        if engine is not None:
            engine.checkpoint()
        if provider is not None:
            Base.save(out / 'data_journal.json', provider.stats())
        Base.save(out / 'historical_evaluator_journal.json', historical_ledger)
        if certificate is not None:
            Base.save(out / 'historical_entry_certificate.json', certificate)
        Base.save(out / 'patient_losses.json', rows)
        try:
            guard()
        except Exception as exc:
            status = 'CLOSED_COMPUTATION_UNCERTAINTY'
            result.update(final_resource_error=repr(exc),
                          gate={'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
        result.update(status=status, experiment_kind=KIND,
                      release_sha256=Base.digest(release_path), card_sha256=Base.digest(card_path),
                      wall_seconds=time.monotonic() - started, cpu_seconds=time.process_time() - cpu_started,
                      OS_peak_memory_bytes=peak, sampled_RSS_bytes=sampled, counts=counts(),
                      opaque_preflight=validation,
                      unused_fit_allowance=max(0, 103 - counters.get('callbacks_started', 0)),
                      unused_status='CLOSED_NO_RETRY',
                      inference='Adaptive one-source development; independence/pretraining unresolved; no calibration/confirmation/physical cost/fullN3.',
                      coverage_limits=['Historical raw arrays are not exposed; actual original archive raw-key availability remains UNKNOWN, with no fabricated raw diagnostic or consumer reclip.',
                                       'Historical original four-slot selection is disclosed; fresh arms use unchanged two-slot menu.',
                                       'Full native reader and selected historical input bytes are charged separately.',
                                       'Source algebra counters do not exhaust internal BLAS/LAPACK work.',
                                       'Synchronous steps may overshoot before the next stopping check.',
                                       'OS peak stays NULL when unavailable; RSS samples are distinct.'])
        Base.save(out / 'summary.json', result)
        output_manifest()
        try:
            guard()
        except Exception as exc:
            result.update(status='CLOSED_COMPUTATION_UNCERTAINTY', final_egress_error=repr(exc),
                          gate={'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
            Base.save(out / 'summary.json', result)
            output_manifest()
        print(json.dumps(Base.jsonable(result), allow_nan=False))
        return result

    try:
        import numpy as np
        import psutil
        from threadpoolctl import threadpool_limits, threadpool_info
        from src import m1_aligned_relation_v2 as learner
        from src.m1_aligned_relation_data_v1 import AlignedRelationData
        from src.m1_historical_row_comparator_v1 import HistoricalROWComparator
        proc = psutil.Process()
        with threadpool_limits(limits=1):
            if any(pool['num_threads'] != 1 for pool in threadpool_info()):
                raise RuntimeError('One native thread required')
            provider = AlignedRelationData(ROOT, contract, release=native_release, ledger={})
            comparator = HistoricalROWComparator(provider, treatment,
                expected_manifest_canonical_sha256=card['historical_manifest_canonical_sha256'],
                ledger=historical_ledger, payload_release=historical_release)
            def make_engine():
                guard()
                return Base.Engine(out, guard, learner, provider, np, counters)
            rows, certificate, engine = enter_after_certification(comparator, make_engine)
            guard()
            for held in PATIENTS:
                rows[held]['arms'][CANDIDATE] = engine.select(held, CANDIDATE)
                Base.save(out / 'patient_losses.json', rows)
                guard()
            necessary = Base.evaluate_gate(rows, (HISTORICAL_ROW,))
            if not necessary['passed']:
                for row in rows.values():
                    for arm in FRESH:
                        row['arms'][arm] = {'available': False, 'status': 'NOT_COMPUTED_UNKNOWN'}
                if necessary['decision'] == 'UNCERTAIN_COMPUTATION_NOT_EFFICACY':
                    return finish('CLOSED_COMPUTATION_UNCERTAINTY',
                                  {'gate': necessary, 'fresh_controls': 'NOT_COMPUTED_UNKNOWN', 'full_comparison': False})
                necessary['decision'] = 'STOP_NECESSARY_GATE_FUTILITY_ADAPTIVE'
                return finish('CLOSED_ADAPTIVE_FUTILITY',
                              {'gate': necessary, 'fresh_controls': 'NOT_COMPUTED_UNKNOWN', 'full_comparison': False})
            for arm in FRESH:
                for held in PATIENTS:
                    rows[held]['arms'][arm] = engine.select(held, arm)
                    Base.save(out / 'patient_losses.json', rows)
                    guard()
            return finish('CLOSED_ADAPTIVE_COMPARISON',
                          {'gate': Base.evaluate_gate(rows, (HISTORICAL_ROW,) + FRESH), 'full_comparison': True})
    except Exception as exc:
        return finish('CLOSED_COMPUTATION_UNCERTAINTY',
                      {'error': repr(exc), 'traceback': traceback.format_exc(),
                       'gate': {'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--release', required=True)
    args = parser.parse_args()
    result = run(args.release)
    return 1 if result['status'] == 'CLOSED_COMPUTATION_UNCERTAINTY' else 0


if __name__ == '__main__':
    raise SystemExit(main())
