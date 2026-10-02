"""UNEXECUTED pure-stdlib draft for actual zero-selected aligned science exit.

Numerical draft remains unused. Run this only under a separately exact post-EXIT
root zero-selected audit release. Opaque RNA byte hashing is allowed only as
explicitly pinned; RNA/CSV/NPZ/geometry decoding and scientific imports are zero.
No mechanism, candidate efficacy, original target or matrix claim is produced.
"""
from __future__ import annotations

import ctypes
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import sys
import threading
import time

ROOT = Path('C:/Users/fsy/Desktop/VirtualST_Methods').resolve()
WORK = ROOT / 'work/research_20261002/aligned_saved_audit'
PATIENTS = ('A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1')
PRIMARY = ('A1', 'B1', 'D1', 'E1', 'F1', 'G2')
FRESH = ('ALIGNED28', 'NATIVE28', 'EDGE_GAUSSIAN_FINITE', 'NEIGHBOR_GLOBAL_NATIVE_FINITE')
CARD_SHA = 'e03ba4562232a94852ba9c5d368b62e33a8d1f66688deaf628a80e27248daadf'
RUNNER_SHA = 'c79e15a563e8ebbec8f598becd8889b0e18ed694258d2c6cb3a77eb1d5e1c0d5'
ROW_LOCKED_MEAN = .23006225293258906
ZERO_ACTIONS = ('NumPy_imports', 'SciPy_imports', 'project_scientific_imports',
                'NPZ_container_decodes', 'array_reads', 'geometry_numerical_parses',
                'RNA_parses', 'CSV_parses', 'field_reconstructions', 'matrix_arithmetic',
                'GEMM_calls', 'GEMV_calls', 'solve_calls', 'eigen_calls', 'SVD_calls',
                'Cholesky_calls', 'optimizer_calls', 'fit_calls', 'predict_calls',
                'nuisance_or_target_regenerations', 'synthetic_or_smoke_tests',
                'scientific_replays', 'audit_retries', 'subprocesses_started')


def path_for(relative):
    p = Path(relative)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('Only confined relative paths')
    result = (ROOT / p).resolve()
    if not result.is_relative_to(ROOT):
        raise ValueError('Path escapes sole repository')
    return result


def keys_count(value):
    if isinstance(value, dict):
        return len(value) + sum(keys_count(v) for v in value.values())
    if isinstance(value, list):
        return sum(keys_count(v) for v in value)
    return 0


def peak_memory():
    """Read process cost only, using stdlib ctypes; unavailable stays NULL."""
    if sys.platform != 'win32':
        return None
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    try:
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        value = Counters()
        value.cb = ctypes.sizeof(value)
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(value), value.cb):
            return int(value.PeakWorkingSetSize)
    except (OSError, AttributeError):
        pass
    return None


class Audit:
    def __init__(self):
        self.started, self.cpu_started = time.monotonic(), time.process_time()
        self.counts = {k: 0 for k in ZERO_ACTIONS}
        self.counts.update(reader_open_attempts=0, reader_files=0, reader_bytes=0, reader_cache_hits=0,
                           json_parses=0, json_keys=0, checks=0, scalar_subtractions=0,
                           scalar_multiplications=0, scalar_sum_additions=0, scalar_divisions=0,
                           scalar_abs_calls=0, opaque_source_pins=0, opaque_input_pins=0,
                           opaque_output_pins=0, opaque_RNA_source_files=0, opaque_RNA_source_bytes=0,
                           opaque_NPZ_source_files=0, opaque_NPZ_source_bytes=0,
                           opaque_geometry_source_files=0, opaque_geometry_source_bytes=0,
                           metadata_byte_sum_additions=0)
        self.cache, self.pins, self.records, self.caps = {}, {}, [], None

    def inc(self, name, amount=1):
        self.counts[name] = self.counts.get(name, 0) + int(amount)
        if self.caps is not None:
            if name not in self.caps['actions'] or self.counts[name] > self.caps['actions'][name]:
                raise RuntimeError('Undeclared/exhausted audit action: ' + name)

    def require(self, name, passed, **detail):
        self.inc('checks')
        self.records.append({'name': name, 'passed': bool(passed), **detail})
        if not passed:
            raise RuntimeError('Saved-only audit mismatch: ' + name)

    def guard(self):
        if self.caps is None:
            return
        if time.monotonic() - self.started > self.caps['wall_seconds']:
            raise RuntimeError('Audit wall ceiling')
        if time.process_time() - self.cpu_started > self.caps['cpu_seconds']:
            raise RuntimeError('Audit CPU ceiling')
        peak = peak_memory()
        if peak is not None and peak > self.caps['memory_bytes']:
            raise RuntimeError('Audit memory ceiling')

    def raw(self, relative, pin=None):
        pin = self.pins[relative] if pin is None else pin
        if relative in self.cache:
            self.inc('reader_cache_hits')
            return self.cache[relative]
        self.inc('reader_open_attempts')
        data = path_for(relative).read_bytes()
        self.inc('reader_files')
        self.inc('reader_bytes', len(data))
        self.require('opaque_byte_pin:' + relative,
                     len(data) == pin['bytes'] and sha256(data).hexdigest() == pin['sha256'], bytes=len(data))
        self.cache[relative] = data
        self.guard()
        return data

    def metadata(self, relative):
        # Explicit JSON allowlist prevents accidentally decoding image geometry.
        self.require('metadata_decode_allowed:' + relative, relative in self.json_allowlist)
        value = json.loads(self.raw(relative).decode('utf-8-sig'))
        self.inc('json_parses')
        self.inc('json_keys', keys_count(value))
        return value


def run(release_relative):
    audit = Audit()
    audit.inc('reader_open_attempts')
    release_bytes = path_for(release_relative).read_bytes()
    audit.inc('reader_files')
    audit.inc('reader_bytes', len(release_bytes))
    release = json.loads(release_bytes.decode('utf-8-sig'))
    audit.inc('json_parses')
    audit.inc('json_keys', keys_count(release))
    audit.require('external_exact_post_EXIT_zero_selected_release',
                  release.get('kind') == 'ALIGNED_RELATION_ZERO_SELECTED_AUDIT_ROOT_RELEASE_V1' and
                  release.get('root_saved_audit_release') is True and
                  release.get('actual_scientific_exit_confirmed') is True and
                  release.get('invocations_max') == 1 and release.get('retries') == 0)
    pin = release['card']
    card_bytes = audit.raw(pin['path'], {k: pin[k] for k in ('sha256', 'bytes')})
    card = json.loads(card_bytes.decode('utf-8-sig'))
    audit.inc('json_parses')
    audit.inc('json_keys', keys_count(card))
    audit.require('zero_selected_card_scope', card['kind'] == 'ALIGNED_RELATION_ZERO_SELECTED_SAVED_AUDIT_CARD_V1'
                  and card['root'] == ROOT.as_posix() and card['selected_units'] == [] and
                  card['array_allowlists'] == {} and card['invocations_max'] == 1 and card['retries'] == 0)
    audit.caps = card['caps']
    audit.require('stdlib_only_runtime', platform.python_version() == card['python_version'] and
                  threading.active_count() == 1 and card['caps']['processes'] == 1)
    for name, count in audit.counts.items():
        audit.require('preregistered_action:' + name,
                      name in audit.caps['actions'] and count <= audit.caps['actions'][name])
    audit.require('zero_action_caps', all(audit.caps['actions'][k] == 0 for k in ZERO_ACTIONS))
    audit.pins = card['read_allowlist']
    audit.json_allowlist = set(card['json_metadata_allowlist'])
    audit.require('no_card_hash_cycle', pin['path'] not in audit.pins)
    audit.pins[pin['path']] = {k: pin[k] for k in ('sha256', 'bytes')}
    acceptance_pin = release['metadata_acceptance']
    audit.require('external_acceptance_pin_no_hash_cycle', acceptance_pin['path'] not in audit.pins)
    audit.pins[acceptance_pin['path']] = {k: acceptance_pin[k] for k in ('sha256', 'bytes')}
    audit.json_allowlist.add(acceptance_pin['path'])
    out = path_for(card['output_dir'])
    audit.require('exclusive_ignored_audit_output', out.is_relative_to(WORK) and out != WORK and not out.exists())
    out.mkdir(parents=True)
    with (out / 'invocation.json').open('x', encoding='utf-8') as f:
        json.dump({'release_sha256': sha256(release_bytes).hexdigest(), 'audit_card_sha256': pin['sha256'],
                   'invocations': 1, 'retries': 0, 'selected_fields': 0}, f)
    status, error, scalar = 'CLOSED_ZERO_SELECTED_SCALAR_OPAQUE_AUDIT', None, {}
    try:
        script = Path(__file__).resolve().relative_to(ROOT).as_posix()
        audit.require('exact_audit_script_pin', audit.pins[script] == card['script_pin'])
        audit.raw(script)
        acceptance = audit.metadata(acceptance_pin['path'])
        audit.require('independent_exact_card_metadata_acceptance', acceptance['accepted'] is True and
                      acceptance['audit_card_sha256'] == pin['sha256'])
        receipt = audit.metadata(card['science_exit_receipt'])
        audit.require('actual_one_science_EXIT1', receipt['exit'] == 1 and receipt['scientific_invocations'] == 1
                      and receipt['retry'] == 0)
        audit.require('exact_actual_science_command', receipt['command'] ==
                      ['python', 'src/run_m1_aligned_relation_real_v2.py', card['science_release']])
        audit.require('receipt_exact_science_card_release_pins', receipt['card'] ==
                      {'path': card['science_card'], **audit.pins[card['science_card']]} and receipt['release'] ==
                      {'path': card['science_release'], **audit.pins[card['science_release']]})
        science = audit.metadata(card['science_card'])
        audit.require('immutable_NEW_science_card', audit.pins[card['science_card']]['sha256'] == CARD_SHA
                      and science['experiment_kind'] == 'M1_ALIGNED_RELATION_REAL_V1')
        audit.require('exact_executed_runner_source_pin',
                      science['source_byte_locks']['src/run_m1_aligned_relation_real_v2.py']['sha256'] == RUNNER_SHA)
        science_release = audit.metadata(card['science_release'])
        audit.require('exact_original_science_root_release', science_release['kind'] == 'ALIGNED_RELATION_NEW_CARD_RELEASE_V1'
                      and science_release['root_scientific_release'] is True and
                      science_release['invocations_max'] == 1 and science_release['scientific_retries'] == 0 and
                      science_release['card']['sha256'] == CARD_SHA)
        for category in ('source', 'input'):
            table = science[category + '_byte_locks']
            audit.require('dual_SHA_tables:' + category,
                          science[category + '_locks'] == {p: v['sha256'] for p, v in table.items()})
            for relative, identity in table.items():
                audit.require('declared_science_card_pin:' + relative, audit.pins[relative] == identity)
                audit.raw(relative)
                audit.inc('opaque_' + category + '_pins')
                if relative.endswith('.tsv.gz'):
                    audit.inc('opaque_RNA_source_files')
                    audit.inc('opaque_RNA_source_bytes', identity['bytes'])
                if relative.endswith('.npz'):
                    audit.inc('opaque_NPZ_source_files')
                    audit.inc('opaque_NPZ_source_bytes', identity['bytes'])
                if relative.endswith('_geometry.json'):
                    audit.inc('opaque_geometry_source_files')
                    audit.inc('opaque_geometry_source_bytes', identity['bytes'])
        audit.require('all71_original_source_input_pins', audit.counts['opaque_source_pins'] == 30
                      and audit.counts['opaque_input_pins'] == 41)
        science_out = science['output_dir']
        expected_names = ('invocation.json', 'data_journal.json', 'patient_losses.json',
                          'summary.json', 'output_manifest.json')
        actual_paths = {p.relative_to(ROOT).as_posix() for p in path_for(science_out).rglob('*') if p.is_file()}
        expected_paths = {science_out + '/' + name for name in expected_names}
        audit.require('genuine5JSON_no_models_fields_engine', actual_paths == expected_paths and
                      not (path_for(science_out) / 'engine_journal.json').exists() and
                      not (path_for(science_out) / 'models').exists() and not (path_for(science_out) / 'fields').exists())
        manifest = audit.metadata(science_out + '/output_manifest.json')
        audit.require('manifest_exact4_plus_self', set(manifest['files']) == expected_paths - {science_out + '/output_manifest.json'})
        for relative in sorted(expected_paths):
            if relative in manifest['files']:
                audit.require('actual_output_manifest_pin:' + relative, audit.pins[relative] == manifest['files'][relative])
            audit.raw(relative)
            audit.inc('opaque_output_pins')
        invocation = audit.metadata(science_out + '/invocation.json')
        summary = audit.metadata(science_out + '/summary.json')
        journal = audit.metadata(science_out + '/data_journal.json')
        losses = audit.metadata(science_out + '/patient_losses.json')
        audit.require('receipt_exact_actual_summary_pin', receipt['summary'] ==
                      {'path': science_out + '/summary.json', **audit.pins[science_out + '/summary.json']})
        audit.require('actual_exclusive_one_zero_retry', invocation['invocations'] == 1 and invocation['scientific_retries'] == 0
                      and invocation['card_sha256'] == CARD_SHA and summary['card_sha256'] == CARD_SHA and
                      invocation['release_sha256'] == audit.pins[card['science_release']]['sha256'] and
                      summary['release_sha256'] == audit.pins[card['science_release']]['sha256'])
        audit.require('exact_preengine_computation_uncertainty', summary['status'] == 'CLOSED_COMPUTATION_UNCERTAINTY'
                      and summary['error'] == "ValueError('Immutable audited ROW floor changed')" and
                      summary['gate'] == {'passed': False, 'decision': 'UNCERTAIN_COMPUTATION_NOT_EFFICACY'})
        audit.require('all103_unused_closed', summary['unused_fit_allowance'] == 103
                      and summary['unused_status'] == 'CLOSED_NO_RETRY')
        audit.require('journal_zero_fits_no_failed_sources', journal['scientific_fits'] == 0 and
                      journal['failed_sources'] == [])
        audit.require('exact80_saved_scientific_caps', len(science['numerical_call_caps']) == 80)
        absent_data_zero = {'data_reader_failures', 'data_truth_cache_hits', 'data_row_cache_hits'}
        for name, ceiling in science['numerical_call_caps'].items():
            actual = summary['counts'].get(name, 0)
            absence_correlated = (name in summary['counts'] or not name.startswith('data_') or
                                  name in absent_data_zero)
            audit.require('saved_scientific_counter_cap:' + name,
                          type(actual) is int and actual >= 0 and actual <= ceiling and absence_correlated,
                          actual=actual, cap=ceiling, absent=name not in summary['counts'],
                          absent_semantics='Model0 corroborated by noEngine/scientific_fits0; cache/failure0 by reader receipts')
        for value_name, ceiling_name in (('wall_seconds', 'wall_cap_seconds'), ('cpu_seconds', 'cpu_cap_seconds')):
            value = summary[value_name]
            audit.require('saved_scientific_resource_cap:' + value_name,
                          isinstance(value, (int, float)) and math.isfinite(value) and
                          0 <= value <= science[ceiling_name], actual=value, cap=science[ceiling_name])
        sampled, peak = summary['sampled_RSS_bytes'], summary['OS_peak_memory_bytes']
        audit.require('saved_scientific_sampled_memory_finite_cap', type(sampled) is int and
                      0 <= sampled <= science['memory_cap_bytes'])
        audit.require('saved_scientific_OS_peak_cap_or_NULL', peak is None or
                      (type(peak) is int and 0 <= peak <= science['memory_cap_bytes']),
                      OS_peak=peak, coverage='NULL means OS peak unverified; sampled RSS is separate')
        audit.inc('metadata_byte_sum_additions', len(expected_paths))
        aggregate_output = sum(audit.pins[p]['bytes'] for p in expected_paths)
        audit.require('saved_scientific_aggregate_output_cap', 0 <= aggregate_output <= science['output_cap_bytes'],
                      actual=aggregate_output, cap=science['output_cap_bytes'])
        audit.require('actual_scientific_command_wall_finite', isinstance(receipt['command_wall_seconds'], (int, float))
                      and math.isfinite(receipt['command_wall_seconds']) and receipt['command_wall_seconds'] >= 0)
        for name in ('callbacks_started', 'baseline_fit_callbacks', 'correction_fit_callbacks', 'accepted_baseline_fits',
                     'accepted_correction_fits', 'preparations', 'correction_attempts', 'prediction_calls',
                     'prediction_attempts', 'accepted_predictions', 'outer_selections'):
            audit.require('actual_zero_model_action:' + name, summary['counts'].get(name, 0) == 0)
        audit.require('fixed_all8_saved_rows', tuple(losses) == PATIENTS)
        available = tuple(p for p in PATIENTS if losses[p]['data_available'])
        audit.require('fixed_primary_V6_C1_H1_unavailable', available == PRIMARY)
        errors = []
        for patient in PATIENTS:
            arms = losses[patient]['arms']
            audit.require('no_candidate_or_fresh_computation:' + patient, set(arms) == {'AUDITED_TUNED_ROW'})
            row = arms['AUDITED_TUNED_ROW']
            audit.require('saved_ROW_availability:' + patient, row['available'] == (patient in PRIMARY))
            if patient in PRIMARY:
                predicted, observed, saved = row['predicted_gradient'], row['observed_gradient'], row['squared_error']
                audit.require('finite_ROW_scalars:' + patient, all(math.isfinite(v) for v in (predicted, observed, saved))
                              and saved >= 0)
                audit.inc('scalar_subtractions', 2)
                audit.inc('scalar_multiplications')
                audit.inc('scalar_abs_calls')
                delta = predicted - observed
                squared = delta * delta
                audit.require('saved_ROW_error_arithmetic:' + patient, abs(squared - saved) <= 1e-14)
                errors.append(saved)
        audit.inc('scalar_sum_additions', len(errors))
        audit.inc('scalar_divisions')
        current = sum(errors) / 6
        audit.inc('scalar_subtractions')
        audit.inc('scalar_abs_calls')
        difference = current - ROW_LOCKED_MEAN
        audit.require('genuine_ROW_floor_mismatch', abs(difference) > 1e-14)
        scalar = {'saved_current_cached_ROW_V6_mean': current, 'locked_ROW_V6_mean': ROW_LOCKED_MEAN,
                  'difference': difference, 'candidate_and_fresh_controls': 'UNCOMPUTED_UNKNOWN',
                  'scope': 'Saved scalar arithmetic; not independent RNA/field validity or candidate efficacy'}
        counts, events = journal['counters'], journal['events']
        for name, value in counts.items():
            if type(value) is int:
                audit.require('actual_data_counter_join:' + name, summary['counts'].get('data_' + name) == value)
        for name, expected in card['expected_actual_data_counts'].items():
            audit.require('preregistered_actual_reader_count:' + name, counts.get(name) == expected)
        decodes = [e for e in events if e['kind'] == 'truth_decode']
        measured = [e for e in events if e['kind'] == 'measured_target_join']
        access = [e for e in events if e['kind'] == 'truth_access']
        native_orders = [e for e in events if e['kind'] == 'native_order']
        audit.require('actual8_truth_decodes_native_orders', tuple(e['patient'] for e in decodes) == PATIENTS
                      and tuple(e['patient'] for e in native_orders) == PATIENTS)
        audit.require('actual7_measured_target_join_events_C1_no_event',
                      tuple(e['patient'] for e in measured) == PRIMARY + ('H1',))
        for event in measured:
            patient = event['patient']
            audit.require('saved_measured_join_availability:' + patient, event['available'] == (patient in PRIMARY))
            if patient in PRIMARY:
                audit.require('saved_measured_beta_scalar_join:' + patient,
                              event['beta'] == losses[patient]['arms']['AUDITED_TUNED_ROW']['observed_gradient'])
            else:
                audit.require('H1_frozen_absent_anchor_join', event['reason'] == 'no_tumor_connective_anchor')
        expected_outer = {p: [q for q in PATIENTS if q != p] for p in PATIENTS}
        audit.require('preengine_evaluation_only_roles', len(access) == 8 and
                      all(e['purpose'] == 'outer_evaluation' and e['F_fit'] == expected_outer[e['patient']] for e in access))
        audit.require('stale_availability_annotation_retained', journal['numerical_real_payload_availability'] ==
                      'UNKNOWN_UNTIL_NEW_RELEASE_AND_READ')
        scalar['reader_annotation_limit'] = ('Literal availability annotation is stale; actual8 truth decodes/native orders/accesses '
                                             'and7 measured-target join events record performed work. C1 has no measured-target join '
                                             'event on its frozen low-library branch. No independent target regeneration occurs.')
        scalar['actual_data_cost'] = counts
        audit.require('all_selected_and_forbidden_audit_actions_ZERO', all(audit.counts[k] == 0 for k in ZERO_ACTIONS))
        audit.guard()
    except Exception as exc:
        status, error = 'CLOSED_ZERO_SELECTED_AUDIT_UNCERTAINTY_NO_RETRY', type(exc).__name__ + ': ' + str(exc)
    report = {'status': status, 'error': error, 'scope': 'STDLIB_SCALAR_OPAQUE_ONLY_GENUINE_SELECTED0',
              'selected_fields': 0, 'selected_models': 0, 'scalar': scalar, 'counts': audit.counts,
              'checks': audit.records, 'wall_seconds': time.monotonic() - audit.started,
              'CPU_seconds': time.process_time() - audit.cpu_started, 'OS_peak_memory_bytes': peak_memory(),
              'command_wall_seconds': None, 'scope_limits': [
                  'No NPZ/array/RNA/CSV/numerical-geometry decode, field reconstruction, matrix certificate or original target/statistic audit.',
                  'Opaque RNA source hashing is charged separately; raw bytes are never decompressed or interpreted.',
                  'No candidate or fresh-control fit/prediction/selection/score exists; efficacy and mechanism remain UNKNOWN.',
                  'Saved ROW scalar mismatch is checked; its source cause is not diagnosed or repaired here.',
                  'Existing performed reader cost/events are reconciled; original RNA arithmetic is not independently regenerated.',
                  'Full numerical preparation draft stays UNUSED_SOURCE_ONLY; no old budget is reopened.']}
    text = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if len(text.encode()) + (out / 'invocation.json').stat().st_size > card['caps']['output_bytes']:
        raise RuntimeError('Audit output ceiling; no retry')
    (out / 'audit.json').write_text(text, encoding='utf-8')
    print(json.dumps({'status': status, 'error': error, 'selected_fields': 0,
                      'checks': len(audit.records), 'wall_seconds': report['wall_seconds']}, allow_nan=False))
    return 1 if error else 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('UNEXECUTED DRAFT: exact external post-EXIT zero-selected root audit release required')
    raise SystemExit(run(sys.argv[1]))
