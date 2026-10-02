"""One bounded independent metadata-only card review. No project imports.

Inputs are streamed exactly once for opaque SHA256 only, including geometry
JSON and legacy packets. They are never decoded. Source JSON is metadata only.
The earlier exact private tree snapshot came from a read-only git ls-tree call.
No external root release is created, imported or invoked by this script.
"""
from __future__ import annotations

import ast
import ctypes
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import sys
import time
import traceback
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[3]
BASE = pathlib.Path(__file__).resolve().parent
WORK = ROOT / 'work/research_20261002/aligned_card_review'
STEM = 'ALIGNED_RELATION_CARD_METADATA_REVIEW_v001'
CARD = 'experiments/M1_ALIGNED_RELATION_REAL_V1/card_v001.json'
EXPECTED_CARD = {'sha256': 'e03ba4562232a94852ba9c5d368b62e33a8d1f66688deaf628a80e27248daadf', 'bytes': 33703}
COMMIT = '8a39a6b372f3327c50d9786a0cb10c7f8a056c5d'
TREE = '2e2ec98250c6cbcd3a23fd48d743176dbdfafb66'
OWNER = '01a0f8b4-ad43-7ec2-b3fc-a6fc11a64087'
P = ['A1', 'B1', 'C1', 'D1', 'E1', 'F1', 'G2', 'H1']
V6 = ['A1', 'B1', 'D1', 'E1', 'F1', 'G2']
TARGET = {'markers': ['CD3D', 'TRAC'], 'denominator': 'ENTIRE_PUBLISHED_SECTION_FEATURE_CATALOG',
          'arithmetic': 'reportunits=5000*(CD3D+TRAC)/total; y=reportunits/5000',
          'validity': 'finite_both_markers_and_total_gt_1', 'invalid': 'NaN',
          'source_version': '85df7411b987a7dec3feff9718b869a7a82091ec'}
SCHEDULE = {'wall_cap_seconds': 2400, 'cpu_cap_seconds': 1200, 'memory_cap_bytes': 2**31,
            'output_cap_bytes': 2**28, 'processes_max': 1, 'native_threads_max': 1,
            'scientific_retries': 0, 'invocations_max': 1, 'fit_attempt_cap': 103,
            'baseline_fit_attempt_cap': 15, 'correction_fit_attempt_cap': 88,
            'candidate_first_fit_max': 37}
PREFIX = 'workstreams/method_innovation/post_guarded_entry_20261002/'
LIMITS = {'checks': 120, 'body_wall_seconds': 600, 'cpu_seconds': 120,
          'OS_peak_memory_bytes': 2**28, 'report_source_bytes': 2**22,
          'source_read_bytes': 2**22, 'opaque_input_bytes': 20634259,
          'processes': 1, 'invocations': 1, 'retries': 0}


def peak_memory():
    if sys.platform != 'win32':
        return None
    class PMC(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    record = PMC()
    record.cb = ctypes.sizeof(record)
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(record), record.cb):
        return int(record.PeakWorkingSetSize)
    return None


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    start, cpu = time.monotonic(), time.process_time()
    with (WORK/'invocation_v001.json').open('x', encoding='utf-8') as f:
        json.dump({'kind': 'ALIGNED_RELATION_CARD_METADATA_ONLY_REVIEW_V1', 'invocations': 1,
                   'retries': 0, 'started_utc': datetime.now(timezone.utc).isoformat(),
                   'card': {'path': CARD, **EXPECTED_CARD}}, f, indent=2)
    checks, cache, source_pins, input_pins, history, private_rows = [], {}, [], [], [], []
    counters = {'source_read_files': 0, 'source_read_bytes': 0, 'source_JSON_parses': 0,
                'opaque_input_open_attempts': 0, 'opaque_input_files': 0, 'opaque_input_bytes': 0,
                'opaque_input_JSON_CSV_NPZ_geometry_parses': 0, 'project_or_scientific_imports': 0,
                'arrays_constructed': 0, 'fits_or_oracles_or_forwards_or_decompositions': 0,
                'old_validator_or_tests_or_resource_calls': 0, 'subprocesses_spawned': 0,
                'web_install_server_Git_mutations': 0}

    def guard():
        if time.monotonic()-start > 600 or time.process_time()-cpu > 120:
            raise RuntimeError('Independent metadata time cap exceeded')
        mem = peak_memory()
        if mem is not None and mem > 2**28:
            raise RuntimeError('Independent metadata memory cap exceeded')

    def safe(name):
        p = pathlib.Path(name)
        if p.is_absolute() or '..' in p.parts:
            raise ValueError('Relative confined path required: '+str(name))
        p = (ROOT/p).resolve()
        if not p.is_relative_to(ROOT.resolve()):
            raise ValueError('Path escapes sole repository')
        return p

    def read_source(name):
        if name not in cache:
            guard()
            p = safe(name)
            if counters['source_read_bytes'] + p.stat().st_size > 2**22:
                raise RuntimeError('Metadata source read cap exceeded')
            b = p.read_bytes()
            counters['source_read_files'] += 1
            counters['source_read_bytes'] += len(b)
            cache[name] = b
            guard()
        return cache[name]

    def pin(name):
        b = read_source(name)
        return {'path': name, 'bytes': len(b), 'sha256': hashlib.sha256(b).hexdigest()}

    def meta(name):
        counters['source_JSON_parses'] += 1
        return json.loads(read_source(name).decode('utf-8-sig'))

    def check(name, condition, detail=None):
        if len(checks) >= 120:
            raise RuntimeError('Metadata check budget exceeded')
        checks.append({'name': name, 'passed': bool(condition), 'detail': detail})
        guard()

    def lock_schema(name, value):
        safe(name)
        return (isinstance(value, dict) and set(value) == {'sha256', 'bytes'}
                and type(value['bytes']) is int and value['bytes'] > 0
                and isinstance(value['sha256'], str) and len(value['sha256']) == 64
                and all(c in '0123456789abcdef' for c in value['sha256']))

    result, error = {}, None
    try:
        release_name = PREFIX+'CARD_METADATA_REVIEW_RELEASE_v001.json'
        release = meta(release_name)
        check('same_one_bounded_metadata_release', pin(release_name) == {
              'path': release_name, 'sha256': 'a8db8a332501cf20e38f307004f1ef18eab47ea2db781304bf7cc2fd67a61adb', 'bytes': 1432} and
              release['status'] == 'NEW_INDEPENDENT_METADATA_ONLY_RELEASE_NO_SCIENCE' and
              release['card'] == {'path': CARD, **EXPECTED_CARD} and release['invocations_max'] == 1 and
              release['retries'] == 0 and release['metadata_checks_max'] == 120 and
              release['source_byte_reads_cap'] == 2**22 and release['opaque_input_bytes_max'] == 20634259 and
              all(v == 0 for v in release['forbidden_numeric_actions'].values()))
        card = meta(CARD)
        check('exact_handed_off_card_bytes', pin(CARD) == {'path': CARD, **EXPECTED_CARD})
        check('card_schema_owner_status', card['schema'] == 1 and card['owner'] == OWNER and
              card['status'] == 'PREREGISTERED_NEW_CARD_REQUIRES_INDEPENDENT_METADATA_EXACT_PRIVATE_CARD_EXTERNAL_ROOT_RELEASE')
        check('new_card_experiment_kinds', card['kind'] == 'ALIGNED_RELATION_NEW_CARD_RELEASE_V1' and
              card['experiment_kind'] == 'M1_ALIGNED_RELATION_REAL_V1')
        check('prospective_payload_external_release_absent', card['payload_release'] is True and
              'root_scientific_release' not in card and 'separate exact external root_scientific_release' in card['payload_release_meaning'])
        sources, inputs = card['source_byte_locks'], card['input_byte_locks']
        check('declared_source_count_total', len(sources) == 30 and sum(x['bytes'] for x in sources.values()) == 884206)
        check('declared_input_count_total', len(inputs) == 41 and sum(x['bytes'] for x in inputs.values()) == 20634259)
        check('exact_source_SHA_projection', card['source_locks'] == {k: v['sha256'] for k, v in sources.items()})
        check('exact_input_SHA_projection', card['input_locks'] == {k: v['sha256'] for k, v in inputs.items()})
        check('all_lock_schemas_paths_confined', all(lock_schema(k, v) for table in (sources, inputs) for k, v in table.items()))
        for name, expected in sources.items():
            actual = pin(name)
            source_pins.append({'expected': {'path': name, **expected}, 'actual': actual})
            check('source_byte_identity:'+name, actual == {'path': name, **expected})
        for name, expected in inputs.items():
            guard()
            p, h, size = safe(name), hashlib.sha256(), 0
            counters['opaque_input_open_attempts'] += 1
            if counters['opaque_input_bytes'] + p.stat().st_size > 20634259:
                raise RuntimeError('Opaque input read ceiling exceeded')
            with p.open('rb') as f:
                for b in iter(lambda: f.read(65536), b''):
                    h.update(b)
                    size += len(b)
                    counters['opaque_input_bytes'] += len(b)
                    guard()
            counters['opaque_input_files'] += 1
            actual = {'path': name, 'sha256': h.hexdigest(), 'bytes': size}
            input_pins.append({'expected': {'path': name, **expected}, 'actual': actual})
            check('opaque_input_byte_identity:'+name, actual == {'path': name, **expected})

        contract = meta(card['data_contract'])
        canonical = hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(',', ':'),
                                             ensure_ascii=True, allow_nan=False).encode()).hexdigest()
        check('canonical_contract_identity', canonical == card['data_contract_sha256'])
        check('contract_schema_real_sections', contract['schema'] == 1 and
              contract['kind'] == 'ALIGNED_RELATION_DATA_CONTRACT_V1' and contract['synthetic'] is False and
              contract['sections'] == P and set(contract['inputs']) == set(P) and set(contract['row']) == set(P))
        roles = [{'held': p, 'tuner': 'B1' if p == 'A1' else 'A1',
                  'inner': [q for q in P if q not in (p, 'B1' if p == 'A1' else 'A1')],
                  'outer': [q for q in P if q != p]} for p in P]
        check('canonical_explicit_roles', card['roles'] == contract['roles'] == roles)
        check('finite_role_schedule_derivation', len({tuple(r['inner']) for r in roles}) == 7 and
              len({tuple(r['outer']) for r in roles}) == 8 and all(len(r['inner']) == 6 and len(r['outer']) == 7 for r in roles))
        check('all8_fixed_V6_order', card['patients'] == P and card['primary_patients'] == V6)
        check('fixed_menu_candidate_four_rivals_gate', card['lambda_menu'] == [.01, .1] and card['candidate'] == 'ALIGNED28' and
              card['required_rivals'] == ['AUDITED_TUNED_ROW', 'NATIVE28', 'EDGE_GAUSSIAN_FINITE', 'NEIGHBOR_GLOBAL_NATIVE_FINITE'] and
              card['gate'] == {'relative_mse_reduction': .1, 'strict_wins': 4, 'patients': 6})
        caps = meta('protocols/M1_ALIGNED_RELATION_REAL_CAPS_v002.json')
        check('accepted_runtime_thread_retry_invocation_caps', all(card[k] == caps[k] == v for k, v in SCHEDULE.items()))
        check('entire_80_counter_caps_exact', card['numerical_call_caps'] == caps['numerical_call_caps'] and
              len(card['numerical_call_caps']) == 80 and all(type(x) is int and x > 0 for x in card['numerical_call_caps'].values()))
        check('103_total_37_candidatefirst_closed_schedule', card['fit_attempt_cap'] == 15+4*22 == 103 and
              card['candidate_first_fit_max'] == 15+22 == 37 and 'SAMEinvocation' in card['schedule'] and
              'all8 heldfields before gate' in card['schedule'] and 'unused fits closed/no retry' in card['schedule'])
        check('exact_native_target_software_contract', card['target'] == contract['target'] == TARGET and
              card['software_versions'] == contract['software_versions'] == {'python': '3.12.5', 'numpy': '2.4.6'})
        native = dict(zip(P, (348, 295, 177, 309, 587, 691, 467, 613)))
        check('native_counts_catalog_source_operator_availability_metadata', all(
              v['native_N'] == native[p] and type(v['catalog_size']) is int and v['catalog_size'] >= 2 and
              v['observation']['count_source_sha256'] == v['rna']['sha256'] and
              v['observation']['published_feature_catalog_size'] == v['catalog_size'] and
              v['observation']['operator_sha256'] == v['operator_sha256'] and
              v['observation']['available'] is (p not in ('C1', 'H1')) for p, v in contract['inputs'].items()))
        row_key = 'f79d1d9ee24a6a930b56527cc422a537c6f3f2ee4b3b9296078a4e5103df94c9'
        check('immutable_ROW_exact_outer_roles_config_lineage', contract['baseline_source_config'] ==
              {'key': row_key, 'policy': ['ROW_RESIDUAL', .5, .01]} and all(
              contract['row'][p]['fitting'] == r['outer'] and contract['row'][p]['recipient'] == p and
              contract['row'][p]['source_config_key'] == row_key and
              contract['row'][p]['source_order_lineage'] == 'PINNED_ORIGINAL_ENCODER_GEOMETRY_ORDER' for p, r in zip(P, roles)))
        payload = {}
        for v in contract['inputs'].values():
            for k in ('encoder', 'geometry', 'rna'):
                x = v[k]
                if x['path'] in payload and payload[x['path']] != x:
                    raise ValueError('Inconsistent contract input duplicate')
                payload[x['path']] = x
        for v in contract['row'].values():
            for k in ('npz', 'json'):
                x = v[k]
                if x['path'] in payload and payload[x['path']] != x:
                    raise ValueError('Inconsistent ROW input duplicate')
                payload[x['path']] = x
        payload[contract['measurement']['path']] = contract['measurement']
        check('exact_all41_contract_payload_to_dual_card_locks', inputs == {
              k: {'sha256': v['sha256'], 'bytes': v['bytes']} for k, v in payload.items()} and
              card['input_locks'] == {k: v['sha256'] for k, v in payload.items()})
        lineage = {'src/m1_relative_risk_data.py', 'src/m1_soft_reference_data.py', 'src/m1_soft_reference_learner.py'}
        lineage_key = hashlib.sha256(json.dumps({'policy': ['ROW_RESIDUAL', .5, .01], 'sources': {
              pathlib.Path(k).name: v for k, v in contract['source_locks'].items()}}, sort_keys=True,
              separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        check('three_ROW_source_SHA_locks_match_card_config', set(contract['source_locks']) == lineage and
              all(card['source_locks'][k] == v for k, v in contract['source_locks'].items()) and lineage_key == row_key)
        required = {'src/run_m1_aligned_relation_real_v2.py', 'src/m1_aligned_relation_v2.py',
                    'src/m1_aligned_relation_data_v1.py', 'protocols/M1_ALIGNED_RELATION_DEVELOPMENT_v001.md',
                    'PLAN.md', 'USER_RESEARCH_PROMPT.md', card['data_contract']}
        check('all_actual_runner_reader_mandatory_source_locks', required.issubset(sources) and lineage.issubset(sources))
        current_versions = {'python': platform.python_version(), 'numpy': importlib.metadata.version('numpy')}
        external = {k: importlib.metadata.version(k) for k in ('scipy', 'psutil', 'threadpoolctl')}
        check('runtime_adapter_exact_Python_NumPy_metadata', current_versions == card['software_versions'])
        check('runtime_external_software_metadata_separate', external == card['external_software_versions'] ==
              {'scipy': '1.16.3', 'psutil': '7.2.2', 'threadpoolctl': '3.6.0'})
        out = safe(card['output_dir'])
        check('exclusive_new_output_absent', card['output_dir'] == 'experiments/M1_ALIGNED_RELATION_REAL_V1/run01' and not out.exists())
        check('no_new_invocation_or_experiment_release_file', sorted(p.name for p in out.parent.iterdir()) == ['card_v001.json'])
        adoption = meta(PREFIX+'FINAL_SOURCE_ADOPTION_v001.json')
        check('exact_root_source_caps_adoption_no_scientific_release', adoption['status'] ==
              'ACCEPTED_BOUNDED_COMPUTATIONAL_SOURCE_AND_CAPS_NO_SCIENTIFIC_RELEASE' and
              adoption['blocking_findings'] == [] and adoption['real_card'] is None and adoption['scientific_invocations_released'] == 0 and
              adoption['accepted_caps'] == {'path': 'protocols/M1_ALIGNED_RELATION_REAL_CAPS_v002.json', **sources['protocols/M1_ALIGNED_RELATION_REAL_CAPS_v002.json']})
        check('frozen_final_source_review_pins_in_card', all(sources[x['path']] == {'sha256': x['sha256'], 'bytes': x['bytes']}
              for x in adoption['independent_review'] if x['path'] in sources) and
              all(pin(x['path']) == x for x in adoption['independent_review']) and
              len(adoption['independent_review']) == 3 and len(adoption['source_pin_checks']) == 13 and
              all(x['match'] for x in adoption['source_pin_checks']))
        counts = adoption['package_counts']
        check('all_engineering_allowances_exhausted_preserved', counts['correctness_callbacks'] == counts['correctness_callback_cap'] == 32 and
              counts['additional_small_oracles'] == counts['small_oracle_cap'] == 4 and
              counts['shared_computational_repairs'] == counts['shared_repair_cap'] == 2 and
              counts['separate_RESOURCE_invocations'] == 1 and counts['separate_RESOURCE_fit_callbacks'] == 5 and
              counts['remaining_correctness_oracle_repair_RESOURCE_allowances'] == 0 and counts['old_budget_reopened'] is False)
        check('caps_contract_canonical_and_file_pin_exact', caps['data_contract_sha256'] == canonical and
              caps['contract_pin'] == {'path': card['data_contract'], **sources[card['data_contract']]})
        freeze = meta(PREFIX+'SOURCE_FREEZE_v002.json')
        for expected in freeze['source_pins']:
            resolved = card['historical_source_pin_resolution'].get(expected['path'], expected)
            actual = pin(resolved['path'])
            match = actual['sha256'] == expected['sha256'] and actual['bytes'] == expected['bytes']
            history.append({'historical': expected, 'resolved': resolved, 'actual': actual, 'match': match})
        check('all13_historical_source_pins_resolve_exact_archives', len(history) == 13 and all(x['match'] for x in history))
        check('historical_PLAN_attributes_mapping_exact_adoption', card['historical_source_pin_resolution'] ==
              adoption['historical_pin_resolution'] and set(card['historical_source_pin_resolution']) == {'PLAN.md', '.gitattributes'})
        recovery = meta('manifests/context_recovery_hub_v107.json')
        recovery_pins = {x['path']: x for x in recovery['pins']}
        check('current_recovery_mandate_PLAN_and_source_receipt_pins', recovery['git_head'] == COMMIT and recovery['git_tree'] == TREE and
              all(pin(k) == v for k, v in recovery_pins.items() if k in sources) and
              set(recovery_pins)-set(sources) == {'STATE.md', 'HANDOFF_N3.md'} and
              recovery['full_reads'] == ['USER_RESEARCH_PROMPT.md', 'PLAN.md'],
              'STATE/HANDOFF are temporal source-commit snapshots; root updated routing after card creation, outside card locks.')
        private = meta('coordination/hub/METHOD_RECONSTRUCTION_PRIVATE_SYNC_v012.json')
        check('actual_private_SOURCE_v012_receipt_identity', private['schema'] == 'virtualst.exact_api_sync.v1' and
              private['repository'] == 'fsy2004/VirtualST_Methods' and private['private'] is True and private['branch'] == 'main' and
              private['commit'] == COMMIT and private['tree'] == TREE and private['exact_native_commit'] is True and
              private['exact_native_tree'] is True and private['force'] is False and private['files_transferred'] == 51)
        check('card_exact_private_SOURCE_commit_tree_receipt', card['source_private_freeze'] == {
              'commit': COMMIT, 'tree': TREE, 'receipt': {'path': 'coordination/hub/METHOD_RECONSTRUCTION_PRIVATE_SYNC_v012.json',
              **sources['coordination/hub/METHOD_RECONSTRUCTION_PRIVATE_SYNC_v012.json']}, 'private': True, 'force': False})
        scope = meta(private['scope_manifest'])
        scope_pins = {x['path']: x for x in scope['pins']}
        common = sorted(set(scope_pins) & set(sources))
        check('private_inspected_source_scope_exact_common_pins', scope['files'] == 51 and len(scope['names']) == 51 and
              scope['secret_format_matches'] == 0 and scope['numerical_actions'] == 0 and all(
              scope_pins[k] == {'path': k, **sources[k]} for k in common) and
              all(scope_pins[k] == recovery_pins[k] for k in ('STATE.md', 'HANDOFF_N3.md')) and
              required <= set(scope['names']) | {'USER_RESEARCH_PROMPT.md'})
        tree_text = read_source('work/research_20261002/aligned_card_review/private_source_tree_v012.txt').decode('utf-8-sig')
        tree_rows = {}
        for line in tree_text.splitlines():
            head, name = line.split('\t', 1)
            mode, typ, sha, size = head.split()
            tree_rows[name] = {'mode': mode, 'type': typ, 'sha1': sha, 'bytes': int(size) if size.isdigit() else None}
        new_meta = {'coordination/hub/METHOD_RECONSTRUCTION_PRIVATE_SYNC_v012.json', 'manifests/context_recovery_hub_v107.json'}
        for name in sorted(set(sources)-new_meta):
            b = read_source(name)
            git_sha = hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest()
            entry = tree_rows.get(name)
            private_rows.append({'path': name, 'current_blob_sha1': git_sha, 'private_tree_entry': entry,
                                 'match': entry is not None and entry['sha1'] == git_sha and entry['bytes'] == len(b) and entry['type'] == 'blob'})
        check('28_source_byte_contents_equal_exact_native_private_tree', len(private_rows) == 28 and all(x['match'] for x in private_rows) and
              all(k not in tree_rows for k in new_meta), {'new_metadata_excluded_from_earlier_tree': sorted(new_meta)})
        check('frozen_current_PLAN4_78_identity_and_boundaries', sources['PLAN.md'] == {
              'sha256': '3857034cc0bfe39c0ea034a1d7b38fa016d57a744605c800e9194a4a6c7bb6d1', 'bytes': 28504} and
              'Version 4.78' in read_source('PLAN.md').decode('utf-8') and card['saved_audit_budget'] is None)
        check('active_entire_mandate_identity', sources['USER_RESEARCH_PROMPT.md'] == {
              'sha256': '4ead2d888bbf4a3841ffa52d923fc80a74ccaf8c22d5dc940f5ca65b4e983a69', 'bytes': 32877})
        syntax = ast.parse(read_source('src/run_m1_aligned_relation_real_v2.py').decode('utf-8-sig'))
        const = {}
        for node in syntax.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    const[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
        check('source_static_runner_constants_match_card', list(const['PATIENTS']) == card['patients'] and
              list(const['PRIMARY_PATIENTS']) == card['primary_patients'] and list(const['MENU']) == card['lambda_menu'] and
              const['KIND'] == card['experiment_kind'] and const['CANDIDATE'] == card['candidate'] and
              [const['ROW']]+list(const['FRESH']) == card['required_rivals'])
        check('actual_byte_read_caps_and_inputs_exactly_once', counters['source_read_bytes'] <= 2**22 and
              counters['opaque_input_files'] == counters['opaque_input_open_attempts'] == 41 and
              counters['opaque_input_bytes'] == 20634259)
        check('time_memory_one_process_execution_caps', time.monotonic()-start <= 600 and time.process_time()-cpu <= 120 and
              (peak_memory() is None or peak_memory() <= 2**28) and counters['subprocesses_spawned'] == 0)
        check('no_scientific_project_modules_imported', not any(k == 'numpy' or k.startswith(('numpy.', 'scipy.', 'src.')) for k in sys.modules))
        result.update(software_versions=current_versions, external_software_versions=external,
                      canonical_contract_sha256=canonical, accepted_private_source_commit=COMMIT, accepted_private_source_tree=TREE,
                      source_private_evidence='Root actual GitDataAPI v012 receipt plus independent read-only local native tree/blob metadata; no new API request.',
                      recovery_read_tools={'entire_mandate': '17ff4b', 'entire_PLAN4_78': '21ce1e',
                                           'operative_state_handoff_D142_adoption_recovery': '6662d0/116cb3/047cb3/11267b/e75e87',
                                           'read_only_Git_tree': 'ec4986', 'read_only_HEAD_tree_tracking': 'c926fd'})
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()}
    result.update(schema=1, kind='ALIGNED_RELATION_CARD_METADATA_ONLY_REVIEW_V1',
                  status='ACCEPTED_METADATA_ONLY_NO_SCIENTIFIC_RELEASE' if error is None and all(x['passed'] for x in checks)
                  else 'CLOSED_METADATA_UNCERTAINTY_NO_RETRY', owner='/root/aligned_card_metadata_review',
                  model_requested='gpt-6.1-sol/ultra', runtime_model_identity='UNAVAILABLE', card={'path': CARD, **EXPECTED_CARD},
                  checks=checks, check_count=len(checks), passed=sum(x['passed'] for x in checks),
                  source_byte_lock_checks=source_pins, opaque_input_byte_lock_checks=input_pins,
                  historical_pin_resolution_checks=history, native_private_tree_source_checks=private_rows,
                  counters=counters, budget=LIMITS, wall_seconds=time.monotonic()-start,
                  cpu_seconds=time.process_time()-cpu, OS_peak_memory_bytes=peak_memory(), error=error,
                  actual_invocations=1, retries=0, root_scientific_release_created_or_invoked=False,
                  pending_writes=0, limitations=[
                      'Opaque input SHA/size equality is actual byte IO; no CSV, NPZ, geometry, ID, assay or numerical join was parsed.',
                      'This does not execute the card/adapter authorization handshake or runner.validate_release.',
                      'Private remote identity relies on root actual API v012 proof; native tree/blob identities independently checked read-only.',
                      'New private receipt/recovery metadata arose after source commit and are intentionally excluded from that earlier tree.',
                      'Historical PLAN/attribute pins resolve exact protected archives; temporal STATE/HANDOFF snapshots retain their original meaning.',
                      'No scientific release or utility finding; exact private card verification and explicit external root release remain required.',
                      'All numerical engineering allowances exhausted; no retry, repair, old validator/suite/RESOURCE or new numerical allowance.',
                      'One repeatedly adaptive HER2ST source, unconfirmed patient mapping, unverifiable pretraining, ncal0/no confirmation/physical cost/fullN3.'
                  ])
    exit_code = 0 if result['status'].startswith('ACCEPTED') else 1
    result['script_exit_code'] = exit_code
    report = BASE/(STEM+'.json')
    payload = json.dumps(result, indent=2, allow_nan=False)+'\n'
    total = len(payload.encode()) + pathlib.Path(__file__).stat().st_size
    if total > 2**22:
        raise RuntimeError('Report/source ceiling exceeded')
    report.write_text(payload, encoding='utf-8')
    print(json.dumps({'status': result['status'], 'exit': exit_code, 'checks': len(checks),
                      'passed': result['passed'], 'source_files': len(source_pins), 'input_files': len(input_pins),
                      'counters': counters, 'wall_seconds': result['wall_seconds'], 'cpu_seconds': result['cpu_seconds'],
                      'OS_peak_memory_bytes': result['OS_peak_memory_bytes'], 'error': error}, allow_nan=False))
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
