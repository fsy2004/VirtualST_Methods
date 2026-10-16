"""Metadata-only repository inventory and canonical-knowledge verification.

Uses the Python standard library; never imports project scientific modules or
decodes arrays. Ignored per-file inventory stays in work/. No links are followed.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE = ROOT / 'knowledge'
SCRATCH = ROOT / 'work' / 'paradigm_reset_20261012'
GENERATED = {'knowledge/materials.jsonl', 'knowledge/repository_audit.json', 'knowledge/validation.json'}
TEXT = {'.md', '.json', '.jsonl', '.py', '.ps1', '.sh', '.r', '.svg', '.txt', '.csv', '.tsv', '.yml', '.yaml', '.toml', '.log', '.bib'}
FORBIDDEN = {'.' + value for value in 'pdf npy npz h5 h5ad hdf5 loom zarr pt pth pkl pickle zip tar gz parquet ckpt safetensors tif tiff svs ndpi rds rdata bam fastq fq bin onnx keras pem key p12'.split()}
_PIN_IGNORE_CACHE = None


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def paths(*args):
    return {p.decode('utf-8') for p in git('ls-files', '-z', *args).split(b'\0') if p}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pinned_source(relative):
    """Only repository textual metadata/source may be hashed by validation."""
    candidate = (ROOT / relative).resolve()
    if ROOT.resolve() not in candidate.parents:
        raise ValueError('external-pin-path:' + relative)
    if candidate.suffix.lower() not in TEXT and candidate.name not in {'.gitignore', '.gitattributes'} and not candidate.name.endswith('.json.tmp'):
        raise ValueError('nontext-pin-path:' + relative)
    global _PIN_IGNORE_CACHE
    if _PIN_IGNORE_CACHE is None:
        known = paths() | paths('--others', '--exclude-standard')
        encoded = b''.join(name.encode('utf-8') + b'\0' for name in sorted(known))
        result = subprocess.run(['git', '-C', str(ROOT), 'check-ignore', '--no-index', '-z', '--stdin'],
                                input=encoded, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode not in {0, 1}:
            raise ValueError('ignore-policy-check-failed')
        _PIN_IGNORE_CACHE = (known, {p.decode('utf-8') for p in result.stdout.split(b'\0') if p})
    known, ignored = _PIN_IGNORE_CACHE
    if relative not in known:
        raise ValueError('unregistered-pin-path:' + relative)
    if relative in ignored:
        raise ValueError('ignored-pin-payload:' + relative)
    return candidate


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def role(path):
    top = path.split('/')[0]
    if top == 'knowledge':
        return 'canonical_english_overlay'
    if top == 'archive':
        return 'immutable_historical_source'
    if top in {'src', 'tests'}:
        if path.startswith('src/virtualst/') or path.startswith('tests/test_virtualst_'):
            return 'current_count_method_prototype_or_constructed_behavior_check_not_efficacy'
        return 'historical_implementation_or_behavior_check_not_scientific_validation'
    if top == 'experiments':
        if any(x in path.lower() for x in ['mock', 'fixture', 'synthetic', 'knownlaw']):
            return 'computational_or_artificial_evidence'
        return 'experiment_contract_or_saved_result_read_status_not_implied'
    if top == 'literature':
        return 'source_registry_or_reading_record_read_depth_not_implied'
    if top == 'workstreams':
        return 'historical_direction_specification_or_evidence'
    if top == 'manifests':
        return 'provenance_or_recovery_record'
    if top == 'coordination':
        return 'historical_coordination_or_audit_record'
    if top == 'outputs':
        return 'historical_decision_or_summary'
    if top == 'protocols':
        return 'protocol_check_current_release_before_execution'
    if top in {'data', 'datasets', 'weights', 'cache', 'checkpoints'}:
        return 'local_scientific_asset_excluded_from_git'
    if top == 'work':
        return 'local_reconstructible_or_source_work_keep_dependency_audit'
    return 'active_entry_or_project_tool'


def inventory(exclude_prefixes=()):
    KNOWLEDGE.mkdir(exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tracked = paths()
    ignored = paths('--others', '--ignored', '--exclude-standard')
    untracked = paths('--others', '--exclude-standard')
    rows, groups, errors, cjk, imports = [], defaultdict(list), [], [], Counter()
    for directory, dirs, files in os.walk(ROOT, followlinks=False):
        accepted = []
        for name in sorted(dirs):
            candidate = Path(directory) / name
            if name == '.git':
                continue
            if (candidate.relative_to(ROOT).as_posix() + '/').startswith(exclude_prefixes):
                continue
            junction = getattr(candidate, 'is_junction', lambda: False)()
            if candidate.is_symlink() or junction or ROOT.resolve() not in candidate.resolve().parents:
                errors.append({'path': candidate.relative_to(ROOT).as_posix(), 'status': 'linked_or_external_directory_not_followed'})
            else:
                accepted.append(name)
        dirs[:] = accepted
        for name in sorted(files):
            file = Path(directory) / name
            relative = file.relative_to(ROOT).as_posix()
            if relative.startswith(exclude_prefixes):
                continue
            if relative in GENERATED or relative.startswith(('work/paradigm_reset_20261012/', 'work/direction_discovery_20261012/', 'work/public_data_direction_20261012/', 'work/method_first_math_20261012/', 'work/skill_model_reset_20261014/', 'work/coverage_expansion_20261014/')):
                continue
            try:
                if file.is_symlink():
                    errors.append({'path': relative, 'status': 'symlink_not_followed'})
                    continue
                size = file.stat().st_size
                state = 'tracked' if relative in tracked else 'ignored' if relative in ignored else 'untracked'
                row = {'id': 'MAT-' + hashlib.sha256(relative.encode()).hexdigest()[:20],
                       'path': relative, 'bytes': size, 'git_state': state, 'role': role(relative),
                       'content_reading': 'metadata_only_unless_separately_registered'}
                if state != 'ignored':
                    row['sha256'] = digest(file)
                rows.append(row)
                groups[(state, relative.split('/')[0])].append(row)
                if state == 'tracked' and file.suffix == '.md':
                    text = file.read_text(encoding='utf-8-sig')
                    lines = [i for i, line in enumerate(text.splitlines(), 1) if re.search('[\u3400-\u9fff]', line)]
                    if lines:
                        cjk.append({'path': relative, 'line_count': len(lines), 'first_lines': lines[:8],
                                    'disposition': 'immutable_or_literal_identity_preserved; consult English canonical overlay'})
                if state == 'tracked' and relative.startswith('src/') and file.suffix == '.py':
                    try:
                        for node in ast.walk(ast.parse(file.read_text(encoding='utf-8-sig'))):
                            if isinstance(node, ast.Import):
                                imports.update(alias.name.split('.')[0] for alias in node.names)
                            elif isinstance(node, ast.ImportFrom) and node.module:
                                imports.update([node.module.split('.')[0]])
                    except (SyntaxError, UnicodeError) as exc:
                        errors.append({'path': relative, 'status': type(exc).__name__})
            except (OSError, UnicodeError) as exc:
                errors.append({'path': relative, 'status': type(exc).__name__})
    rows.sort(key=lambda r: r['path'])
    with (SCRATCH / 'all_materials.jsonl').open('w', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    # One canonical row per tracked/untracked source; ignored assets summarized by root.
    canonical = [r for r in rows if r['git_state'] != 'ignored']
    summary = []
    for (state, top), group in sorted(groups.items()):
        entry = {'git_state': state, 'root': top, 'files': len(group), 'bytes': sum(r['bytes'] for r in group)}
        summary.append(entry)
        if state == 'ignored':
            canonical.append({'id': 'LOCAL-' + top, 'path': top, 'git_state': state,
                              'role': role(top + '/'), 'files': entry['files'], 'bytes': entry['bytes'],
                              'sha256': None, 'hash_status': 'not_rehashed; canonical source manifests retain existing pins',
                              'detail_inventory': 'work/paradigm_reset_20261012/all_materials.jsonl',
                              'largest_assets': [{k: r[k] for k in ('path', 'bytes')} for r in sorted(group, key=lambda r: r['bytes'], reverse=True)[:10]]})
    with (KNOWLEDGE / 'materials.jsonl').open('w', encoding='utf-8') as out:
        for row in canonical:
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    package_names = {'PIL': 'Pillow', 'sklearn': 'scikit-learn', 'cv2': 'opencv-python', 'yaml': 'PyYAML'}
    dependencies = []
    for module, count in imports.most_common():
        if module == 'src' or module in sys.stdlib_module_names or (ROOT / 'src' / (module + '.py')).exists():
            continue
        package = package_names.get(module, module)
        try:
            version = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            version = None
        dependencies.append({'module': module, 'import_occurrences': count, 'installed_distribution_version': version,
                             'interpretation': 'metadata availability only; no runtime/scientific readiness test'})
    audit = {'schema': 'virtualst.repository_audit.v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
             'repository': ROOT.as_posix(), 'head': git('rev-parse', 'HEAD').decode().strip(),
             'scope': 'regular-file path/size inventory except .git, symlinks, generated scratch and explicitly excluded active-writer prefixes; source files hashed; arrays not decoded',
             'excluded_active_writer_prefixes': list(exclude_prefixes),
             'groups': summary, 'total_files': len(rows), 'total_bytes': sum(r['bytes'] for r in rows),
             'missing_tracked': sorted({p for p in tracked if not p.startswith(exclude_prefixes)} - {r['path'] for r in rows} - GENERATED),
             'errors': errors, 'cjk_markdown': cjk, 'dependencies': dependencies,
             'largest_assets': [{k: r[k] for k in ('path', 'bytes', 'git_state')} for r in sorted(rows, key=lambda r: r['bytes'], reverse=True)[:25]],
             'stale_entry_sources': ['coordination/task_registry.json', 'coordination/ACTIVE_TASKS.json', 'coordination/HUB_STATUS.json', 'outputs/PROJECT_MASTER_PLAN_SUMMARY.md'],
             'stale_policy': 'historical snapshots, not active instructions; root README and knowledge/project.json are current entry points',
             'cleanup': 'none; no file moved/deleted; ignored work may hold non-reconstructible inputs and needs per-asset approval before cleanup',
             'scientific_invocations': 0, 'full_inventory': 'work/paradigm_reset_20261012/all_materials.jsonl'}
    save(KNOWLEDGE / 'repository_audit.json', audit)
    baseline = SCRATCH / 'baseline_tracked_hashes.json'
    if not baseline.exists():
        save(baseline, {r['path']: r['sha256'] for r in rows if r['git_state'] == 'tracked'})
    print(json.dumps({k: audit[k] for k in ('total_files', 'total_bytes', 'groups', 'missing_tracked', 'errors')}, ensure_ascii=False))


def validate_public_research(problems):
    """Verify the new textual record and existing claims; never open paper payloads."""
    def read(relative):
        return json.loads(pinned_source(relative).read_text(encoding='utf-8-sig'))

    def check_pin(pin):
        target = pinned_source(pin['path'])
        if target.stat().st_size != pin['bytes'] or digest(target) != pin['sha256']:
            problems.append('public-pin-mismatch:' + pin['path'])

    scope = read('manifests/public_data_direction_scope_20261012.json')
    acquisition = read('manifests/public_data_paper_acquisition_20261012.json')
    recommendation = read('knowledge/public_data_direction_20261012.json')
    critique = read('knowledge/public_data_direction_critique_20261012.json')
    resolution = read('knowledge/public_data_direction_resolution_20261012.json')
    project = read('knowledge/project.json')
    combined = [json.loads(line) for line in pinned_source(
        'literature/public_data_direction_20261012/combined_sources.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    expected_combined = []
    query_counts = {}
    for owner, package in scope['packages'].items():
        for key in ['source_pin', 'search_pin', 'reading_pin']:
            check_pin(package[key])
        rows = [json.loads(line) for line in pinned_source(package['source_pin']['path']).read_text(
            encoding='utf-8').splitlines() if line.strip()]
        if len(rows) != package['rows']:
            problems.append('public-source-count:' + owner)
        expected_combined.extend({'owner': owner, **row} for row in rows)
        log = read(package['search_pin']['path'])
        query_counts[owner] = (log['query_attempts'] if owner == 'root' else
                               log['budgets']['queries_executed'] if owner == 'accuracy' else
                               log['actual']['total_primary_queries'] if owner == 'resolution' else
                               log['actual_web_queries'])
        if query_counts[owner] != package['query_attempts']:
            problems.append('public-query-count:' + owner)
    if combined != expected_combined or len(combined) != scope['source_rows']:
        problems.append('public-combined-source-mismatch')
    if len({(row['owner'], row['id']) for row in combined}) != len(combined):
        problems.append('public-combined-duplicate')
    if sum(query_counts.values()) != scope['query_attempts']:
        problems.append('public-total-query-count')
    if acquisition['summary'] != scope or recommendation['evidence_scope'] != scope or project['current_public_scope'] != scope:
        problems.append('public-scope-summary-mismatch')
    files = acquisition['successful_files']
    formats = dict(Counter(row['format'] for row in files))
    if formats != scope['new_paper_files_by_format'] or sum(row['bytes'] for row in files) != scope['new_source_payload_bytes']:
        problems.append('public-acquisition-totals')
    if len({row['path'] for row in files}) != len(files):
        problems.append('public-acquisition-duplicate-path')
    for row in files:
        # Successful files were separately checked against bytes/SHA/header by
        # root and the final metadata QA agent. This portable verifier reads
        # their metadata, never ignored PDF/XML/HTML or scientific inputs.
        relative = row['path']
        if (not relative.startswith('work/public_data_direction_20261012/') or
                Path(relative).suffix.lower() not in {'.pdf', '.xml', '.html'} or
                '..' in Path(relative).parts or not 0 < row['bytes'] <= 20 * 1024 * 1024 or
                row['actual_paper_payload_verified'] is not True or
                not re.fullmatch('[0-9a-f]{64}', row['sha256'])):
            problems.append('public-acquisition-contract:' + relative)
    for owner, cap in [('root', 160), ('accuracy', 80), ('resolution', 80), ('data', 80)]:
        own = [row for row in files if row['owner'] == owner]
        if sum(row['bytes'] for row in own) > cap * 1024 * 1024 or len(own) > (20 if owner == 'root' else 12):
            problems.append('public-acquisition-owner-cap:' + owner)
    if scope['new_source_payload_bytes'] > 400 * 1024 * 1024:
        problems.append('public-acquisition-total-cap')
    for key in ['recommendation_pin', 'critique_pin', 'resolution_pin', 'evidence_scope_pin', 'acquisition_pin']:
        check_pin(recommendation[key])
    for key in ['recommendation_pin', 'critique_pin', 'critique_report_pin']:
        check_pin(resolution[key])
    check_pin(critique['report'])
    formal_pins = [pin for pin in critique['source_pins'] if not pin['path'].startswith('work/')]
    for pin in formal_pins:
        check_pin(pin)
    # Reviewer records depth as well as identity; compare the shared pin fields.
    if any(recommendation['recommendation_pin'][key] != critique['integrated_v2_consistency_addendum']['source_pin'][key]
           for key in ['path', 'bytes', 'sha256']):
        problems.append('public-integrated-reviewed-version')
    ids = {row['id'] for row in critique['findings']}
    if (len(critique['findings']) != 8 or len(resolution['responses']) != 8 or
            ids != {f'PD{i:02d}' for i in range(1, 9)} or ids != {row['id'] for row in resolution['responses']}):
        problems.append('public-critique-resolution-ids')
    if any(not row['response'] or row['empirically_closed'] for row in resolution['responses']):
        problems.append('public-response-or-empirical-closure')
    if any(recommendation.get(key) is not False for key in ['scientific_goal_achieved', 'algorithm_selected', 'numerical_release', 'distinct_new_algorithmic_mechanism_established']):
        problems.append('public-unexpected-scientific-release')
    if any(recommendation.get(key) != 0 for key in ['new_scientific_runs', 'arrays_decoded', 'server_jobs', 'installations', 'large_data_or_weight_downloads']):
        problems.append('public-unexpected-scientific-or-resource-invocation')
    if any(scope.get(key) != 0 for key in ['new_scientific_runs', 'new_arrays_decoded']) or scope.get('server_or_install') is not False:
        problems.append('public-unexpected-scope-scientific-invocation')
    if resolution['empirically_closed_findings'] or any(resolution[key] for key in ['efficacy_approved', 'novelty_approved', 'numerical_release']):
        problems.append('public-unexpected-empirical-approval')
    public_state = project.get('D154_current_recommendation_history', project['current_recommendation'])
    # This is the D154 recommendation record, not a prohibition on later
    # authorized work. Live delegates/jobs may be active in subsequent stages.
    if recommendation['preferred']['id'] != public_state['preferred']:
        problems.append('public-current-project-state')
    if any(type(project.get(key)) is not int or project[key] < 0
           for key in ('agents_pending', 'scientific_jobs_pending')):
        problems.append('invalid-live-project-work-counters')
    preservation = read('manifests/public_data_direction_prefix_preservation_20261012.json')
    for pin in preservation['pins']:
        prior = git('show', preservation['base'] + ':' + pin['path'])
        if len(prior) != pin['prior_bytes'] or hashlib.sha256(prior).hexdigest() != pin['prior_sha256'] or not pinned_source(pin['path']).read_bytes().startswith(prior):
            problems.append('public-changed-history-prefix:' + pin['path'])
    return {'source_rows': len(combined), 'query_attempts': sum(query_counts.values()),
            'reported_complete_core_main_reads': scope['strict_complete_scientific_core_main'],
            'paper_formats': formats, 'paper_payload_bytes': scope['new_source_payload_bytes'],
            'formal_review_pins_checked': len(formal_pins),
            'ignored_source_pins': 'Verified separately in root final source-pin QA; not opened by this repository-text verifier',
            'scientific_validation': False}


def validate_method_research(problems):
    """Check source-design metadata/pins; never read ignored papers or science."""
    def read(relative):
        return json.loads(pinned_source(relative).read_text(encoding='utf-8-sig'))
    def check(pin):
        path = pinned_source(pin['path'])
        if path.stat().st_size != pin['bytes'] or digest(path) != pin['sha256']:
            problems.append('method-pin-mismatch:' + pin['path'])
    scope = read('manifests/method_first_math_scope_20261012.json')
    acquisition = read('manifests/method_first_math_acquisition_20261012.json')
    record = read('knowledge/method_first_math_20261012.json')
    expected, query_count = [], 0
    for owner, package in scope['packages'].items():
        for key in ['source_pin', 'search_pin', 'reading_pin']:
            check(package[key])
        rows = [json.loads(line) for line in pinned_source(package['source_pin']['path']).read_text(
            encoding='utf-8-sig').splitlines() if line.strip()]
        log = read(package['search_pin']['path'])
        if len(rows) != package['rows'] or len(log['queries']) != package['actual_queries']:
            problems.append('method-package-count:' + owner)
        expected.extend({'owner': owner, **row} for row in rows)
        query_count += len(log['queries'])
    check(scope['combined_pin'])
    combined = [json.loads(line) for line in pinned_source(scope['combined_pin']['path']).read_text(
        encoding='utf-8').splitlines() if line.strip()]
    if expected != combined or len(combined) != scope['source_rows'] or query_count != scope['actual_search_queries']:
        problems.append('method-combined-count-or-content')
    if acquisition['scope'] != scope or record['evidence_scope'] != scope:
        problems.append('method-scope-copy-mismatch')
    files = acquisition['files']
    if sum(row['bytes'] for row in files) != scope['actual_new_acquisition_bytes']:
        problems.append('method-acquisition-total')
    if scope['actual_new_acquisition_bytes'] > 260 * 1024 * 1024:
        problems.append('method-acquisition-cap')
    for row in files:
        if (not row['path'].startswith('work/method_first_math_20261012/') or
                not row['git_ignored'] or not row['actual_payload_verified'] or
                not 0 < row['bytes'] <= 20 * 1024 * 1024):
            problems.append('method-acquisition-contract:' + row['path'])
    for key, pin in record['formal_pins'].items():
        check(pin)
    if any(record.get(key) is not False for key in ['algorithm_selected', 'numerical_release', 'scientific_goal_achieved', 'novelty_established', 'efficacy_established']):
        problems.append('method-unexpected-completion-release')
    if any(record.get(key) != 0 for key in ['scientific_runs', 'scientific_arrays_decoded', 'new_scientific_implementation', 'server_jobs', 'installations']):
        problems.append('method-unexpected-science-resource')
    preservation = read('manifests/method_first_math_prefix_preservation_20261012.json')
    for pin in preservation['pins']:
        prior = git('show', preservation['base'] + ':' + pin['path'])
        if len(prior) != pin['prior_bytes'] or hashlib.sha256(prior).hexdigest() != pin['prior_sha256'] or not pinned_source(pin['path']).read_bytes().startswith(prior):
            problems.append('method-changed-prefix:' + pin['path'])
    return {'source_rows': len(combined), 'actual_queries': query_count,
            'actual_literature_acquisition_bytes': scope['actual_new_acquisition_bytes'],
            'strict_complete_core_reads': scope['strict_complete_core_reads'],
            'scientific_validation': False}


def validate():
    problems, counts = [], {}
    for relative in ['knowledge/materials.jsonl', 'knowledge/directions.jsonl', 'knowledge/evidence.jsonl', 'knowledge/data.jsonl',
                     'literature/paradigm_reset_20261012/cs_sources.jsonl', 'literature/paradigm_reset_20261012/vst_sources.jsonl',
                     'literature/paradigm_reset_20261012/root_sources.jsonl',
                     'literature/direction_discovery_20261012/virtualst_sources.jsonl',
                     'literature/direction_discovery_20261012/adjacent_sources.jsonl',
                     'literature/direction_discovery_20261012/root_sources.jsonl',
                     'literature/public_data_direction_20261012/root_sources.jsonl',
                     'literature/public_data_direction_20261012/accuracy_sources.jsonl',
                     'literature/public_data_direction_20261012/resolution_sources.jsonl',
                     'literature/public_data_direction_20261012/data_sources.jsonl']:
        file = ROOT / relative
        if not file.exists():
            problems.append('missing:' + relative)
            continue
        ids = []
        for line, text in enumerate(file.read_text(encoding='utf-8-sig').splitlines(), 1):
            if not text.strip():
                continue
            try:
                row = json.loads(text)
                identifier = row.get('id') or row.get('source_id') or row.get('direction_id')
                if identifier is None:
                    problems.append(f'{relative}:{line}:missing-id')
                ids.append(identifier)
                for key in ['path', 'canonical_path']:
                    value = row.get(key)
                    if value and not (ROOT / value).exists():
                        problems.append(f'{relative}:{line}:missing-path:{value}')
                if relative == 'knowledge/materials.jsonl' and row.get('sha256') and row.get('path'):
                    try:
                        target = pinned_source(row['path'])
                        if target.exists() and digest(target) != row['sha256']:
                            problems.append(f'{relative}:{line}:stale-hash:{row["path"]}')
                    except ValueError as exc:
                        problems.append(str(exc))
                for key in ['source_pin', 'method_pin', 'input_pin']:
                    pinned = row.get(key)
                    if isinstance(pinned, dict) and pinned.get('path'):
                        try:
                            target = pinned_source(pinned['path'])
                            if not target.exists() or digest(target) != pinned.get('sha256'):
                                problems.append(f'{relative}:{line}:pin-mismatch:{key}')
                        except ValueError as exc:
                            problems.append(str(exc))
            except json.JSONDecodeError as exc:
                problems.append(f'{relative}:{line}:{exc}')
        duplicates = [identifier for identifier, count in Counter(ids).items() if count > 1]
        if duplicates:
            problems.append(relative + ':duplicate-ids:' + str(duplicates))
        counts[relative] = len(ids)
    for file in [KNOWLEDGE / 'project.json', KNOWLEDGE / 'repository_audit.json', KNOWLEDGE / 'recommendation.json']:
        try:
            json.loads(file.read_text(encoding='utf-8-sig'))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(str(exc))
    direction_rows = [json.loads(line) for line in (KNOWLEDGE / 'directions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    direction_ids = {row['id'] for row in direction_rows}
    for row in direction_rows:
        for parent in row.get('parent_ids', []):
            if parent not in direction_ids:
                problems.append('missing-direction-parent:' + row['id'] + ':' + parent)
        for field in ['canonical_sources', 'implementation_paths', 'experiment_evidence']:
            for reference in row.get(field, []):
                if isinstance(reference, str) and not reference.startswith(('http:', 'https:')) and not (ROOT / reference).exists():
                    problems.append('missing-direction-reference:' + row['id'] + ':' + reference)
    project = json.loads((KNOWLEDGE / 'project.json').read_text(encoding='utf-8-sig'))
    for name, relative in project.get('canonical_indexes', {}).items():
        if relative == 'knowledge/validation.json':
            # This run creates the canonical output below; first-run absence is
            # not a missing input and must not make its own receipt fail.
            continue
        if not (ROOT / relative).exists():
            problems.append('missing-canonical-index:' + name + ':' + relative)
    recommendation = json.loads((KNOWLEDGE / 'recommendation.json').read_text(encoding='utf-8'))
    proposal_ids = {row['id'] for row in direction_rows if row.get('record_role') == 'proposed_reformulation'}
    if proposal_ids != {row['id'] for row in recommendation['options']}:
        problems.append('direction-recommendation-option-mismatch')
    if any(recommendation.get(key) is not False for key in ['scientific_goal_achieved', 'algorithm_selected', 'numerical_release', 'distinct_new_algorithmic_mechanism_established']):
        problems.append('unexpected-scientific-completion-or-release')
    critique = json.loads((KNOWLEDGE / 'independent_critique.json').read_text(encoding='utf-8'))
    if len(critique.get('findings', [])) != 7 or any(not row.get('response') for row in critique.get('findings', [])):
        problems.append('incomplete-critique-response-record')
    for pin in critique.get('reviewed_artifact_pins', []):
        # Administrative completion fields changed after the scientific review;
        # its pin remains the reviewed JSON version, not an asserted final hash.
        if pin['path'] == 'knowledge/recommendation.json':
            reviewed = dict(recommendation)
            integration = reviewed.pop('integration', {})
            previous = integration.get('administrative_previous_values', {})
            if set(previous) != {'status', 'next'}:
                problems.append('unregistered-post-review-changes')
            else:
                reviewed.update(previous)
                encoded = (json.dumps(reviewed, ensure_ascii=False, indent=2) + '\n').replace('\n', '\r\n').encode('utf-8')
                if hashlib.sha256(encoded).hexdigest() != pin['sha256']:
                    problems.append('post-review-scientific-json-change')
            continue
        if digest(pinned_source(pin['path'])) != pin['sha256']:
            problems.append('changed-reviewed-scientific-artifact:' + pin['path'])
    # Verify reported results by their actual JSON field values, without reading arrays.
    for row in map(json.loads, (KNOWLEDGE / 'evidence.jsonl').read_text(encoding='utf-8').splitlines()):
        if row.get('id') in {'E-D145-ALIGNED', 'E-RELATIVE-V2'}:
            source = json.loads((ROOT / row['canonical_path']).read_text(encoding='utf-8-sig'))
            actual = next(iter(source['gate']['comparisons'].values()))
            if row.get('result') != actual or row.get('gate_passed') != source['gate']['passed']:
                problems.append('metric-source-mismatch:' + row['id'])
    baseline = json.loads((SCRATCH / 'baseline_tracked_hashes.json').read_text(encoding='utf-8'))
    allowed = {'README.md', 'PLAN.md', 'STATE.md', 'HANDOFF_N3.md', 'DECISIONS.md', 'AGENTS.md', '.gitattributes'}
    changes = [path for path, hashed in baseline.items() if not (ROOT / path).exists() or digest(ROOT / path) != hashed]
    unexplained = sorted(set(changes) - allowed)
    if unexplained:
        problems.append('unexpected-frozen-source-changes:' + str(unexplained))
    forbidden_tracked = sorted(path for path in paths() if Path(path).suffix.lower() in FORBIDDEN)
    if forbidden_tracked:
        problems.append('forbidden-tracked-payloads:' + str(forbidden_tracked))
    discovery = json.loads((KNOWLEDGE / 'direction_discovery_20261012.json').read_text(encoding='utf-8-sig'))
    if any(discovery.get(key) is not False for key in ['scientific_goal_achieved', 'algorithm_selected', 'numerical_release', 'distinct_new_algorithmic_mechanism_established']):
        problems.append('unexpected-discovery-scientific-completion-or-release')
    cleanup = json.loads((ROOT / 'manifests/asset_cleanup_20261012.json').read_text(encoding='utf-8-sig'))
    if cleanup.get('status') != 'COMPLETE_VERIFIED_ABSENT' or cleanup.get('failures'):
        problems.append('cleanup-incomplete')
    if digest(pinned_source(cleanup['audit_path'])) != cleanup['audit_sha256']:
        problems.append('cleanup-audit-pin-mismatch')
    removed = {'files': 0, 'bytes': 0}
    regenerated_bytecode = []
    for action in cleanup['actions']:
        candidate = (ROOT / action['path']).resolve()
        exists = candidate.exists()
        # A dated cache removal does not prohibit later authorized code checks
        # from regenerating bytecode. Preserve the historical receipt; report
        # only current .pyc files linked to still-existing source, never erase
        # current work merely to make an old cleanup look permanently absent.
        if (exists and action['kind'] == 'regenerable_bytecode_directory'
                and candidate.is_dir() and not candidate.is_symlink()
                and ROOT.resolve() in candidate.parents):
            entries = list(candidate.rglob('*'))
            source_linked = all(not p.is_symlink() and p.is_file()
                and p.suffix == '.pyc'
                and (candidate.parent / (p.name.split('.')[0] + '.py')).is_file()
                for p in entries)
            if source_linked:
                regenerated_bytecode.append({'path': action['path'], 'files': len(entries),
                    'meaning': 'New source-linked bytecode; historical deletion receipt unchanged'})
                exists = False
        if ROOT.resolve() not in candidate.parents or action['status'] != 'REMOVED_VERIFIED_ABSENT' or exists:
            problems.append('cleanup-target-state:' + action['path'])
        if action['kind'] == 'exact_duplicate_scratch_file' and not (ROOT / action['recovery']).is_file():
            problems.append('cleanup-missing-recovery:' + action['path'])
        removed['files'] += action['files']
        removed['bytes'] += action['bytes']
    if removed != {'files': cleanup['removed_files'], 'bytes': cleanup['removed_bytes']}:
        problems.append('cleanup-total-mismatch')
    new_critique = json.loads((KNOWLEDGE / 'direction_discovery_critique_20261012.json').read_text(encoding='utf-8-sig'))
    for pin in new_critique.get('reviewed_artifact_pins', []):
        relative = pin['path']
        reviewed_draft = new_critique.get('reviewed_draft', {})
        # The critic retains its local ignored snapshot. Verify its exact latest
        # bytes against the registered canonical alias; never hash ignored inputs.
        if relative == reviewed_draft.get('snapshot'):
            relative = reviewed_draft.get('canonical_source', '')
        try:
            target = pinned_source(relative)
            if digest(target) != pin['sha256'] or target.stat().st_size != pin['bytes']:
                problems.append('changed-discovery-reviewed-artifact:' + relative)
        except ValueError as exc:
            problems.append(str(exc))
    preservation = json.loads((ROOT / 'manifests/direction_discovery_prefix_preservation_20261012.json').read_text(encoding='utf-8'))
    for pin in preservation['pins']:
        prior = git('show', preservation['base'] + ':' + pin['path'])
        if len(prior) != pin['prior_bytes'] or hashlib.sha256(prior).hexdigest() != pin['prior_sha256'] or not pinned_source(pin['path']).read_bytes().startswith(prior):
            problems.append('changed-history-prefix:' + pin['path'])
    try:
        public_scope = validate_public_research(problems)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        public_scope = {'error': str(exc), 'scientific_validation': False}
        problems.append('public-validation-error:' + str(exc))
    try:
        method_scope = validate_method_research(problems)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        method_scope = {'error': str(exc), 'scientific_validation': False}
        problems.append('method-validation-error:' + str(exc))
    result = {'schema': 'virtualst.knowledge_validation.v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'counts': counts, 'allowed_core_changes': sorted(set(changes) & allowed), 'unexpected_frozen_changes': unexplained,
              'forbidden_tracked_payloads': forbidden_tracked, 'problems': problems, 'passed': not problems,
              'scientific_validation': False, 'discovery_cleanup_verified': removed, 'public_research': public_scope,
              'method_research': method_scope,
              'regenerated_bytecode_after_historical_cleanup': regenerated_bytecode,
              'discovery_review_scope': 'Source-bound criticism; no scientific efficacy or novelty validation'}
    save(KNOWLEDGE / 'validation.json', result)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inventory', 'validate'])
    parser.add_argument('--exclude-prefix', action='append', default=[],
                        help='Inventory only: repository-relative active-writer directory prefix; repeatable.')
    args = parser.parse_args()
    excluded = tuple(value.replace('\\', '/').rstrip('/') + '/' for value in args.exclude_prefix)
    if any(value.startswith('/') or '..' in value.split('/') or ':' in value or value == '/' for value in excluded):
        parser.error('Exclusions must be repository-relative directory prefixes.')
    if args.action == 'validate' and excluded:
        parser.error('Validation checks the recorded inventory; exclusions apply only to inventory generation.')
    sys.exit(validate() if args.action == 'validate' else (inventory(excluded) or 0))
