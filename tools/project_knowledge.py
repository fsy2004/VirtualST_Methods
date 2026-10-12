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


def inventory():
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
            junction = getattr(candidate, 'is_junction', lambda: False)()
            if candidate.is_symlink() or junction or ROOT.resolve() not in candidate.resolve().parents:
                errors.append({'path': candidate.relative_to(ROOT).as_posix(), 'status': 'linked_or_external_directory_not_followed'})
            else:
                accepted.append(name)
        dirs[:] = accepted
        for name in sorted(files):
            file = Path(directory) / name
            relative = file.relative_to(ROOT).as_posix()
            if relative in GENERATED or relative.startswith(('work/paradigm_reset_20261012/', 'work/direction_discovery_20261012/')):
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
             'scope': 'complete regular-file path/size inventory except .git, symlinks and this generated scratch; tracked sources hashed; arrays not decoded',
             'groups': summary, 'total_files': len(rows), 'total_bytes': sum(r['bytes'] for r in rows),
             'missing_tracked': sorted(tracked - {r['path'] for r in rows} - GENERATED),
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


def validate():
    problems, counts = [], {}
    for relative in ['knowledge/materials.jsonl', 'knowledge/directions.jsonl', 'knowledge/evidence.jsonl', 'knowledge/data.jsonl',
                     'literature/paradigm_reset_20261012/cs_sources.jsonl', 'literature/paradigm_reset_20261012/vst_sources.jsonl',
                     'literature/paradigm_reset_20261012/root_sources.jsonl',
                     'literature/direction_discovery_20261012/virtualst_sources.jsonl',
                     'literature/direction_discovery_20261012/adjacent_sources.jsonl',
                     'literature/direction_discovery_20261012/root_sources.jsonl']:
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
    for action in cleanup['actions']:
        candidate = (ROOT / action['path']).resolve()
        if ROOT.resolve() not in candidate.parents or action['status'] != 'REMOVED_VERIFIED_ABSENT' or candidate.exists():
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
    result = {'schema': 'virtualst.knowledge_validation.v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'counts': counts, 'allowed_core_changes': sorted(set(changes) & allowed), 'unexpected_frozen_changes': unexplained,
              'forbidden_tracked_payloads': forbidden_tracked, 'problems': problems, 'passed': not problems,
              'scientific_validation': False, 'discovery_cleanup_verified': removed,
              'discovery_review_scope': 'Source-bound criticism; no scientific efficacy or novelty validation'}
    save(KNOWLEDGE / 'validation.json', result)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inventory', 'validate'])
    args = parser.parse_args()
    sys.exit(validate() if args.action == 'validate' else (inventory() or 0))
