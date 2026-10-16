"""Build a retrieval index of existing reading observations, without science imports.

Exact normalized titles are grouped for lookup, not asserted to be independent
studies. Original rows remain authoritative for versions, depth and claims.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import unicodedata

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(title):
    return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', title).casefold())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclude-prefix', action='append', default=[],
                        help='Repository-relative directory prefix for an active writer; repeatable.')
    args = parser.parse_args()
    excluded = tuple(value.replace('\\', '/').rstrip('/') + '/' for value in args.exclude_prefix)
    if any(value.startswith('/') or '..' in value.split('/') or ':' in value or value == '/' for value in excluded):
        parser.error('Exclusions must be repository-relative directory prefixes.')
    groups, source_pins, observations, errors = {}, [], 0, []
    inputs = list((ROOT / 'literature').rglob('*.jsonl')) + list((ROOT / 'literature/extractions').glob('*.json'))
    inputs = [path for path in inputs if not path.relative_to(ROOT).as_posix().startswith(excluded)]
    for path in sorted(inputs):
        if path.is_symlink():
            continue
        data = path.read_bytes()
        relative = path.relative_to(ROOT).as_posix()
        admitted = 0
        if path.suffix == '.json':
            payload = json.loads(data.decode('utf-8-sig'))
            payload = payload if isinstance(payload, list) else next((payload[k] for k in ['studies','sources','papers','records'] if isinstance(payload.get(k),list)), [])
            located = [(f'$[{i}]', row) for i,row in enumerate(payload)]
        else:
            located = []
            for line, text in enumerate(data.decode('utf-8-sig').splitlines(), 1):
                if not text.strip():
                    continue
                try:
                    located.append((line,json.loads(text)))
                except ValueError:
                    errors.append({'path': relative, 'line': line})
        for line, row in located:
            title = row.get('title') if isinstance(row, dict) else None
            if not isinstance(title, str) or not title.strip():
                continue
            key = normalized(title)
            if not key:
                continue
            group = groups.setdefault(key, {'id': 'TITLE_' + sha(key.encode())[:16],
                'title_variants': [], 'source_observations': [],
                'grouping': 'Exact normalized title only; versions/aliases may remain split. Not independent-study count.'})
            if title not in group['title_variants']:
                group['title_variants'].append(title)
            observation = {'path': relative, 'line': line}
            for field in ['study_id', 'id', 'source_id', 'canonical_family_id',
                          'identifiers', 'doi', 'arxiv', 'pmid', 'task_group', 'task',
                          'reading_depth', 'read_depth', 'reading_class_this_refresh',
                          'read', 'full_read', 'strict_complete_core', 'known_registry',
                          'scientific_reading', 'read_details', 'read_pages', 'unread_pages',
                          'read_scope', 'depth']:
                if field in row:
                    value = row[field]
                    encoded = json.dumps(value, ensure_ascii=False)
                    observation[field] = value if len(encoded) <= 1600 else {
                        'excerpt': encoded[:1600], 'complete_value': 'Consult original row at path:line'}
            group['source_observations'].append(observation)
            admitted += 1
        if admitted:
            observations += admitted
            source_pins.append({'path': relative, 'bytes': len(data), 'sha256': sha(data), 'title_rows': admitted})
    records = sorted(groups.values(), key=lambda row: row['id'])
    output = ROOT / 'knowledge/reading_index.jsonl'
    output.write_text(''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n' for row in records), encoding='utf-8')
    summary = {'schema': 'virtualst.reading_lookup.v1',
        'date': json.loads((ROOT/'knowledge/project.json').read_text(encoding='utf-8-sig'))['date'],
        'source_files_with_title_rows': len(source_pins), 'title_observations': observations,
        'normalized_title_groups': len(records), 'malformed_rows': errors,
        'canonical_studies_rows': sum(1 for t in (ROOT/'literature/studies.jsonl').read_text(encoding='utf-8-sig').splitlines() if t.strip()),
        'master_2026_rows': sum(1 for t in (ROOT/'literature/refresh_20260929/master_2026_sources_v002.jsonl').read_text(encoding='utf-8-sig').splitlines() if t.strip()),
        'policy': 'Retrieval aid across VST, adjacent and theory sources. No automatic depth upgrade, full-read claim, complete coverage or independent-study count.',
        'excluded_active_writer_prefixes': list(excluded),
        'index': {'path': output.relative_to(ROOT).as_posix(), 'bytes': output.stat().st_size, 'sha256': sha(output.read_bytes())},
        'source_pins': source_pins}
    (ROOT/'knowledge/reading_index_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['source_pins','index']}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
