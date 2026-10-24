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
from datetime import date
import uuid

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(title):
    return re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', title).casefold())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exclude-prefix', action='append', default=[],
                        help='Repository-relative directory prefix for an active writer; repeatable.')
    parser.add_argument('--date', help='ISO date; otherwise project date, existing summary date, then local calendar date.')
    args = parser.parse_args()
    excluded = tuple(value.replace('\\', '/').rstrip('/') + '/' for value in args.exclude_prefix)
    if any(value.startswith('/') or '..' in value.split('/') or ':' in value or value == '/' for value in excluded):
        parser.error('Exclusions must be repository-relative directory prefixes.')
    output = ROOT / 'knowledge/reading_index.jsonl'
    summary_path = ROOT / 'knowledge/reading_index_summary.json'
    old = [json.loads(line) for line in output.read_text(encoding='utf-8-sig').splitlines() if line.strip()] if output.exists() else []
    if any(not isinstance(row, dict) for row in old):
        raise ValueError('Existing reading index rows must be objects')
    manual = [row for row in old if not (re.fullmatch(r'TITLE_[0-9a-f]{16}', str(row.get('id', ''))) and
              isinstance(row.get('title_variants'), list) and isinstance(row.get('source_observations'), list))]
    curated_title_count = sum(isinstance(row.get('title_variants'), list) and
                              isinstance(row.get('source_observations'), list) for row in manual)
    project = json.loads((ROOT/'knowledge/project.json').read_text(encoding='utf-8-sig'))
    previous_summary = json.loads(summary_path.read_text(encoding='utf-8-sig')) if summary_path.exists() else {}
    def valid_date(value):
        try:
            return date.fromisoformat(value).isoformat() if isinstance(value,str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}',value) else None
        except ValueError:
            return None
    if args.date and not valid_date(args.date):
        parser.error('--date must be YYYY-MM-DD')
    summary_date = valid_date(args.date) or valid_date(project.get('date')) or valid_date(previous_summary.get('date')) or date.today().isoformat()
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
    index_bytes = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'))+'\n' for row in records+manual).encode('utf-8')
    summary = {'schema': 'virtualst.reading_lookup.v1',
        'date': summary_date,
        'source_files_with_title_rows': len(source_pins), 'title_observations': observations,
        'normalized_title_groups': len(records), 'malformed_rows': errors,
        'manual_records_preserved': len(manual), 'total_index_rows': len(records)+len(manual),
        'preserved_curated_title_rows': curated_title_count,
        'preserved_provenance_or_other_rows': len(manual)-curated_title_count,
        'regenerated_title_rows': len(records),
        'preservation_policy': 'Non-generated IDs and all their fields remain unchanged. Curated titles may alias regenerated title groups; rows are retrieval locators, not independent studies.',
        'canonical_studies_rows': sum(1 for t in (ROOT/'literature/studies.jsonl').read_text(encoding='utf-8-sig').splitlines() if t.strip()),
        'master_2026_rows': sum(1 for t in (ROOT/'literature/refresh_20260929/master_2026_sources_v002.jsonl').read_text(encoding='utf-8-sig').splitlines() if t.strip()),
        'policy': 'Retrieval aid across VST, adjacent and theory sources. No automatic depth upgrade, full-read claim, complete coverage or independent-study count.',
        'excluded_active_writer_prefixes': list(excluded),
        'index': {'path': output.relative_to(ROOT).as_posix(), 'bytes': len(index_bytes), 'sha256': sha(index_bytes)},
        'source_pins': source_pins}
    summary_bytes = (json.dumps(summary,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    # Prepare both complete payloads before replacing either authoritative file.
    suffix = '.'+uuid.uuid4().hex+'.pending'
    pending_index, pending_summary = output.with_name(output.name+suffix), summary_path.with_name(summary_path.name+suffix)
    pending_index.write_bytes(index_bytes)
    pending_summary.write_bytes(summary_bytes)
    pending_index.replace(output)
    pending_summary.replace(summary_path)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['source_pins','index']}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
