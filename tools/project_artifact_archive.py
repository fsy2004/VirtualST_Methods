"""Explicit-plan payload catalogue. Never deletes files; recycle is external.

Plan schema project_artifact_archive.plan.v1:
  repo: absolute directory; capsule_id: stable nonempty identifier;
  allowed_closed_roots: nonempty repo-relative directories;
  protected_prefixes: nonempty repo-relative directories;
  records: [{path, bytes, declared_sha256, bank_manifest, ...metadata}].
All records are payload files within audited closed roots. Additional metadata
is retained. ROOT must audit closure/protection before supplying this plan.
CLI: prepare PLAN CATALOGUE; verify CATALOGUE; locate CATALOGUE LOGICAL_PATH;
     restore CATALOGUE LOGICAL_PATH
prepare writes an exclusive recovery catalogue before any external recycling.
verify emits a fresh exact recycle list. Revalidate immediately before recycle;
the caller must prevent concurrent writers during verification and recycling.
"""
import argparse
import hashlib
import gzip
import json
import os
from pathlib import Path
import stat
import sys

PLAN = 'project_artifact_archive.plan.v1'
CATALOGUE = 'project_artifact_archive.catalogue.v1'
CHUNK = 1024 * 1024
JSON_CAP = 128 * 1024 * 1024


def read_json(path):
    def unique(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError('Duplicate JSON key')
            value[key] = item
        return value
    opener = gzip.open if str(path).endswith('.json.gz') else open
    with opener(plain(path), 'rb') as stream:
        raw = stream.read(JSON_CAP + 1)
    if len(raw) > JSON_CAP:
        raise ValueError('JSON exceeds 128 MiB uncompressed cap')
    return json.loads(raw.decode('utf-8-sig'), object_pairs_hook=unique)


def plain(path, missing=False):
    path = Path(os.path.abspath(path))
    for item in (path, *path.parents):
        try:
            info = item.lstat()
        except FileNotFoundError:
            if missing:
                continue
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Symlink/junction/reparse path rejected: ' + str(item))
    return path


def relative(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise ValueError('Canonical forward-slash relative path required')
    p = Path(value)
    if p.is_absolute() or any(x in ('', '.', '..') for x in value.split('/')):
        raise ValueError('Path escape or alias rejected')
    if any(x.endswith((' ', '.')) for x in value.split('/')):
        raise ValueError('Windows path alias rejected')
    return p


def below(path, prefix):
    return path == prefix or path.is_relative_to(prefix)


def policy(document):
    repo = Path(document['repo'])
    if not repo.is_absolute():
        raise ValueError('Absolute repo required')
    repo = plain(repo)
    if not repo.is_dir():
        raise ValueError('Repository directory required')
    roots = document['allowed_closed_roots']
    protected = document['protected_prefixes']
    if not isinstance(roots, list) or not roots or not isinstance(protected, list) or not protected:
        raise ValueError('Explicit nonempty closed roots and protected prefixes required')
    roots = [plain(repo / relative(x)) for x in roots]
    protected = [plain(repo / relative(x), missing=True) for x in protected]
    if any(not p.is_dir() for p in roots):
        raise ValueError('Closed root must be a directory')
    if not isinstance(document['capsule_id'], str) or not document['capsule_id'].strip():
        raise ValueError('capsule_id required')
    return repo, roots, protected


def checked_path(name, rules, missing=False):
    repo, roots, protected = rules
    path = plain(repo / relative(name), missing=missing)
    if not below(path, repo) or not any(below(path, r) for r in roots):
        raise ValueError('Outside explicit closed roots')
    if any(below(path, p) for p in protected):
        raise ValueError('Protected path rejected')
    return path


def signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_nlink)


def digest(path):
    path = plain(path)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
        raise ValueError('Single-link regular file required')
    h, count = hashlib.sha256(), 0
    with path.open('rb') as stream:
        opened = os.fstat(stream.fileno())
        # Windows path-stat and handle-stat ctime precision can differ.
        if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
            raise ValueError('Changed source before read')
        while block := stream.read(CHUNK):
            h.update(block)
            count += len(block)
        if signature(os.fstat(stream.fileno())) != signature(opened):
            raise ValueError('Changed source during read')
    if signature(plain(path).stat()) != signature(before) or count != before.st_size:
        raise ValueError('Changed source after read')
    return count, h.hexdigest()


def expected(row):
    size, sha = row['bytes'], row['declared_sha256']
    if type(size) is not int or size < 0 or not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('Exact bytes and lowercase SHA256 required')
    return size, sha


def check(row, path):
    if digest(path) != expected(row):
        raise ValueError('Declared bytes/SHA256 mismatch: ' + str(path))


def exclusive_json(path, value):
    path = plain(path, missing=True)
    raw = (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf8')
    if len(raw) > JSON_CAP:
        raise ValueError('JSON exceeds 128 MiB uncompressed cap')
    with path.open('xb') as stream:
        if str(path).endswith('.json.gz'):
            with gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as compressed:
                compressed.write(raw)
        else:
            stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return dict(uncompressed_bytes=len(raw), uncompressed_sha256=hashlib.sha256(raw).hexdigest(),
                stored_bytes=path.stat().st_size)


def progress_event(enabled, stage, count, size):
    if enabled and count % 1000 == 0:
        print(json.dumps(dict(stage=stage, files=count, verified_bytes=size)), file=sys.stderr, flush=True)


def prepare(plan, destination, progress=False):
    if plan['schema'] != PLAN:
        raise ValueError('Unknown plan schema')
    rules = policy(plan)
    records = plan['records']
    if not isinstance(records, list) or not records:
        raise ValueError('Explicit records required')
    seen, groups, rows = set(), {}, []
    amount = 0
    for count, row in enumerate(records, 1):
        path = checked_path(row['path'], rules)
        key = str(path).casefold()
        if key in seen:
            raise ValueError('Duplicate logical path')
        seen.add(key)
        check(row, path)
        amount += row['bytes']
        progress_event(progress, 'prepare', count, amount)
        groups.setdefault(expected(row), []).append(row)
    for key, members in groups.items():
        # All choices are existing original payload paths; never stage copies.
        canonical = min(members, key=lambda r: r['path'])['path']
        for row in members:
            rows.append(dict(row, canonical_retained_physical_path=canonical,
                             capsule_id=plan['capsule_id']))
    catalogue = {k: plan[k] for k in ('repo', 'capsule_id', 'allowed_closed_roots', 'protected_prefixes')}
    catalogue.update(schema=CATALOGUE, records=rows,
                     recovery='Restore missing logical payload from retained canonical; old metadata is unchanged')
    # Full second pass catches changes since initial grouping, before publication.
    report = verify(catalogue, progress=progress)
    report['catalogue_json'] = exclusive_json(destination, catalogue)
    return report


def verify(catalogue, progress=False):
    if catalogue['schema'] != CATALOGUE:
        raise ValueError('Unknown catalogue schema')
    rules = policy(catalogue)
    rows = catalogue['records']
    by_path = {r['path']: r for r in rows}
    if len(by_path) != len(rows):
        raise ValueError('Duplicate catalogue path')
    verified, recycle, missing = set(), [], []
    total = 0
    for count, row in enumerate(rows, 1):
        progress_event(progress, 'verify', count-1, total) if count > 1 else None
        name = row['canonical_retained_physical_path']
        canonical = by_path.get(name)
        if canonical is None or canonical['canonical_retained_physical_path'] != name or expected(canonical) != expected(row):
            raise ValueError('Unbound canonical payload')
        if row['capsule_id'] != catalogue['capsule_id']:
            raise ValueError('Capsule identity mismatch')
        cp = checked_path(name, rules)
        if name not in verified:
            check(canonical, cp)
            verified.add(name)
            total += canonical['bytes']
        lp = checked_path(row['path'], rules, missing=True)
        if row['path'] == name:
            continue
        if not lp.exists():
            missing.append(row['path'])
            continue
        check(row, lp)
        total += row['bytes']
        recycle.append(dict(path=str(lp), logical_path=row['path'], bytes=row['bytes'],
                            sha256=row['declared_sha256'], canonical_retained_physical_path=str(cp)))
    return dict(capsule_id=catalogue['capsule_id'], action='REVIEW_ONLY_NO_DELETION',
                verified_bytes=total, recycle_bytes=sum(r['bytes'] for r in recycle),
                recycle_candidates=recycle, already_missing_logical_paths=missing)


def locate(catalogue, logical):
    if catalogue['schema'] != CATALOGUE:
        raise ValueError('Unknown catalogue schema')
    rules = policy(catalogue)
    rows = catalogue['records']
    index = {}
    for item in rows:
        key = str(relative(item['path'])).casefold()
        if key in index:
            raise ValueError('Duplicate catalogue logical path')
        index[key] = item
    row = index.get(str(relative(logical)).casefold())
    if row is None:
        raise KeyError(logical)
    name = row['canonical_retained_physical_path']
    canonical = index.get(str(relative(name)).casefold())
    if (canonical is None or canonical['path'] != name or
            canonical['canonical_retained_physical_path'] != name or
            expected(canonical) != expected(row) or
            row['capsule_id'] != catalogue['capsule_id'] or
            canonical['capsule_id'] != catalogue['capsule_id']):
        raise ValueError('Unbound canonical payload or capsule')
    cp = checked_path(name, rules, missing=True)
    old = checked_path(row['path'], rules, missing=True)
    path = old if old.exists() else cp
    check(row, path)
    return row, path


def restore(catalogue, logical):
    row, source = locate(catalogue, logical)
    target = checked_path(logical, policy(catalogue), missing=True)
    if target.exists():
        return dict(path=str(target), status='ALREADY_PRESENT_VERIFIED')
    # Parent must survive; no reconstruction of unknown directory structure.
    plain(target.parent)
    with source.open('rb') as src, target.open('xb') as dst:
        while block := src.read(CHUNK):
            dst.write(block)
        dst.flush()
        os.fsync(dst.fileno())
    check(row, target)
    check(row, source)
    return dict(path=str(target), status='RESTORED_FULL_SHA256_VERIFIED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify', 'locate', 'restore'))
    parser.add_argument('document')
    parser.add_argument('argument', nargs='?')
    parser.add_argument('--progress', action='store_true')
    args = parser.parse_args()
    document = read_json(args.document)
    if args.command == 'prepare':
        if not args.argument:
            parser.error('prepare requires exclusive catalogue output')
        result = prepare(document, args.argument, progress=args.progress)
    elif args.command == 'verify':
        result = verify(document, progress=args.progress)
    elif args.command == 'locate':
        row, path = locate(document, args.argument)
        result = dict(logical_path=row['path'], physical_path=str(path))
    else:
        result = restore(document, args.argument)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
