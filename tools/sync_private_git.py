"""Synchronize inspected native Git objects through gh's Git Data API.

Use only after human/agent inspection of committed scope. Requires an explicit
expected remote tip and verified owned private repository. Never force-updates,
deletes, follows working-tree payloads, reads credentials, or rewrites commits.
Docs: https://docs.github.com/en/rest/git/{blobs,trees,commits,refs}
"""
import argparse
import base64
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = 'fsy2004/VirtualST_Methods'
BLOCKED = re.compile(r'(^|/)(data|datasets|work|weights|cache|checkpoints|\.git)(/|$)|\.(pdf|npy|npz|h5ad?|hdf5|loom|zarr|pt|pth|pkl|pickle|zip|tar|gz|parquet|ckpt|safetensors|tiff?|svs|ndpi|rds|rdata|bam|fastq|fq|bin|onnx|keras|pem|key|p12)$|(^|/)\.env', re.I)


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def api(endpoint, method='GET', payload=None):
    route = f'repos/{REPO}' + ('/' + endpoint if endpoint else '')
    command = ['gh', 'api', route, '-X', method,
               '-H', 'Accept: application/vnd.github+json', '-H', 'X-GitHub-Api-Version: 2022-11-28']
    if payload is not None:
        command += ['--input', '-']
    result = subprocess.run(command, input=None if payload is None else json.dumps(payload).encode('utf-8'),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(f'GitHub API {method} {endpoint} failed: {result.stderr.decode(errors="replace")}')
    return json.loads(result.stdout)


def person(raw):
    match = re.fullmatch(r'(.*) <([^<>]+)> (\d+) ([+-]\d{4})', raw)
    if not match:
        raise ValueError('Unsupported Git identity syntax')
    name, email, epoch, offset = match.groups()
    minutes = (int(offset[1:3]) * 60 + int(offset[3:])) * (1 if offset[0] == '+' else -1)
    date = datetime.fromtimestamp(int(epoch), timezone(timedelta(minutes=minutes))).isoformat(timespec='seconds')
    return {'name': name, 'email': email, 'date': date}


def commit_payload(sha):
    raw = git('cat-file', 'commit', sha).decode('utf-8')
    headers, message = raw.split('\n\n', 1)
    values = {}
    parents = []
    for line in headers.splitlines():
        key, value = line.split(' ', 1)
        if key == 'parent':
            parents.append(value)
        else:
            if key not in {'tree', 'author', 'committer'}:
                raise ValueError('Signed/encoded/unsupported commit; use a suitable native transport instead')
            values[key] = value
    if len(parents) != 1:
        raise ValueError('This scoped synchronization accepts one-parent commits only')
    return {'tree': values['tree'], 'parents': parents, 'message': message,
            'author': person(values['author']), 'committer': person(values['committer'])}


def changed_entries(parent, target):
    raw = git('diff-tree', '--no-commit-id', '--no-abbrev', '-r', '--raw', '-z', parent, target).split(b'\0')
    entries = []
    for index in range(0, len(raw) - 1, 2):
        header, path = raw[index].decode(), raw[index + 1].decode('utf-8')
        oldmode, mode, oldsha, sha, status = header[1:].split()
        if status.startswith('D'):
            raise ValueError('Deletion outside this synchronization scope: ' + path)
        if status not in {'A', 'M'} or mode not in {'100644', '100755'} or BLOCKED.search(path):
            raise ValueError('Disallowed committed path/type: ' + path)
        ignored = subprocess.run(['git', '-C', str(ROOT), 'check-ignore', '--no-index', '-q', '--', path],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if ignored.returncode == 0:
            raise ValueError('Ignored committed payload disallowed: ' + path)
        if ignored.returncode not in {0, 1}:
            raise ValueError('Ignore-policy check failed; refusing payload: ' + path)
        payload = git('cat-file', 'blob', sha)
        if len(payload) > 5 * 1024 * 1024 or b'\0' in payload:
            raise ValueError('Large/binary payload disallowed: ' + path)
        payload.decode('utf-8')
        entries.append(({'path': path, 'mode': mode, 'type': 'blob', 'sha': sha}, payload))
    return entries


def require_ignored_record(path):
    relative = path.relative_to(ROOT).as_posix()
    check = subprocess.run(['git', '-C', str(ROOT), 'check-ignore', '--no-index', '-q', '--', relative],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if check.returncode != 0:
        raise ValueError('Local record must pass actual ignore policy before remote mutation: ' + relative)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-remote', required=True)
    parser.add_argument('--target', default='HEAD')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--scope', help='JSON inspected scope: target, reviewed=true, entries[{commit,path,sha,bytes}]')
    parser.add_argument('--receipt', default='work/paradigm_reset_20261012/private_sync.json')
    args = parser.parse_args()
    receipt = (ROOT / args.receipt).resolve()
    if ROOT.resolve() not in receipt.parents or not receipt.relative_to(ROOT).as_posix().startswith('work/'):
        raise ValueError('Receipt destination must be in ignored repository work/')
    require_ignored_record(receipt)
    base = args.expected_remote
    if not re.fullmatch('[0-9a-f]{40}', base):
        raise ValueError('Expected full native remote commit identity')
    target = git('rev-parse', args.target).decode().strip()
    metadata = api('')
    login = json.loads(subprocess.check_output(['gh', 'api', 'user']))['login']
    if not metadata['private'] or metadata['owner']['login'] != login or metadata['full_name'] != REPO:
        raise ValueError('Owned private repository verification failed')
    remote = api('git/ref/heads/main')['object']['sha']
    if remote != base:
        raise ValueError('Remote changed since expected tip; inspect before synchronization')
    subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', base, target], check=True)
    chain = git('rev-list', '--reverse', base + '..' + target).decode().splitlines()
    inspected = []
    expected_parent = base
    for sha in chain:
        native = commit_payload(sha)
        if native['parents'] != [expected_parent]:
            raise ValueError('Nonlinear commit history outside scoped synchronization')
        entries = changed_entries(expected_parent, sha)
        inspected.append((sha, native, entries))
        expected_parent = sha
    summary = {'repository': REPO, 'private': True, 'base': base, 'target': target,
               'commits': len(chain), 'changed_files': sum(len(e) for _, _, e in inspected),
               'bytes': sum(len(data) for _, _, entries in inspected for _, data in entries),
               'force': False, 'applied': False,
               'payload_check': 'UTF8/size/type/extension/.gitignore plus explicit inspected blob scope; no automatic semantic raw-data certification'}
    if not args.apply:
        print(json.dumps(summary))
        return
    if not args.scope:
        raise ValueError('Apply requires explicit inspected scope manifest')
    scope_path = (ROOT / args.scope).resolve()
    if ROOT.resolve() not in scope_path.parents or not scope_path.relative_to(ROOT).as_posix().startswith('work/'):
        raise ValueError('Scope must be a local ignored work/ review record')
    require_ignored_record(scope_path)
    scope = json.loads(scope_path.read_text(encoding='utf-8-sig'))
    actual_entries = [{'commit': sha, 'path': entry['path'], 'sha': entry['sha'], 'bytes': len(data)}
                      for sha, _, entries in inspected for entry, data in entries]
    if scope.get('target') != target or scope.get('reviewed') is not True or scope.get('entries') != actual_entries:
        raise ValueError('Inspected scope does not bind exact committed blobs')
    receipt.parent.mkdir(parents=True, exist_ok=True)
    pending_path = receipt.with_name(receipt.name + '.pending')
    require_ignored_record(pending_path)
    if pending_path.exists():
        raise ValueError('Pending receipt already exists; inspect recovery state before retry')
    # Reserve/write the concrete destination before any remote mutation. Existing
    # receipts are never silently overwritten; a later failure leaves this record.
    with receipt.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(summary, status='IN_PROGRESS_OUTCOME_UNVERIFIED', recovery='Read actual remote main ref before any retry; exception may occur after ref update'), indent=2) + '\n')
    with pending_path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(summary, status='IN_PROGRESS_OUTCOME_UNVERIFIED', recovery='Read actual remote main ref before any retry; exception may occur after ref update'), indent=2) + '\n')
    parent_tree = api('git/commits/' + base)['tree']['sha']
    for sha, native, entries in inspected:
        tree_entries = []
        for entry, data in entries:
            blob = api('git/blobs', 'POST', {'content': base64.b64encode(data).decode(), 'encoding': 'base64'})
            if blob['sha'] != entry['sha']:
                raise ValueError('Native blob identity mismatch; ref not updated')
            tree_entries.append(entry)
        tree = api('git/trees', 'POST', {'base_tree': parent_tree, 'tree': tree_entries})
        if tree['sha'] != native['tree']:
            raise ValueError('Native tree identity mismatch; ref not updated')
        committed = api('git/commits', 'POST', native)
        if committed['sha'] != sha:
            raise ValueError('Native commit identity mismatch; ref not updated')
        parent_tree = tree['sha']
        print(json.dumps({'prepared_native_commit': sha, 'files': len(entries)}), flush=True)
    if api('git/ref/heads/main')['object']['sha'] != base:
        raise ValueError('Remote advanced during upload; ref not updated')
    api('git/refs/heads/main', 'PATCH', {'sha': target, 'force': False})
    actual = api('git/ref/heads/main')['object']['sha']
    actual_tree = api('git/commits/' + target)['tree']['sha']
    local_tree = git('rev-parse', target + '^{tree}').decode().strip()
    if actual != target or actual_tree != local_tree:
        raise ValueError('Final remote identity verification failed')
    subprocess.run(['git', '-C', str(ROOT), 'update-ref', 'refs/remotes/origin/main', target], check=True)
    summary.update(applied=True, tree=actual_tree, exact_native_commit=True, exact_native_tree=True,
                   verified_utc=datetime.now(timezone.utc).isoformat(), transport='Official Git Data API through gh')
    pending_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    os.replace(pending_path, receipt)
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
