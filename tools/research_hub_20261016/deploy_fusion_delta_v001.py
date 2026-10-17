"""Validate and exclusively deploy the frozen run01 delta; no scientific imports.

Python 3.12, standard library only. All archive/card/source checks and destination
conflict checks precede writes. Failures preserve any newly created files, so a
retry accepts only byte-identical survivors. The transfer manifest stays in RAM.
"""
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
import argparse
import json
import os
import re
import stat
import sys
import zipfile
import zlib


MAX_ARCHIVE = 5 * 1024**2
MAX_SOURCE_TOTAL = 10 * 1024**2
OLD_SOURCE_COUNT = 179
SCOPE = 'work/research_hub_20261016/fusion_native_server_v001/run01'
CARD = SCOPE + '/prepared_card.json'
RELEASE = SCOPE + '/owner_release.json'
MANIFEST = 'fusion_transfer_manifest.json'
NEW_FILES = frozenset(
    'src/virtualst/fused_native_v001/' + name + '.py'
    for name in ('__init__', 'contracts', 'joint', 'model', 'persistence', 'reference', 'training')
) | frozenset(
    'tools/research_hub_20261016/' + name + '.py'
    for name in ('fusion_native_io_v001', 'run_fusion_native_v001', 'verify_fusion_native_v001')
) | frozenset(
    'knowledge/research_hub_20261016/' + name
    for name in ('fusion_native_protocol_v001.md', 'fusion_native_protocol_v002.md',
                 'fusion_theory_v001.md', 'fusion_theory_v001.json', 'fusion_literature_intake_v001.json')
) | frozenset((
    'coordination/research_hub_20261016/FUSION_SOURCE_SLICE_v001.md',
    'coordination/research_hub_20261016/FUSION_OUTPUTS_v001.md',
    'knowledge/method_construction_20261016/fused_native_v001/completion_v002.json',
))
PAYLOAD_FILES = NEW_FILES | {CARD, RELEASE}
HEX = re.compile(r'[0-9a-f]{64}\Z')
RESERVED = re.compile(r'(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?\Z', re.I)


def require(condition, code):
    if not condition:
        raise ValueError(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return sha256(canonical(value)).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'DUPLICATE_JSON_KEY')
        result[key] = value
    return result


def reject_constant(_):
    raise ValueError('NONFINITE_JSON')


def json_object(data):
    value = json.loads(data.decode('utf-8'), object_pairs_hook=unique_object, parse_constant=reject_constant)
    require(isinstance(value, dict), 'JSON_OBJECT_REQUIRED')
    return value


def portable(relative):
    require(isinstance(relative, str) and 0 < len(relative) <= 512, 'RELATIVE_PATH_REQUIRED')
    require('\\' not in relative and ':' not in relative, 'NONPORTABLE_PATH')
    require(all(ord(char) >= 32 and ord(char) != 127 for char in relative), 'PATH_CONTROL_CHARACTER')
    pure = PurePosixPath(relative)
    parts = relative.split('/')
    require(not pure.is_absolute() and all(part not in ('', '.', '..') for part in parts), 'UNSAFE_PATH')
    require(pure.as_posix() == relative, 'NONCANONICAL_PATH')
    require(all(not part.endswith((' ', '.')) and RESERVED.fullmatch(part) is None for part in parts),
            'WINDOWS_PATH_ALIAS')
    return relative


def plain(info):
    require(not stat.S_ISLNK(info.st_mode), 'FILESYSTEM_SYMLINK')
    require(not (getattr(info, 'st_file_attributes', 0) & 0x400), 'FILESYSTEM_REPARSE_POINT')


def plain_ancestors(path):
    """Inspect lexical ancestors before any resolve/open that could follow links."""
    require(path.is_absolute(), 'ABSOLUTE_FILESYSTEM_PATH_REQUIRED')
    require('..' not in path.parts, 'FILESYSTEM_PARENT_COMPONENT')
    for item in reversed((path, *path.parents)):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        plain(info)
        if item != path:
            require(stat.S_ISDIR(info.st_mode), 'ANCESTOR_NOT_DIRECTORY')


def read_stream(stream, limit):
    data = stream.read(limit + 1)
    require(len(data) <= limit, 'FILE_BYTE_CAP')
    return data


class SafeRoot:
    """On POSIX, anchor every traversal at directory fds with O_NOFOLLOW."""
    def __init__(self, root):
        plain_ancestors(root)
        require(stat.S_ISDIR(root.lstat().st_mode), 'ROOT_NOT_DIRECTORY')
        self.root = root
        self.fd = None
        if os.name == 'posix':
            require(hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY'), 'NO_SAFE_DIRECTORY_API')
            self.fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            require(stat.S_ISDIR(os.fstat(self.fd).st_mode), 'ROOT_NOT_DIRECTORY')

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    @contextmanager
    def parent(self, relative, create=False):
        parts = portable(relative).split('/')
        if self.fd is not None:
            current = os.dup(self.fd)
            try:
                for part in parts[:-1]:
                    if create:
                        try:
                            os.mkdir(part, mode=0o755, dir_fd=current)
                        except FileExistsError:
                            pass
                    next_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
                    os.close(current)
                    current = next_fd
                    require(stat.S_ISDIR(os.fstat(current).st_mode), 'PARENT_NOT_DIRECTORY')
                yield current, parts[-1]
            finally:
                os.close(current)
        else:
            current = self.root
            for part in parts[:-1]:
                current = current / part
                if create:
                    try:
                        current.mkdir()
                    except FileExistsError:
                        pass
                plain_ancestors(current)
                require(stat.S_ISDIR(current.lstat().st_mode), 'PARENT_NOT_DIRECTORY')
            plain_ancestors(current)
            yield None, str(current / parts[-1])

    def read(self, relative, limit, missing_ok=False):
        try:
            with self.parent(relative) as (directory, name):
                if directory is None:
                    plain_ancestors(Path(name))
                flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
                descriptor = os.open(name, flags, dir_fd=directory)
                with os.fdopen(descriptor, 'rb') as stream:
                    info = os.fstat(stream.fileno())
                    plain(info)
                    require(stat.S_ISREG(info.st_mode) and info.st_size <= limit, 'REGULAR_BOUNDED_FILE_REQUIRED')
                    data = read_stream(stream, limit)
                    require(len(data) == info.st_size, 'FILE_CHANGED_DURING_READ')
                    return data
        except FileNotFoundError:
            if missing_ok:
                return None
            raise

    def create(self, relative, data):
        with self.parent(relative, create=True) as (directory, name):
            if directory is None:
                plain_ancestors(Path(name))
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
            try:
                descriptor = os.open(name, flags, 0o644, dir_fd=directory)
            except FileExistsError:
                require(self.read(relative, MAX_ARCHIVE) == data, 'EXISTING_FILE_DIFFERS')
                return False
            with os.fdopen(descriptor, 'wb') as stream:
                require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), 'NEW_FILE_NOT_REGULAR')
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            return True


def pin(row):
    require(isinstance(row, dict) and set(row) == {'path', 'bytes', 'sha256'}, 'EXACT_PIN_FIELDS_REQUIRED')
    portable(row['path'])
    require(type(row['bytes']) is int and 0 <= row['bytes'] < MAX_ARCHIVE, 'PIN_SIZE_CAP')
    require(isinstance(row['sha256'], str) and HEX.fullmatch(row['sha256']), 'PIN_SHA256_REQUIRED')
    return row


def check_bytes(data, row):
    require(len(data) == row['bytes'] and sha256(data).hexdigest() == row['sha256'], 'PIN_CONTENT_DIFFERS')


def unpack(data):
    payload = {}
    with zipfile.ZipFile(BytesIO(data), 'r') as archive:
        members = archive.infolist()
        require(len(members) == len(PAYLOAD_FILES) + 1, 'EXACT_ARCHIVE_MEMBER_COUNT_REQUIRED')
        seen = set()
        total = 0
        compressed = 0
        for info in members:
            name = portable(info.orig_filename)
            require(name == info.filename and name in PAYLOAD_FILES | {MANIFEST}, 'ARCHIVE_PATH_NOT_ALLOWED')
            require(name.casefold() not in seen, 'DUPLICATE_ARCHIVE_MEMBER')
            seen.add(name.casefold())
            mode = (info.external_attr >> 16) & 0xffff
            require(stat.S_IFMT(mode) in (0, stat.S_IFREG) and not info.is_dir(), 'ARCHIVE_NONREGULAR_MEMBER')
            require(not (info.external_attr & (0x400 | 0x10)), 'ARCHIVE_REPARSE_OR_DIRECTORY_MEMBER')
            require(not (info.flag_bits & 1), 'ENCRYPTED_ARCHIVE_MEMBER')
            require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), 'ARCHIVE_COMPRESSION_NOT_ALLOWED')
            require(0 <= info.file_size < MAX_ARCHIVE and 0 <= info.compress_size < MAX_ARCHIVE, 'ARCHIVE_MEMBER_BYTE_CAP')
            total += info.file_size
            compressed += info.compress_size
            require(total < MAX_ARCHIVE and compressed < MAX_ARCHIVE, 'ARCHIVE_TOTAL_BYTE_CAP')
        require({info.filename for info in members} == PAYLOAD_FILES | {MANIFEST}, 'EXACT_ARCHIVE_MEMBER_SET_REQUIRED')
        for info in members:
            with archive.open(info, 'r') as stream:
                content = read_stream(stream, info.file_size)
            require(len(content) == info.file_size, 'ARCHIVE_MEMBER_SIZE_DIFFERS')
            require((zlib.crc32(content) & 0xffffffff) == info.CRC, 'ARCHIVE_CRC_DIFFERS')
            payload[info.filename] = content
    transfer = json_object(payload.pop(MANIFEST))
    require(set(transfer) == {'schema', 'card_id', 'files'} and
            transfer['schema'] == 'virtualst.fusion.transfer.v001', 'TRANSFER_SCHEMA_FIELDS')
    require(isinstance(transfer['files'], list) and len(transfer['files']) == len(PAYLOAD_FILES), 'TRANSFER_PIN_COUNT')
    rows = [pin(row) for row in transfer['files']]
    require([row['path'] for row in rows] == sorted(PAYLOAD_FILES), 'TRANSFER_EXACT_SORTED_FILES')
    for row in rows:
        check_bytes(payload[row['path']], row)
    return payload, transfer


def check_card(root, payload, transfer):
    card = json_object(payload[CARD])
    require(card.get('schema') == 'virtualst.fusion.native_card.v001', 'CARD_SCHEMA')
    require(card.get('card_id') == digest({key: value for key, value in card.items() if key != 'card_id'}),
            'CARD_ID_DIFFERS')
    require(transfer['card_id'] == card['card_id'], 'TRANSFER_CARD_ID_DIFFERS')
    require(card.get('authority') == 'D234' and card.get('output_relative') == SCOPE + '/output', 'CARD_SCOPE_AUTHORITY')
    fit, held = ['A1', 'B1', 'C1', 'D1'], ['E1', 'F1', 'G2', 'H1']
    arms = ['direct_mean', 'reference_mean', 'fused_joint']
    require(card.get('arm_ids') == arms and card.get('fit_case_ids') == fit and card.get('held_case_ids') == held,
            'CARD_FINITE_ARMS_CASES')
    cases = card.get('cases')
    require(isinstance(cases, list) and len(cases) == 8 and all(isinstance(case, dict) for case in cases), 'CARD_CASES')
    require([case.get('case_id') for case in cases] == fit + held, 'CARD_CASE_ORDER')
    patients = [case.get('patient_id') for case in cases]
    require(all(isinstance(patient, str) and patient for patient in patients) and len(set(patients)) == 8,
            'CARD_DISTINCT_PATIENT_GROUPS')
    controls = card.get('controls')
    require(isinstance(controls, dict) and set(controls) == set(arms) and
            all(isinstance(controls[arm], list) and len(controls[arm]) == 2 for arm in arms), 'CARD_FINITE_CONTROLS')
    rows = card.get('source_pins')
    require(isinstance(rows, list) and len(rows) == OLD_SOURCE_COUNT + len(NEW_FILES), 'SOURCE_PIN_COUNT')
    rows = [pin(row) for row in rows]
    paths = [row['path'] for row in rows]
    require(paths == sorted(paths) and len(set(path.casefold() for path in paths)) == len(paths), 'SOURCE_PIN_ORDER_UNIQUENESS')
    require(NEW_FILES <= set(paths), 'NEW_SOURCE_PIN_CLOSURE')
    old = set(paths) - NEW_FILES
    require(len(old) == OLD_SOURCE_COUNT and all(path.startswith('src/') and path.endswith('.py') and
            not path.startswith('src/virtualst/fused_native_v001/') for path in old), 'OLD_SOURCE_PIN_CLOSURE')
    require(sum(row['bytes'] for row in rows) <= MAX_SOURCE_TOTAL, 'SOURCE_TOTAL_BYTE_CAP')
    require(card.get('source_digest') == digest(rows), 'SOURCE_DIGEST_DIFFERS')
    for row in rows:
        content = payload[row['path']] if row['path'] in NEW_FILES else root.read(row['path'], row['bytes'])
        check_bytes(content, row)
    release = json_object(payload[RELEASE])
    require(release == {
        'schema': 'virtualst.fusion.owner_release.v001', 'card_id': card['card_id'],
        'source_digest': card['source_digest'], 'authority': 'D234',
        'allowed_stage': 'one_finite_actual_micro', 'invocations': 1,
    } and type(release['invocations']) is int, 'EXACT_OWNER_RELEASE_REQUIRED')
    return card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--archive', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--card', required=True)
    parser.add_argument('--release', required=True)
    args = parser.parse_args()
    require(sys.version_info[:2] == (3, 12), 'PYTHON_312_REQUIRED')
    require(args.card == CARD and args.release == RELEASE, 'EXACT_RUN01_CARD_RELEASE_PATHS_REQUIRED')
    require(HEX.fullmatch(args.sha256) is not None, 'EXACT_ARCHIVE_SHA256_REQUIRED')
    root_path = Path(args.root)
    archive_path = Path(os.path.abspath(args.archive))
    plain_ancestors(archive_path)
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0)
    descriptor = os.open(archive_path, flags)
    with os.fdopen(descriptor, 'rb') as stream:
        info = os.fstat(stream.fileno())
        plain(info)
        require(stat.S_ISREG(info.st_mode) and 0 < info.st_size < MAX_ARCHIVE, 'ARCHIVE_REGULAR_SIZE_CAP')
        archive_bytes = read_stream(stream, MAX_ARCHIVE - 1)
        require(len(archive_bytes) == info.st_size, 'ARCHIVE_CHANGED_DURING_READ')
    require(sha256(archive_bytes).hexdigest() == args.sha256, 'ARCHIVE_SHA256_DIFFERS')
    payload, transfer = unpack(archive_bytes)
    root = SafeRoot(root_path)
    try:
        card = check_card(root, payload, transfer)
        for relative, content in sorted(payload.items()):
            existing = root.read(relative, MAX_ARCHIVE, missing_ok=True)
            require(existing is None or existing == content, 'EXISTING_FILE_DIFFERS')
        created = sum(root.create(relative, content) for relative, content in sorted(payload.items()))
        for relative, content in sorted(payload.items()):
            require(root.read(relative, MAX_ARCHIVE) == content, 'POSTWRITE_CONTENT_DIFFERS')
        # Recheck all old and NEW pins after deployment without importing any source.
        check_card(root, payload, transfer)
        print(json.dumps(dict(status='DEPLOYED_VALIDATED_NOT_INVOKED', archive_sha256=args.sha256,
                              card_id=card['card_id'], source_digest=card['source_digest'],
                              source_file_count=len(card['source_pins']), old_source_file_count=OLD_SOURCE_COUNT,
                              new_source_file_count=len(NEW_FILES), transfer_file_count=len(payload),
                              created_file_count=created, identical_file_count=len(payload) - created,
                              scientific_invocations=0), sort_keys=True, separators=(',', ':')))
    finally:
        root.close()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # A code/type only: never print archive or source contents or arbitrary paths.
        code = str(error) if isinstance(error, ValueError) and re.fullmatch(r'[A-Z0-9_]+', str(error)) else type(error).__name__
        print(json.dumps(dict(status='REFUSED', error=code, scientific_invocations=0),
                         sort_keys=True, separators=(',', ':')))
        raise SystemExit(1)
