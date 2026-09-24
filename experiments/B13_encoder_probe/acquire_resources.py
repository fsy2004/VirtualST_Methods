"""Acquire only the exact registered local-pilot resources; no model execution."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / 'manifests/encoder_pilot_b13.json'
RECEIPT = ROOT / 'experiments/B13_encoder_probe/acquisition.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def acquire(url, target, size, expected_hash, maximum, out):
    if size > maximum:
        raise ValueError('Registered asset exceeds acquisition cap')
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {'url': url, 'destination': str(target.relative_to(ROOT)), 'expected_bytes': size,
             'publisher_sha256': expected_hash, 'reused': target.exists()}
    out['assets'].append(entry)
    if not target.exists():
        part = target.with_name(target.name + '.partial')
        if part.exists():
            raise FileExistsError(f'Preserved partial needs inspection: {part}')
        start = time.monotonic()
        count = 0
        request = urllib.request.Request(url, headers={'User-Agent': 'VirtualST-local-research/1.0'})
        with urllib.request.urlopen(request, timeout=45) as response, part.open('xb') as dest:
            declared = response.headers.get('Content-Length')
            if declared is not None and int(declared) != size:
                raise ValueError('Publisher response byte count differs from registered asset')
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                if count > size or count > maximum or time.monotonic() - start > 900:
                    raise RuntimeError('Acquisition byte/time cap exceeded')
                dest.write(chunk)
        if count != size:
            raise ValueError('Downloaded byte count mismatch')
        local_hash = digest(part)
        if expected_hash and local_hash != expected_hash:
            raise ValueError('Publisher SHA256 mismatch')
        part.rename(target)
        entry['download_wall_seconds'] = time.monotonic() - start
    if target.stat().st_size != size:
        raise ValueError('Existing asset byte count mismatch')
    entry.update(bytes=target.stat().st_size, local_sha256=digest(target))
    if expected_hash and entry['local_sha256'] != expected_hash:
        raise ValueError('Existing asset SHA256 mismatch')
    entry['hash_boundary'] = 'publisher_verified' if expected_hash else 'locally_computed_no_publisher_digest'
    print(json.dumps(entry), flush=True)


def main():
    raw = MANIFEST.read_bytes()
    manifest = json.loads(raw)
    out = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'manifest_sha256': hashlib.sha256(raw).hexdigest(), 'script_sha256': digest(Path(__file__)),
           'assets': [], 'status': 'running'}
    try:
        wheel = manifest['dependency_artifact']
        wheel_path = ROOT / 'data/runtime/wheels' / wheel['filename']
        acquire(wheel['url'], wheel_path, wheel['bytes'], wheel['publisher_sha256'],
                manifest['maximum_dependency_download_bytes'], out)
        target = ROOT / manifest['runtime_target']
        if target.exists() and any(target.iterdir()):
            raise FileExistsError('Refusing to install over a nonempty isolated runtime target')
        command = [sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                   '--disable-pip-version-check', '--target', str(target), str(wheel_path)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=120)
        out['installation'] = {'command': command, 'returncode': result.returncode,
                               'stdout': result.stdout, 'stderr': result.stderr}
        if result.returncode:
            raise RuntimeError('Isolated wheel installation failed')
        acquire(manifest['url'], ROOT / manifest['destination'], manifest['bytes'], None,
                manifest['maximum_weight_download_bytes'], out)
        license_source = ROOT / 'work/b12_sources/kaiko_LICENSE'
        if digest(license_source) != manifest['license_sha256']:
            raise ValueError('License snapshot hash mismatch')
        license_target = (ROOT / manifest['destination']).parent / 'LICENSE.original.txt'
        if license_target.exists() and digest(license_target) != digest(license_source):
            raise FileExistsError('Unknown existing license target')
        if not license_target.exists():
            shutil.copyfile(license_source, license_target)
        out['license'] = {'path': str(license_target.relative_to(ROOT)), 'sha256': digest(license_target)}
        out['status'] = 'passed_acquisition_and_isolated_install_only'
    except Exception as exc:
        out['status'] = 'failed_preserved'
        out['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        out['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
