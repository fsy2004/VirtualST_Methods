"""Alternate bounded transport for four completed failed urllib attempts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
config_path = ROOT / 'manifests/r0_transport_recovery04.json'
raw = config_path.read_bytes()
config = json.loads(raw)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire(item):
    result = {'filename': item['filename'], 'attempts': [], 'status': 'unavailable'}
    final = ROOT / item['destination']
    if final.exists():
        raise FileExistsError('This transport owns only previously failed final destinations')
    for attempt in range(1, config['maximum_attempts'] + 1):
        part = ROOT / 'work/r0_acquisition' / (item['filename'] + f'.curl04.attempt{attempt}.partial')
        if part.exists():
            raise FileExistsError('Preserve transport attempt output')
        command = ['curl.exe', '--fail', '--location', '--silent', '--show-error',
                   '--connect-timeout', '15', '--max-time', str(config['maximum_file_wall_seconds']),
                   '--max-filesize', str(item['bytes']), '--output', str(part), item['url']]
        start = time.monotonic()
        run = subprocess.run(command, capture_output=True, text=True, timeout=130)
        entry = {'attempt': attempt, 'returncode': run.returncode, 'stderr': run.stderr,
                 'wall_seconds': time.monotonic() - start,
                 'bytes': part.stat().st_size if part.exists() else 0,
                 'sha256': digest(part) if part.exists() else None}
        result['attempts'].append(entry)
        if run.returncode == 0 and entry['bytes'] == item['bytes'] and entry['sha256'] == item['sha256']:
            part.rename(final)
            result['status'] = 'publisher_verified'
            break
    print(json.dumps({'filename': item['filename'], 'status': result['status']}), flush=True)
    return result


started = time.monotonic()
with ThreadPoolExecutor(max_workers=config['maximum_concurrent_downloads']) as pool:
    results = list(pool.map(acquire, config['files']))
receipt = {'config_sha256': hashlib.sha256(raw).hexdigest(), 'script_sha256': digest(Path(__file__)),
           'finished_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'files': results, 'wall_seconds': time.monotonic() - started,
           'status': 'complete' if all(x['status'] == 'publisher_verified' for x in results) else 'partial_unavailable'}
(ROOT / config['receipt']).write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': receipt['status'], 'wall_seconds': receipt['wall_seconds']}), flush=True)
