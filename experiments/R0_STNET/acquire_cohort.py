"""Bounded publisher-verified acquisition of the prospectively registered cohort."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import datetime
import hashlib
import http.client
import json
import os
import threading
import time
import urllib.request
import urllib.error

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / 'manifests/r0_acquisition_recovery03.json'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    cfg_raw = CONFIG_PATH.read_bytes()
    cfg = json.loads(cfg_raw)
    catalog_path = ROOT / cfg['catalog_path']
    assert digest(catalog_path) == cfg['catalog_sha256']
    files = json.loads(catalog_path.read_bytes())['core_files']
    assert len(files) == cfg['core_files'] and sum(f['bytes'] for f in files) == cfg['declared_core_bytes']
    receipt_path = ROOT / cfg['acquisition_receipt']
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    if receipt_path.exists():
        raise FileExistsError('Preserve the previous cohort acquisition receipt')
    (receipt_path.parent / 'acquisition_recovery03_config.json').write_bytes(cfg_raw)
    start = time.monotonic()
    deadline = start + cfg['maximum_acquisition_wall_seconds']
    stop = threading.Event()
    lock = threading.Lock()
    counters = {'network_bytes': 0}
    receipt = {'started_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
               'config_sha256': hashlib.sha256(cfg_raw).hexdigest(),
               'script_sha256': digest(Path(__file__)), 'catalog_sha256': digest(catalog_path),
               'status': 'running', 'files': [], 'failures': [], 'download_attempts': []}

    def check():
        if stop.is_set() or time.monotonic() > deadline:
            raise TimeoutError('Acquisition stopped or wall ceiling reached')

    def acquire(item):
        check()
        target = (ROOT / item['destination']).resolve()
        if not target.is_relative_to(ROOT / 'data/STNet/mendeley_v5'):
            raise ValueError('Unregistered destination escape')
        target.parent.mkdir(parents=True, exist_ok=True)
        reused = target.exists()
        if not reused:
            for attempt in range(1, cfg['maximum_attempts_per_file'] + 1):
                check()
                part = ROOT / 'work/r0_acquisition' / (item['filename'] + f".{cfg['attempt_name']}.attempt{attempt}.partial")
                part.parent.mkdir(parents=True, exist_ok=True)
                if part.exists():
                    raise FileExistsError('Preserve an existing acquisition partial')
                count = 0
                operation = {'filename': item['filename'], 'attempt': attempt, 'status': 'started'}
                with lock:
                    receipt['download_attempts'].append(operation)
                try:
                    request = urllib.request.Request(item['url'], headers={'User-Agent': 'VirtualST-local-research/1.0'})
                    with urllib.request.urlopen(request, timeout=45) as response, part.open('xb') as dest:
                        declared = response.headers.get('Content-Length')
                        if declared is not None and int(declared) != item['bytes']:
                            raise ValueError('Response byte count differs from catalog')
                        while block := response.read(1024 * 1024):
                            count += len(block)
                            with lock:
                                counters['network_bytes'] += len(block)
                                if counters['network_bytes'] > cfg['maximum_network_bytes']:
                                    stop.set()
                                    raise RuntimeError('Registered network byte ceiling reached')
                            check()
                            if count > item['bytes']:
                                raise ValueError('Downloaded file exceeds publisher size')
                            dest.write(block)
                    if count != item['bytes']:
                        raise http.client.IncompleteRead(b'', item['bytes'] - count)
                    if digest(part) != item['sha256']:
                        raise ValueError('Full-length publisher SHA256 mismatch')
                    if target.exists():
                        raise FileExistsError('Destination appeared during acquisition')
                    part.rename(target)
                    operation.update(status='publisher_verified', body_bytes=count)
                    break
                except (urllib.error.URLError, ConnectionError, http.client.HTTPException, TimeoutError) as exc:
                    operation.update(status='transient_connection_failed', body_bytes=count,
                                     error=f'{type(exc).__name__}: {exc}')
                    check()
                    if attempt == cfg['maximum_attempts_per_file']:
                        raise
                    time.sleep(attempt)
        if target.stat().st_size != item['bytes'] or digest(target) != item['sha256']:
            raise ValueError('Existing final file differs from publisher identity')
        return {'section': item['section'], 'source_patient_label': item['source_patient_label'],
                'filename': item['filename'], 'destination': item['destination'],
                'bytes': item['bytes'], 'sha256': item['sha256'], 'reused': reused,
                'status': 'publisher_verified'}

    def save():
        receipt.update(network_bytes=counters['network_bytes'], wall_seconds=time.monotonic() - start)
        temporary = receipt_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, receipt_path)

    save()
    with ThreadPoolExecutor(max_workers=cfg['maximum_concurrent_downloads']) as pool:
        futures = {pool.submit(acquire, item): item for item in files}
        for future in as_completed(futures):
            item = futures[future]
            try:
                receipt['files'].append(future.result())
            except Exception as exc:
                if time.monotonic() > deadline or counters['network_bytes'] > cfg['maximum_network_bytes']:
                    stop.set()
                receipt['failures'].append({'filename': item['filename'], 'error': f'{type(exc).__name__}: {exc}'})
            if (len(receipt['files']) > 0 and len(receipt['files']) % 20 == 0) or (receipt['failures'] and receipt['failures'][-1]['filename'] == item['filename']):
                save()
                print(json.dumps({'verified_files': len(receipt['files']), 'failed': len(receipt['failures']),
                                  'network_bytes': counters['network_bytes']}), flush=True)
    receipt['files'].sort(key=lambda f: f['filename'])
    receipt['status'] = 'complete_publisher_verified' if len(receipt['files']) == len(files) and not receipt['failures'] else 'failed_preserved'
    receipt['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
    print(json.dumps({'status': receipt['status'], 'verified_files': len(receipt['files']),
                      'wall_seconds': receipt['wall_seconds']}), flush=True)
    if receipt['status'] != 'complete_publisher_verified':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
