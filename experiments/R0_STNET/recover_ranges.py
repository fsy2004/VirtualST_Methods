"""Strict bounded byte ranges; only full publisher-verified files become inputs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import hashlib
import json
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
config_path = ROOT / 'manifests/r0_range_recovery06.json'
raw = config_path.read_bytes()
config = json.loads(raw)
folder = ROOT / 'work/r0_acquisition/ranges05'
folder.mkdir(parents=True, exist_ok=True)
prior = json.loads((ROOT / config['previous_verified_chunks']).read_bytes())
verified_parts = {(x['filename'], x['start'], x['end']): x for x in prior['chunks'] if x['status'] == 'complete'}
started = time.monotonic()
deadline = started + config['maximum_wall_seconds']
lock = threading.Lock()
counter = {'body_bytes': 0}
receipt = {'config_sha256': hashlib.sha256(raw).hexdigest(),
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'status': 'running', 'chunks': [], 'files': [], 'failures': []}


def chunk(item, start, end):
    path = folder / (item['filename'] + f'.{start}-{end}')
    if path.exists():
        previous = verified_parts.get((item['filename'], start, end))
        if previous is None or path.stat().st_size != previous['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != previous['sha256']:
            raise ValueError('Existing range does not match prior completedchunk receipt')
        with lock:
            receipt['chunks'].append(dict(previous, reused_from=config['previous_verified_chunks']))
        return path
    for attempt in range(1, config['maximum_attempts_per_chunk'] + 1):
        if time.monotonic() > deadline:
            raise TimeoutError('Range recovery wall ceiling')
        entry = {'filename': item['filename'], 'start': start, 'end': end, 'attempt': attempt}
        try:
            request = urllib.request.Request(item['url'], headers={
                'Range': f'bytes={start}-{end}', 'User-Agent': 'VirtualST-local-research/1.0'})
            with urllib.request.urlopen(request, timeout=20) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f"bytes {start}-{end}/{item['bytes']}":
                    raise ValueError('Server did not honor exact registered byte range')
                data = bytearray()
                while block := response.read(64 * 1024):
                    with lock:
                        counter['body_bytes'] += len(block)
                        if counter['body_bytes'] > config['maximum_response_body_bytes']:
                            raise RuntimeError('Range body ceiling reached')
                    if time.monotonic() > deadline or len(data) + len(block) > end - start + 1:
                        raise RuntimeError('Range time/size limit reached')
                    data.extend(block)
            if len(data) != end - start + 1:
                raise ValueError('Short range response')
            path.write_bytes(data)
            entry.update(status='complete', bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
            with lock:
                receipt['chunks'].append(entry)
            return path
        except Exception as exc:
            entry.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            with lock:
                receipt['chunks'].append(entry)
            if attempt == config['maximum_attempts_per_chunk']:
                raise


jobs = []
for item in config['files']:
    for start in range(0, item['bytes'], config['chunk_bytes']):
        jobs.append((item, start, min(item['bytes'] - 1, start + config['chunk_bytes'] - 1)))
with ThreadPoolExecutor(max_workers=config['maximum_parallel_chunks']) as pool:
    futures = {pool.submit(chunk, *job): job for job in jobs}
    for future in as_completed(futures):
        try:
            future.result()
        except Exception as exc:
            item, start, end = futures[future]
            receipt['failures'].append({'filename': item['filename'], 'start': start,
                                        'error': f'{type(exc).__name__}: {exc}'})
for item in config['files']:
    pieces = [folder / (item['filename'] + f'.{start}-{min(item["bytes"] - 1, start + config["chunk_bytes"] - 1)}')
              for start in range(0, item['bytes'], config['chunk_bytes'])]
    if not all(p.exists() for p in pieces):
        receipt['files'].append({'filename': item['filename'], 'status': 'unavailable_incomplete_ranges'})
        continue
    assembled = folder / (item['filename'] + '.assembled')
    h = hashlib.sha256()
    with assembled.open('xb') as out:
        for part in pieces:
            data = part.read_bytes()
            out.write(data)
            h.update(data)
    if assembled.stat().st_size != item['bytes'] or h.hexdigest() != item['sha256']:
        raise ValueError('Assembled full publisher identity mismatch')
    final = ROOT / item['destination']
    if final.exists():
        raise FileExistsError('Final destination already exists')
    assembled.rename(final)
    receipt['files'].append({'filename': item['filename'], 'status': 'publisher_verified',
                             'bytes': item['bytes'], 'sha256': h.hexdigest()})
receipt.update(status='complete' if all(x['status'] == 'publisher_verified' for x in receipt['files']) else 'partial_unavailable',
               finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               wall_seconds=time.monotonic() - started, response_body_bytes=counter['body_bytes'])
(ROOT / 'experiments/R0_STNET/acquisition_ranges06.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': receipt['status'], 'files': receipt['files'], 'wall_seconds': receipt['wall_seconds']}), flush=True)
