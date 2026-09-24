"""Execute the registered, one-section ST-Net structural probe; no fitting."""
from pathlib import Path
import hashlib
import json
import time
from datetime import datetime, timezone
from urllib.request import Request, urlopen
from urllib.parse import urlparse

root = Path(__file__).resolve().parents[1]
manifest_path = root / 'manifests/public_probe_b12.json'
manifest = json.loads(manifest_path.read_text())
out = root / 'experiments/B12_source_probe'
out.mkdir(parents=True, exist_ok=True)
receipt_path = out / 'acquisition.json'
if receipt_path.exists():
    raise ValueError('Preserve existing receipt; register a separate retry first')
sha = lambda b: hashlib.sha256(b).hexdigest()
receipt = {'started_at_utc': datetime.now(timezone.utc).isoformat(),
           'manifest_sha256': sha(manifest_path.read_bytes()),
           'source_sha256': sha(Path(__file__).read_bytes()),
           'files': [], 'network_bytes': 0, 'scientific_fitting': False,
           'scope': manifest['purpose'], 'status': 'running'}
scratch = root / 'work/b12_acquisition'
scratch.mkdir(exist_ok=True)
start = time.monotonic()
try:
    assert len(manifest['files']) == 3
    assert sum(f['bytes'] for f in manifest['files']) == manifest['expected_total_bytes']
    for item in manifest['files']:
        parsed = urlparse(item['url'])
        if parsed.scheme != 'https' or parsed.hostname != 'data.mendeley.com':
            raise ValueError('Unregistered data host')
        destination = (root / item['destination']).resolve()
        if not destination.is_relative_to((root / manifest['destination_root']).resolve()):
            raise ValueError('Destination outside registered raw-data root')
        entry = {k: item[k] for k in ('section', 'role', 'filename', 'url', 'destination', 'bytes', 'sha256')}
        receipt['files'].append(entry)
        if destination.exists():
            b = destination.read_bytes()
            if len(b) != item['bytes'] or sha(b) != item['sha256']:
                raise ValueError('Existing destination does not match manifest')
            entry['status'] = 'verified_existing'
            continue
        part = scratch / (item['filename'] + '.partial')
        if part.exists():
            raise ValueError('Preserve earlier partial file before another attempt')
        digest = hashlib.sha256()
        count = 0
        request = Request(item['url'], headers={'User-Agent': 'VirtualST-Methods-research/1.0'})
        with urlopen(request, timeout=30) as response, part.open('xb') as stream:
            entry['http_status'] = response.status
            entry['final_host'] = urlparse(response.url).hostname
            while chunk := response.read(1024 * 128):
                count += len(chunk)
                receipt['network_bytes'] += len(chunk)
                if count > item['bytes'] or receipt['network_bytes'] > manifest['maximum_network_bytes']:
                    raise ValueError('Registered byte ceiling exceeded')
                stream.write(chunk)
                digest.update(chunk)
        if count != item['bytes'] or digest.hexdigest() != item['sha256']:
            raise ValueError('Downloaded bytes/hash differ from the publisher declaration')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError('Destination appeared during download')
        part.rename(destination)
        entry.update(status='downloaded_and_verified', actual_bytes=count, actual_sha256=digest.hexdigest())
        print(json.dumps({'file': item['filename'], 'status': entry['status'], 'bytes': count}), flush=True)
    receipt['status'] = 'passed_acquisition_only'
except Exception as exc:
    receipt['status'] = 'failed'
    receipt['error'] = type(exc).__name__ + ': ' + str(exc)
finally:
    receipt['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    receipt['wall_seconds'] = time.monotonic() - start
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    (out / 'acquire_executed.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps({'status': receipt['status'], 'network_bytes': receipt['network_bytes'], 'receipt': str(receipt_path)}), flush=True)
if receipt['status'] == 'failed':
    raise SystemExit(1)
