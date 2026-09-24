"""Launch the explicitly registered local encoder with a unique receipt."""
from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
resource = json.loads((ROOT / 'manifests/r0_encoder_resources.json').read_bytes())
command = [sys.executable, '-X', 'utf8', '-m', 'src.frozen_kaiko_encoder',
           '--repository-root', str(ROOT), '--resource-manifest', 'manifests/r0_encoder_resources.json',
           '--input-manifest', 'manifests/public_data_b11.json',
           '--catalog-manifest', 'manifests/public_data_b11.json',
           '--weight-file', resource['destination'],
           '--expected-weight-sha256', resource['expected_weight_local_sha256'],
           '--output-dir', 'data/derived/R0_frozen_kaiko_v1',
           '--receipt', 'experiments/R0_STNET/encoder_run01.json',
           '--batch-size', '8', '--max-wall-seconds', '3600', '--device', 'cuda',
           '--max-image-pixels', '100000000', '--max-selected-count-bytes', '134217728',
           '--torch-threads', '4']
for section in resource['allowed_sections']:
    command.extend(['--section', section])
with (ROOT / 'experiments/R0_STNET/encoder_run01_stdout.txt').open('x', encoding='utf-8') as handle:
    result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
print(json.dumps({'returncode': result.returncode, 'receipt': 'experiments/R0_STNET/encoder_run01.json'}))
sys.exit(result.returncode)
