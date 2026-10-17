"""Task-owned launcher; exclusive reservation precedes the only supervisor Popen."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import subprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--card-id', required=True)
    args = p.parse_args()
    root = Path(args.root).resolve(strict=True)
    assert str(root) == '/root/autodl-tmp/virtualst_native_20261017_v001'
    relative = 'work/research_hub_20261016/fusion_native_server_v001/run01'
    job = root / relative
    card_relative = relative + '/prepared_card.json'
    release_relative = relative + '/owner_release.json'
    card = json.loads((root / card_relative).read_text())
    release = json.loads((root / release_relative).read_text())
    canonical = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    assert hashlib.sha256(canonical({k:v for k,v in card.items() if k != 'card_id'})).hexdigest() == card['card_id'] == args.card_id
    assert release == dict(schema='virtualst.fusion.owner_release.v001', card_id=card['card_id'], source_digest=card['source_digest'], authority='D234', allowed_stage='one_finite_actual_micro', invocations=1)
    for leaf in ('invocation.json', 'launch.json', 'output', 'launcher_pid.json'):
        assert not (job / leaf).exists(), 'Prior invocation state; inspect owned PID, never retry'
    python = root / 'env/bin/python3.12'
    command = [str(python), '-B', str(root/'tools/research_hub_20261016/run_fusion_native_v001.py'), 'supervise', '--root', str(root), '--card', card_relative, '--release', release_relative]
    reservation = dict(schema='virtualst.fusion.launcher_reservation.v001', card_id=card['card_id'], launcher_pid=os.getpid(), created_utc=datetime.now(timezone.utc).isoformat(), no_retry=True)
    with (job/'launcher_reserved.json').open('x') as f:
        json.dump(reservation, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    env = dict(os.environ, PYTHONPATH=str(root/'src'), PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED=str(card['seed']))
    with (job/'supervisor_stdout.txt').open('xb') as stdout, (job/'supervisor_stderr.txt').open('xb') as stderr:
        child = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, start_new_session=True)
    receipt = dict(schema='virtualst.fusion.launcher.v001', card_id=card['card_id'], supervisor_pid=child.pid, created_utc=datetime.now(timezone.utc).isoformat(), no_retry=True, command=command)
    with (job/'launcher_pid.json').open('x') as f:
        json.dump(receipt, f, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(receipt, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
