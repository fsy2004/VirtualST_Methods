"""ROOT-only targeted NEW energy replay contracts, after all registered source writers STOP.

No real data/encoder/weights/server. The entry gate precedes production imports.
Each invocation is exclusive and retained, including failed/partial checks.
"""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
import unittest


def digest(path):
    raw=path.read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=sha256(raw).hexdigest())


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',required=True);p.add_argument('--output',required=True)
    p.add_argument('--tests',nargs='*',help='Explicit affected unittest names; omission runs only the NEW energy replay set')
    a=p.parse_args();repo=Path(a.repo).resolve();output=Path(a.output).resolve()
    # Authenticate the immutable terminal result; never probe the old PID.
    terminal=repo/'manifests/native_response_optimized_local_actual_20261021_result_v002.json'
    terminal_raw=terminal.read_bytes()
    if sha256(terminal_raw).hexdigest()!='ef527f0e602b6e22c7d1a50832e53d098bfe0650f736e6bb4b1de6a89b05ee56':
        raise RuntimeError('Exact CLOSED actualv002 result authority required')
    sup=json.loads(terminal_raw)
    if sup['status']!='CLOSED_FIXED_7200S_DEADLINE_INCOMPLETE_NO_EFFICACY_SCORE':
        raise RuntimeError('Closed original actual required before NEW energy replay checks')
    output.mkdir(parents=True,exist_ok=False)
    os.environ.update(VIRTUALST_OPT_TEST_OUTPUT=str(output/'invented_only'),OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1',PYTHONPATH=str(repo/'src'))
    (output/'invented_only').mkdir()
    source=repo/'src/virtualst/native_response_energy_replay_v001';tests=repo/'tests/native_response_energy_replay_v001'
    paths=sorted(source.glob('*.py'))+sorted(tests.glob('*.py'))+[Path(__file__).resolve()]
    before=[digest(path) for path in paths]
    sys.path[:0]=[str(repo/'src'),str(tests),str(repo/'tests/native_response_tensor_metric_v001'),str(repo/'tests/native_response_field_v001')]
    LEDGERS=[];DESCENDANT_LEDGER_SNAPSHOTS=[]
    start=time.monotonic();result=None;failure=None
    try:
        from _energy_fixtures import LEDGERS, DESCENDANT_LEDGER_SNAPSHOTS
        suite=(unittest.defaultTestLoader.loadTestsFromNames(a.tests) if a.tests is not None else
            unittest.defaultTestLoader.discover(str(tests),pattern='test_*.py',top_level_dir=str(tests)))
        result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error))
        raise
    finally:
        after=[digest(path) for path in paths];unchanged=before==after
        unique={id(value):value for value in LEDGERS};totals={}
        snapshots=[]
        for value in unique.values():
            snapshot=value.snapshot();snapshots.append(snapshot)
            for key,count in snapshot['counts'].items():totals[key]=totals.get(key,0)+count
        for snapshot in DESCENDANT_LEDGER_SNAPSHOTS:
            for key,count in snapshot['counts'].items():totals[key]=totals.get(key,0)+count
        record=dict(schema='virtualst.energy_replay.constructed_root_run.v001',
            recorded_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,
            source_before=before,source_after=after,source_unchanged=unchanged,
            testsRun=None if result is None else result.testsRun,
            requested_tests=a.tests,
            failures=[] if result is None else [dict(test=str(test),traceback=trace) for test,trace in result.failures],
            errors=[] if result is None else [dict(test=str(test),traceback=trace) for test,trace in result.errors],
            skipped=[] if result is None else [dict(test=str(test),reason=reason) for test,reason in result.skipped],
            successful=bool(result is not None and result.wasSuccessful() and unchanged),
            exception=failure,distinct_ledgers=len(unique),totals=totals,ledger_snapshots=snapshots,
            descendant_ledger_snapshots=DESCENDANT_LEDGER_SNAPSHOTS,
            accounting="Unique parent ledgers plus reported fresh-process ledgers once; no cumulative copies summed",
            evidence='Invented CPU RGB/count/math/source-state behavior only; no scientific efficacy',
            original_actual_closed_result=sup,real_inputs_opened=0,real_model_factories=0,server_connections=0)
        with (output/'run_receipt.json').open('x',encoding='utf-8') as stream:
            json.dump(record,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    if not record['successful']:raise SystemExit(1)


if __name__=='__main__':main()
