"""ROOT-only targeted NEW field contracts, after the frozen actual is terminal.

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
    p.add_argument('--tests',nargs='*',help='Explicit affected unittest names; omission runs only the NEW field set')
    a=p.parse_args();repo=Path(a.repo).resolve();output=Path(a.output).resolve()
    # Original supervisor JSON is produced only after child.wait(). A live PID
    # with matching create_time is an independent refusal, not a wait/restart.
    terminal=repo/'work/research_hub_20261016/native_response_optimized_local_actual_v002/run01_supervisor.json'
    if not terminal.is_file():raise RuntimeError('Original actualv002 has no terminal supervisor receipt; no imports/tests allowed')
    sup=json.loads(terminal.read_bytes())
    if type(sup.get('exit_code')) is not int or sup.get('pid')!=23800:
        raise RuntimeError('Exact original actual terminal receipt required')
    import psutil
    try:
        process=psutil.Process(23800)
        if abs(process.create_time()-1792573513.869058)<1e-5 and process.is_running():
            raise RuntimeError('SAME original actual still running; no field numerical work allowed')
    except psutil.NoSuchProcess:pass
    output.mkdir(parents=True,exist_ok=False)
    os.environ.update(VIRTUALST_OPT_TEST_OUTPUT=str(output/'invented_only'),OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='-1',PYTHONPATH=str(repo/'src'))
    (output/'invented_only').mkdir()
    source=repo/'src/virtualst/native_response_field_v001';tests=repo/'tests/native_response_field_v001'
    paths=sorted(source.glob('*.py'))+sorted(tests.glob('*.py'))+[Path(__file__).resolve()]
    before=[digest(path) for path in paths]
    sys.path[:0]=[str(repo/'src'),str(tests)]
    from virtualst.native_response_optimized_v001.contracts import Ledger
    ledgers=[];original_init=Ledger.__init__
    def observed_init(self):
        original_init(self);ledgers.append(self)
    # Instrument the SAME owned class, preserving every exact-type contract.
    # Retain each distinct ledger once; cumulative copies are never summed.
    Ledger.__init__=observed_init
    start=time.monotonic();result=None;failure=None
    try:
        suite=(unittest.defaultTestLoader.loadTestsFromNames(a.tests) if a.tests is not None else
            unittest.defaultTestLoader.discover(str(tests),pattern='test_*.py',top_level_dir=str(tests)))
        result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
    except BaseException as error:
        failure=dict(type=type(error).__name__,message=str(error))
        raise
    finally:
        Ledger.__init__=original_init
        after=[digest(path) for path in paths];unchanged=before==after
        unique={id(value):value for value in ledgers};totals={}
        snapshots=[]
        for value in unique.values():
            snapshot=value.snapshot();snapshots.append(snapshot)
            for key,count in snapshot['counts'].items():totals[key]=totals.get(key,0)+count
        record=dict(schema='virtualst.field.constructed_root_run.v001',
            recorded_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,
            source_before=before,source_after=after,source_unchanged=unchanged,
            testsRun=None if result is None else result.testsRun,
            requested_tests=a.tests,
            failures=[] if result is None else [dict(test=str(test),traceback=trace) for test,trace in result.failures],
            errors=[] if result is None else [dict(test=str(test),traceback=trace) for test,trace in result.errors],
            skipped=[] if result is None else [dict(test=str(test),reason=reason) for test,reason in result.skipped],
            successful=bool(result is not None and result.wasSuccessful() and unchanged),
            exception=failure,distinct_ledgers=len(unique),totals=totals,ledger_snapshots=snapshots,
            evidence='Invented CPU RGB/count/math/source-state behavior only; no scientific efficacy',
            original_actual_supervisor=sup,real_inputs_opened=0,real_model_factories=0,server_connections=0)
        with (output/'run_receipt.json').open('x',encoding='utf-8') as stream:
            json.dump(record,stream,sort_keys=True,indent=2,allow_nan=False);stream.write('\n')
    if not record['successful']:raise SystemExit(1)


if __name__=='__main__':main()
