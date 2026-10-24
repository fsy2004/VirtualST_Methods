"""Run only the original03 with isolated string-identity fixture repair; ROOT release is external."""
import argparse
import hashlib
from pathlib import Path
import sys
import time
import unittest

import test_constructed_identity_v002 as original

METHOD = 'test_03_cached_dictionary_tail_cast_replay_and_state_guards'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--artifact-dir',required=True)
    args=parser.parse_args()
    directory=Path(args.artifact_dir)
    directory.mkdir(exist_ok=True)
    # RecordingResult and prepared() read the copied module globals.
    original.ARTIFACTS=directory
    original.OBS.clear()
    started=time.monotonic()
    suite=unittest.TestSuite([original.ConstructedTests(METHOD)])
    result=unittest.TextTestRunner(verbosity=2,resultclass=original.RecordingResult).run(suite)
    original_path=Path(original.__file__).resolve()
    original_raw=original_path.read_bytes()
    imported=set(original.imports())
    imported.add(original_path.relative_to(original.REPO).as_posix())
    imported.add(Path(__file__).resolve().relative_to(original.REPO).as_posix())
    original.write(directory/'test_result.json',dict(
        schema='virtualst.projection.constructed.affected03.v002',
        testsRun=result.testsRun,successful=result.wasSuccessful(),failures=len(result.failures),
        errors=len(result.errors),elapsed_seconds=time.monotonic()-started,
        observations=original.OBS,actual_project_imports=sorted(imported),
        methods=[METHOD],original_method_reused_without_copy=False,
        fixture_test_source=dict(path=original_path.relative_to(original.REPO).as_posix(),
            bytes=len(original_raw),sha256=hashlib.sha256(original_raw).hexdigest()),
        fixture_change='altered(cid): SHA256(original string + sentinel)',
        runtime=dict(python=sys.version,torch=str(original.torch.__version__),
            numpy=original.np.__version__,CPU_only=True,threads=original.torch.get_num_threads(),
            interop_threads=original.torch.get_num_interop_threads(),
            deterministic_algorithms=original.torch.are_deterministic_algorithms_enabled()),
        failure_details=[(str(test),tb) for test,tb in result.failures+result.errors],
        scope='Only original03 with string-identity fixture repair on repaired failure cleanup; five prior PASS reused separately; no final six-method rerun,real payload or utility claim'))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__': main()
