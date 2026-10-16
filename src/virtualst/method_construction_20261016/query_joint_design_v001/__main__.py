"""Inert help; a NEW exact-approved joint config is required for actual execution."""
from __future__ import annotations
import argparse
import json
import os
import sys
from time import perf_counter


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-actual',action='store_true')
    parser.add_argument('--config')
    parser.add_argument('--expected-config-sha256')
    args=parser.parse_args(argv)
    if not args.execute_actual:
        if args.config or args.expected_config_sha256:parser.error('Configuration requires explicit --execute-actual')
        parser.print_help();return 0
    if not args.config or not args.expected_config_sha256:parser.error('An exact new config and independently supplied SHA are required')
    started=perf_counter()
    from .release import verify_joint_release
    try:
        release=verify_joint_release(args.config,args.expected_config_sha256)
        release.claim_output()
        for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
        from .runner import run_joint_development
        result=run_joint_development(release,invocation_started=started)
        from .optimizer import _plain
        print(json.dumps(_plain({k:result[k] for k in ('status','release_identity','costs') if k in result}),sort_keys=True,allow_nan=False))
    except Exception as error:
        print(type(error).__name__+': '+str(error),file=sys.stderr);return 1
    return 0 if result['status']=='JOINT_ACTUAL_COMPLETE' else 1


if __name__=='__main__':raise SystemExit(main())
