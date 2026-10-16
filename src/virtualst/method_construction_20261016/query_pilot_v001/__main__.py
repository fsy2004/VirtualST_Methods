"""Inert help by default; actual decoding needs an independently approved SHA."""
from __future__ import annotations

import argparse
import json
import os
import sys
from time import perf_counter


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-actual',action='store_true',
        help='Consume one approved, exact-pinned actual invocation; failures cannot retry.')
    parser.add_argument('--config',help='Path to the separately approved actual release JSON.')
    parser.add_argument('--expected-config-sha256',help='Approved SHA256 of the exact configuration bytes.')
    args=parser.parse_args(argv)
    if not args.execute_actual:
        if args.config or args.expected_config_sha256:
            parser.error('Configuration arguments require the explicit --execute-actual action.')
        parser.print_help()
        return 0
    if not args.config or not args.expected_config_sha256:
        parser.error('--execute-actual requires --config and --expected-config-sha256.')
    # This import and verification use only the standard library. No numerical
    # library, archive header or count stream is inspected before complete pins.
    invocation_started=perf_counter()
    from .release import verify_actual_release, _plain
    try:
        release=verify_actual_release(args.config,args.expected_config_sha256)
        release.claim_output()
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
                    'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
            os.environ[key]='1'
        from .runner import run_actual_pilot
        result=run_actual_pilot(release,invocation_started=invocation_started)
    except Exception as error:
        print(type(error).__name__+': '+str(error),file=sys.stderr)
        return 1
    print(json.dumps(_plain({'status':result['status'],'release_identity':result['release_identity'],
        'scientific_fit_count':result['costs']['scientific_fit_count'],
        'accepted_optimizer_updates':result['costs']['scientific_optimizer_updates']}),sort_keys=True))
    return 0 if result['status']=='ACTUAL_COMPLETE' else 1


if __name__=='__main__':
    raise SystemExit(main())
