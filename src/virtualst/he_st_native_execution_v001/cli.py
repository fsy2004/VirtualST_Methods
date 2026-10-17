"""Lazy CLI. No actual release creator; admission precedes backend import/I/O."""
import time
PROCESS_STARTED = time.monotonic()
import argparse
import json
from pathlib import Path
import sys
from .contracts import ExecutionError


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--root', required=True); prepare.add_argument('--proposal', required=True)
    prepare.add_argument('--output', required=True); prepare.add_argument('--mode', choices=('actual','fixture'), default='actual')
    prepare.add_argument('--fixture-manifest'); prepare.add_argument('--host')
    for command in ('run','fixture','_worker'):
        p = commands.add_parser(command)
        p.add_argument('--root', required=True); p.add_argument('--card', required=True); p.add_argument('--release', required=True)
        p.add_argument('--stage', choices=('all','cuda_interface'), default='all')
        if command == '_worker':
            p.add_argument('--mode', choices=('actual','fixture'), required=True); p.add_argument('--lease-nonce', required=True)
    args = parser.parse_args(argv)
    from .card import prepare_card, validate_release, verify_lease
    try:
        if args.command == 'prepare':
            host = None if args.host is None else json.loads(Path(args.host).read_text())
            card = prepare_card(args.root,args.proposal,args.output,mode=args.mode,
                fixture_manifest=args.fixture_manifest,host=host)
            print(json.dumps({'status':'PREPARED_UNRELEASED','card_id':card['card_id'],'needs':card.get('needs',[])}))
            return 0
        mode = args.mode if args.command == '_worker' else ('fixture' if args.command == 'fixture' else 'actual')
        permit = validate_release(args.root,args.card,args.release,stage='cuda_interface',
                                  backend_kind='constructed' if mode == 'fixture' else 'real')
        if permit.mode != mode:
            raise ExecutionError('BACKEND_MODE_MISMATCH')
        if args.stage == 'all':
            permit.require('fit_predict_score')
        if args.command != '_worker':
            from .supervisor import launch
            report = launch(permit,card_path=args.card,release_path=args.release,mode=mode,
                            stage=args.stage,started=PROCESS_STARTED)
            print(json.dumps({'status':report['status'],'child_launches':report['child_launches']}))
            return 0 if report['status'] == 'PASS' else 1
        output = permit.root/permit.card['output_relative']
        lease = json.loads((output/'lease.json').read_text())
        if lease.get('nonce') != args.lease_nonce:
            raise ExecutionError('LEASE_REJECTED')
        verify_lease(permit,lease)
        if mode == 'actual':
            from .runtime import deterministic_environment
            deterministic_environment()  # before runner/adapter can cold-import Torch
            from .backend import RealBackend
            backend = RealBackend(started=PROCESS_STARTED)
        else:
            from .fixture_backend import FixtureBackend
            backend = FixtureBackend(constructed=True)
        from .runner import run_pipeline
        result = run_pipeline(permit,backend,lease=lease,stage=args.stage)
        return 0 if result['status'] in ('PASS','PASS_STAGE') else 1
    except (ExecutionError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({'status':getattr(exc,'status','REFUSED_OR_FAILED'),'detail':str(exc)}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
