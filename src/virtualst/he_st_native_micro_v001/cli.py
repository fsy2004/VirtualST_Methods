"""New micro CLI, with strict release before cold real runtime or payload I/O."""
import time
PROCESS_STARTED = time.monotonic()
import argparse
import json
from pathlib import Path
import sys

from virtualst.he_st_native_execution_v001.contracts import ExecutionError, json_write


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('--root', required=True); plan.add_argument('--base-card', required=True)
    plan.add_argument('--output', required=True)
    prepare = commands.add_parser('prepare')
    for name in ('root', 'base-card', 'support-plan', 'stage0-result', 'output'):
        prepare.add_argument('--'+name, required=True)
    prepare.add_argument('--output-relative')
    for command in ('run', 'fixture', '_worker'):
        item = commands.add_parser(command)
        for name in ('root', 'card', 'release'):
            item.add_argument('--'+name, required=True)
        if command == '_worker':
            item.add_argument('--mode', required=True, choices=('actual', 'fixture'))
            item.add_argument('--lease-nonce', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'plan':
            from .card import _root, _ref, _path, _within, WORK_SCOPE, CARD_SCOPE
            root = _root(args.root)
            reference = _ref(root, args.output)
            if not any(reference != prefix and _within(reference, prefix) for prefix in (WORK_SCOPE, CARD_SCOPE)):
                raise ExecutionError('SUPPORT_PLAN_PATH', 'Plan output must stay in a NEW micro scope')
            from .adapter import prepare_support_plan
            value = prepare_support_plan(args.root, args.base_card)
            json_write(_path(root, reference), value)
            print(json.dumps(dict(status='H_ONLY_SUPPORT_PLANS_PREPARED', cases=len(value['cases']))))
            return 0
        from .card import prepare_card, validate_release, verify_lease
        if args.command == 'prepare':
            value = prepare_card(args.root, args.base_card, args.support_plan, args.stage0_result,
                args.output, output_relative=args.output_relative)
            print(json.dumps(dict(status='MICRO_PREPARED_UNRELEASED', card_id=value['card_id'])))
            return 0
        mode = args.mode if args.command == '_worker' else ('fixture' if args.command == 'fixture' else 'actual')
        permit = validate_release(args.root, args.card, args.release,
            backend_kind='constructed' if mode == 'fixture' else 'real')
        if permit.mode != mode:
            raise ExecutionError('BACKEND_MODE_MISMATCH')
        if args.command != '_worker':
            from .supervisor import launch
            report = launch(permit, card_path=args.card, release_path=args.release, started=PROCESS_STARTED)
            print(json.dumps(dict(status=report['status'], child_launches=report['child_launches'])))
            return 0 if report['status'] == 'PASS' else 1
        output = permit.root/permit.card['output_relative']
        lease = json.loads((output/'lease.json').read_text())
        if lease.get('nonce') != args.lease_nonce:
            raise ExecutionError('LEASE_REJECTED')
        verify_lease(permit, lease)
        if mode == 'actual':
            from virtualst.he_st_native_execution_v001.runtime import deterministic_environment
            deterministic_environment()
            from .backend import MicroBackend
            backend = MicroBackend(started=PROCESS_STARTED)
        else:
            from .fixture_backend import FixtureBackend
            backend = FixtureBackend()
        from .runner import run_pipeline
        value = run_pipeline(permit, backend, lease=lease)
        return 0 if value['status'] == 'PASS' else 1
    except (ExecutionError, OSError, ValueError, KeyError) as exc:
        print(json.dumps(dict(status=getattr(exc, 'status', 'MICRO_REFUSED_OR_FAILED'), detail=str(exc))), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
