"""Finite pure-stdlib NEW tool boundary checks; no real card/model/payload.

Injected modules below are explicit boundary stand-ins solely to reach the actual
execute() pre-factory guard. They do not validate an actual installed loader or
weight availability. Actual constructed import closure is checked separately.
"""
import argparse
from contextlib import nullcontext
import copy
import importlib.abc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
PROFILE = REPO/'tools/research_hub_20261016/profile_context_image_Honly_local_v002.py'
SUPERVISOR = REPO/'tools/research_hub_20261016/supervise_context_image_Honly_local_v002.py'


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def expected_names():
    groups = {
        'image_context_measure_v002': '__init__ adapters contracts geometry layout model persistence training',
        'native_context_measure_v001': '__init__ contracts learning model objective persistence',
        'native_response_optimized_v001': '__init__ assay_cache contracts imaging learning model operator persistence preparation source study',
        'native_response_v002': '__init__ operator solver',
    }
    return {'src/virtualst/__init__.py'} | {'src/virtualst/'+p+'/'+n+'.py' for p, ns in groups.items() for n in ns.split()}


class BlockScientificImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'numpy', 'PIL', 'timm', 'virtualst'}:
            raise AssertionError('Scientific import forbidden in pure CLI group: '+fullname)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--artifact-dir', required=True)
    args = parser.parse_args(); out = Path(args.artifact_dir)
    started = time.monotonic(); observations = {}; failures = []
    blocker = BlockScientificImports(); sys.meta_path.insert(0, blocker)
    try:
        module_spec = importlib.util.spec_from_file_location('d336_profile_tool', PROFILE)
        profile = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(profile)
        if profile.SOURCE_PATHS != expected_names(): raise AssertionError('Independent named NEW closure mismatch')
        cli = []
        for script in (PROFILE, SUPERVISOR):
            completed = subprocess.run([sys.executable, '-S', '-B', '-X', 'utf8', str(script), '--help'],
                cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if completed.returncode: raise AssertionError(completed.stderr.decode(errors='replace'))
            cli.append({'script': str(script.relative_to(REPO)), 'exit': completed.returncode,
                        'help_bytes': len(completed.stdout), 'site_disabled': True})
        observations['pure_CLI'] = cli
        # Minimal deliberately invalid fixtures stop before dependency/weight/data
        # admission. No real prospective qualification card is created or released.
        output = REPO/'work/research_hub_20261016/image_context_measure_v002/UNRELEASED_FAKE_TOOL_OUTPUT'
        plan = dict(schema=profile.SCHEMA, qualification_id='INVENTED_REJECT_ONLY', **profile.CAPS,
            output_directory=str(output.relative_to(REPO)).replace('\\', '/'),
            monitor=dict(sample_interval_seconds=.2, disk_scan_interval_seconds=5., progress_interval_seconds=20.),
            device='cuda:0', python=dict(executable=sys.executable, version=[3, 12, 5], implementation='CPython'),
            source_pins=[dict(path=p, bytes=1, sha256='0'*64) for p in sorted(expected_names())],
            execution_scripts=[dict(path=p, bytes=1, sha256='0'*64) for p in (profile.PROFILE, profile.SUPERVISOR)],
            external_source_pins=[dict(path='fake.py', bytes=1, sha256='0'*64)],
            base_reference=copy.deepcopy(profile.EXPECTED_BASE_REFERENCE))
        invalid = {}
        candidate = copy.deepcopy(plan); candidate['source_pins'].pop(); invalid['missing_named_import'] = candidate
        candidate = copy.deepcopy(plan); candidate['source_pins'][0]['path'] = 'src/virtualst/unrelated.py'; invalid['substituted_import'] = candidate
        candidate = copy.deepcopy(plan); candidate['source_pins'].append(dict(path='src/virtualst/unrelated.py', bytes=1, sha256='0'*64)); invalid['extra_import'] = candidate
        candidate = copy.deepcopy(plan); candidate['source_pins'].append(copy.deepcopy(candidate['source_pins'][0])); invalid['duplicate_import'] = candidate
        candidate = copy.deepcopy(plan); candidate['base_reference']['constructor']['dynamic_img_size'] = False; invalid['full_base_constructor_mismatch'] = candidate
        rejected = []
        for name, candidate in invalid.items():
            path = out/(name+'.json'); write(path, candidate)
            with patch.object(profile, 'pinned', side_effect=AssertionError('No payload/source hash access expected')):
                try: profile.validate_plan(REPO, path, output)
                except ValueError as error:
                    message = str(error)
                    if name == 'full_base_constructor_mismatch' and 'Complete retained base reference' not in message:
                        raise AssertionError('Rejected for a different reason: '+message)
                    if name in {'missing_named_import', 'substituted_import', 'extra_import'} and 'Exact named NEW' not in message:
                        raise AssertionError('Rejected for a different reason: '+message)
                    rejected.append({'case': name, 'message': message})
                else: raise AssertionError('Invalid source/base plan accepted: '+name)
        observations['reject_only_plan_boundaries'] = rejected
        # Reach the real execute pre-factory guard with injected import boundaries.
        # No live scientific modules are imported or actual weights opened.
        calls = []
        def poison(*a, **kw):
            calls.append('factory_or_payload'); raise AssertionError('Guard must precede factory/payload')
        def stub(name, **attributes):
            module = types.ModuleType(name)
            for key, value in attributes.items(): setattr(module, key, value)
            return module
        loader = stub('virtualst.he_st_tokens_v001.loader', __file__='INJECTED_BOUNDARY_ONLY',
                      base_reference=lambda: copy.deepcopy(profile.EXPECTED_BASE_REFERENCE), load_base=poison)
        stubs = {
            'virtualst': stub('virtualst'),
            'virtualst.native_response_optimized_v001': stub('virtualst.native_response_optimized_v001'),
            'virtualst.native_response_optimized_v001.contracts': stub('virtualst.native_response_optimized_v001.contracts', Limits=poison, Ledger=poison),
            'virtualst.native_response_optimized_v001.adapters': stub('virtualst.native_response_optimized_v001.adapters', hcase_her2st=poison),
            'virtualst.native_response_optimized_v001.source': stub('virtualst.native_response_optimized_v001.source', HOnlySession=poison),
            'virtualst.image_context_measure_v002': stub('virtualst.image_context_measure_v002'),
            'virtualst.image_context_measure_v002.contracts': stub('virtualst.image_context_measure_v002.contracts', MeasureSpec=poison),
            'virtualst.image_context_measure_v002.adapters': stub('virtualst.image_context_measure_v002.adapters', retained_system=poison),
            'virtualst.image_context_measure_v002.persistence': stub('virtualst.image_context_measure_v002.persistence', load=poison, preflight=poison),
            'virtualst.image_context_measure_v002.layout': stub('virtualst.image_context_measure_v002.layout', validate_layout=poison, kaiko_layout=poison),
            'virtualst.he_st_tokens_v001': stub('virtualst.he_st_tokens_v001', loader=loader),
            'virtualst.he_st_tokens_v001.loader': loader,
        }
        base = copy.deepcopy(profile.EXPECTED_BASE_REFERENCE)
        weight = dict(path=base['weight_path'], bytes=base['weight_bytes'], sha256=base['weight_sha256'])
        bound_rejections = []
        for name in ('full_reference_extra_field', 'actual_weight_bytes_mismatch'):
            declared, declared_weight = copy.deepcopy(base), copy.deepcopy(weight)
            if name == 'full_reference_extra_field': declared['untrusted_extra'] = 'reject'
            else: declared_weight['bytes'] += 1
            ctx = types.SimpleNamespace(repo=REPO, plan=dict(base_reference=declared, weight_pin=declared_weight),
                measured=lambda *a: nullcontext(), write=poison)
            with patch.dict(sys.modules, stubs), patch.object(profile, 'admit_runtime', return_value={}):
                try: profile.execute(ctx)
                except ValueError as error:
                    if 'Actual loader reference/weight differs before factory or payload' not in str(error): raise
                    bound_rejections.append(name)
                else: raise AssertionError('Actual binding mismatch was accepted')
        if calls: raise AssertionError('Factory/payload boundary entered')
        observations['actual_execute_pre_factory_binding'] = {'rejected': bound_rejections,
            'factory_or_payload_calls': len(calls), 'test_boundary': 'Injected standard-library modules; actual installed scientific runtime/weights NOT tested'}
        if any(n.split('.')[0] in {'virtualst', 'torch', 'numpy', 'PIL', 'timm'} for n in sys.modules):
            raise AssertionError('Scientific runtime remained imported')
    except BaseException:
        failures.append(traceback.format_exc())
    finally:
        sys.meta_path.remove(blocker)
    report = dict(schema='virtualst.image_context_measure.pure_tool_validation.v002',
        testsRun=3, successful=not failures, failures=len(failures), errors=0,
        elapsed_seconds=time.monotonic()-started, observations=observations, failure_details=failures,
        scope='Pure CLI and reject-only boundary behavior; no actual card/data/weights/model/GPU/scientific efficacy')
    write(out/'test_result.json', report)
    print(json.dumps({k: report[k] for k in ('successful', 'failures', 'elapsed_seconds')}), flush=True)
    if failures: print('\n'.join(failures), file=sys.stderr)
    raise SystemExit(0 if not failures else 1)


if __name__ == '__main__': main()
