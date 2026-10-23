"""NEW metadata-only executor checks; root finite release required.

No existing core check is rerun. Model/runtime boundaries are explicit stdlib
stand-ins, never a claim about installed loader, weight or scientific behavior.
"""
import argparse
import ast
from contextlib import nullcontext
import copy
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
PROFILE = REPO/'tools/research_hub_20261016/profile_image_study_local_v001.py'
SUPERVISOR = REPO/'tools/research_hub_20261016/supervise_image_study_local_v001.py'
SCOPE = Path(__file__).resolve().parent
WORK = REPO/'work/research_hub_20261016/image_context_study_v001'
USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
PYTHON = Path('C:/Users/fsy/AppData/Local/Programs/Python/Python312/python.exe')


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def expected_core_paths():
    groups = {
        'image_context_study_v001': '__init__ contracts data initialization model persistence training workflow',
        'image_context_measure_v002': '__init__ adapters contracts geometry layout model persistence training',
        'native_context_measure_v001': '__init__ contracts learning model objective persistence',
        'native_response_optimized_v001': '__init__ adapters assay_cache contracts imaging learning model operator persistence preparation source study',
        'native_response_v002': '__init__ operator solver',
        'he_st_tokens_v001': '__init__ loader',
    }
    return {'src/virtualst/__init__.py'} | {'src/virtualst/'+p+'/'+n+'.py' for p, names in groups.items() for n in names.split()}


def ast_project_closure():
    """Walk eager initializers AND imports nested inside functions, without import."""
    pending = ['virtualst.image_context_study_v001.data',
               'virtualst.image_context_study_v001.workflow',
               'virtualst.image_context_measure_v002.adapters',
               'virtualst.he_st_tokens_v001.loader']
    visited = {}; edges = []
    def locate(name):
        base = REPO/'src'/name.replace('.', '/')
        if base.with_suffix('.py').is_file(): return base.with_suffix('.py')
        if (base/'__init__.py').is_file(): return base/'__init__.py'
        return None
    def include(name):
        parts = name.split('.')
        for size in range(1, len(parts)+1):
            item = '.'.join(parts[:size])
            if item not in visited and locate(item) is not None: pending.append(item)
    while pending:
        name = pending.pop()
        if name in visited: continue
        path = locate(name)
        if path is None: continue
        visited[name] = str(path.relative_to(REPO)).replace('\\', '/')
        include(name)
        package = name if path.name == '__init__.py' else name.rpartition('.')[0]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))):
            names = []
            if isinstance(node, ast.Import): names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name('.'*node.level+(node.module or ''), package) if node.level else (node.module or '')
                names = [base]+[base+'.'+a.name for a in node.names if a.name != '*']
            for imported in names:
                if imported == 'virtualst' or imported.startswith('virtualst.'):
                    if locate(imported) is not None:
                        edges.append({'from': name, 'to': imported, 'line': node.lineno})
                        include(imported)
    return set(visited.values()), edges


class NoScientificImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchvision', 'numpy', 'PIL', 'timm', 'virtualst'}:
            raise AssertionError('Scientific import forbidden in metadata group: '+fullname)


def load_tool(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def worker(out):
    out = Path(out); started = time.monotonic(); observations = {}; failures = []
    blocker = NoScientificImports(); sys.meta_path.insert(0, blocker)
    try:
        profile = load_tool('d340_new_actual_profile', PROFILE)
        load_tool('d340_new_actual_supervisor', SUPERVISOR)
        cli = []
        for script in (PROFILE, SUPERVISOR):
            done = subprocess.run([sys.executable, '-S', '-B', '-X', 'utf8', str(script), '--help'],
                   cwd=REPO, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                   timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if done.returncode: raise AssertionError(done.stderr.decode(errors='replace'))
            cli.append(dict(script=str(script.relative_to(REPO)), exit=0, help_bytes=len(done.stdout), site_disabled=True))
        observations['pure_cli_two'] = cli
        closure, edges = ast_project_closure()
        if closure != expected_core_paths():
            raise AssertionError('Independent recursive source closure differs: '+repr(sorted(closure ^ expected_core_paths())))
        declared = set(profile.SOURCE_PATHS) | {'src/virtualst/native_response_optimized_v001/adapters.py',
                    'src/virtualst/he_st_tokens_v001/__init__.py', 'src/virtualst/he_st_tokens_v001/loader.py'}
        if declared != closure: raise AssertionError('Actual tool combined source/external project closure is incomplete')
        if not any(e['from']=='virtualst.image_context_study_v001.data' and
                   e['to']=='virtualst.native_response_optimized_v001.adapters' for e in edges):
            raise AssertionError('Lazy held-ingestion import edge missing from independent traversal')
        observations['recursive_closure'] = dict(paths=sorted(closure), count=len(closure),
            imports_in_functions_traversed=True, lazy_held_ingestion_edge=True, actual_tools_combined_match=True)
        metadata = out/'invented_metadata.json'; write(metadata, {'invented': True})
        output = out/'UNRELEASED_REJECT_ONLY_ACTUAL_OUTPUT'
        plan = dict(schema=profile.SCHEMA, qualification_id='INVENTED_REJECT_ONLY', mode='train_resource',
            **profile.CAPS, export_reserve_seconds=30., learning_rate=.001,
            data_interfaces_pin=dict(path=str(metadata.relative_to(REPO)).replace('\\', '/'), bytes=metadata.stat().st_size,
                                     sha256=hashlib.sha256(metadata.read_bytes()).hexdigest()),
            output_directory=str(output.relative_to(REPO)).replace('\\', '/'),
            monitor=dict(sample_interval_seconds=.2, disk_scan_interval_seconds=5., progress_interval_seconds=20.),
            device='cuda:0', python=dict(executable=sys.executable, version=[3,12,5], implementation='CPython'),
            source_pins=[dict(path=p, bytes=1, sha256='0'*64) for p in sorted(profile.SOURCE_PATHS)],
            execution_scripts=[dict(path=p, bytes=1, sha256='0'*64) for p in (profile.PROFILE, profile.SUPERVISOR)],
            external_source_pins=[dict(path='fake.py', bytes=1, sha256='0'*64)],
            base_reference=copy.deepcopy(profile.EXPECTED_BASE_REFERENCE))
        invalid = []
        for name, mode, cap in [('wrong_mode','other',900), ('resource_wrong_7200','train_resource',7200),
                                ('grouped_wrong_900','grouped_effect',900)]:
            candidate = copy.deepcopy(plan); candidate.update(mode=mode, total_seconds=cap)
            invalid.append((name, candidate, 'Explicit study mode' if mode=='other' else 'Exact prospective cap required'))
        candidate = copy.deepcopy(plan); candidate['source_pins'].pop()
        invalid.append(('missing_recursive_source',candidate,'Exact named NEW'))
        candidate = copy.deepcopy(plan); candidate['base_reference']['constructor']['dynamic_img_size'] = False
        invalid.append(('wrong_complete_loader_reference',candidate,'Complete retained base reference'))
        rejected = []
        for name, candidate, expected in invalid:
            path = out/(name+'.json'); write(path,candidate)
            with patch.object(profile, 'pinned', side_effect=AssertionError('No source/payload hash expected before rejection')):
                try: profile.validate_plan(REPO, path, output)
                except ValueError as error:
                    if expected not in str(error): raise AssertionError('Wrong rejection for '+name+': '+str(error))
                    rejected.append(dict(case=name, error=str(error)))
                else: raise AssertionError('Invalid actual plan admitted: '+name)
        if output.exists(): raise AssertionError('Pure rejection created actual output')
        observations['mode_caps_and_source_rejections'] = rejected
        # Reach execute's actual loader-reference/weight guard without allowing
        # any real numerical import, factory, metadata source or weight access.
        calls = []; writes = []
        def poison(*args, **kwargs): calls.append('factory_or_payload'); raise AssertionError('Factory/payload entered')
        def stub(name, **values):
            module = types.ModuleType(name)
            for key,value in values.items(): setattr(module,key,value)
            return module
        loader = stub('virtualst.he_st_tokens_v001.loader',
                      base_reference=lambda: copy.deepcopy(profile.EXPECTED_BASE_REFERENCE), load_base=poison)
        stubs = {n:stub(n) for n in ['virtualst','virtualst.native_response_optimized_v001',
             'virtualst.image_context_measure_v002','virtualst.image_context_study_v001']}
        stubs.update({
            'virtualst.native_response_optimized_v001.contracts':stub('contracts',Limits=poison,Ledger=poison),
            'virtualst.native_response_optimized_v001.adapters':stub('adapters',hcase_her2st=poison),
            'virtualst.native_response_optimized_v001.source':stub('source',HOnlySession=poison),
            'virtualst.image_context_measure_v002.contracts':stub('contracts',MeasureSpec=poison),
            'virtualst.image_context_measure_v002.adapters':stub('adapters',retained_system=poison,System=poison),
            'virtualst.image_context_study_v001.data':stub('data',fit_scenes=poison,OnceHeldTruth=poison),
            'virtualst.image_context_study_v001.training':stub('training',fit=poison),
            'virtualst.image_context_study_v001.initialization':stub('initialization',initialize_common=poison),
            'virtualst.image_context_study_v001.persistence':stub('persistence',save=poison,load=poison),
            'virtualst.image_context_study_v001.contracts':stub('contracts',StudyPlan=poison),
            'virtualst.image_context_study_v001.workflow':stub('workflow',run_study=poison),
            'virtualst.he_st_tokens_v001':stub('virtualst.he_st_tokens_v001',loader=loader),
            'virtualst.he_st_tokens_v001.loader':loader})
        base = copy.deepcopy(profile.EXPECTED_BASE_REFERENCE)
        weight = dict(path=base['weight_path'],bytes=base['weight_bytes'],sha256=base['weight_sha256'])
        guarded = []
        for name in ('actual_reference_mismatch','actual_weight_binding_mismatch'):
            declared = copy.deepcopy(base); declared_weight = copy.deepcopy(weight)
            if name=='actual_reference_mismatch': declared['unexpected']='reject'
            else: declared_weight['bytes'] += 1
            ctx = types.SimpleNamespace(repo=REPO,plan=dict(base_reference=declared,weight_pin=declared_weight),
                  measured=lambda *args:nullcontext(),write=lambda name,*args,**kwargs:writes.append(name))
            with patch.dict(sys.modules,stubs),patch.object(profile,'admit_runtime',return_value={}):
                try: profile.execute(ctx)
                except ValueError as error:
                    if 'Actual full loader reference mismatch' not in str(error) and 'Actual weight binding' not in str(error): raise
                    guarded.append(name)
                else: raise AssertionError('Actual loader/weight mismatch passed')
        if calls: raise AssertionError('Actual factory or payload was called')
        observations['actual_execute_binding_guard'] = dict(rejections=guarded,factory_payload_calls=0,
             scope='Injected import boundaries only; installed scientific runtime/weights NOT validated')
        if any(n.split('.')[0] in {'virtualst','torch','numpy','PIL','timm'} for n in sys.modules):
            raise AssertionError('Scientific imports leaked after injected-boundary checks')
    except BaseException:
        failures.append(traceback.format_exc())
    finally:
        sys.meta_path.remove(blocker)
    report = dict(schema='virtualst.image_study.actual_tools.metadata_checks.v001',testsRun=4,
        successful=not failures,failures=len(failures),errors=0,elapsed_seconds=time.monotonic()-started,
        observations=observations,failure_details=failures,
        scope='Pure CLI, static recursive source closure, reject-only mode/source/binding guards; no real card/data/weights/model/GPU')
    write(out/'test_result.json',report)
    print(json.dumps({k:report[k] for k in ('successful','failures','elapsed_seconds')}),flush=True)
    return 0 if not failures else 1


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--artifact-dir')
    args=parser.parse_args()
    if not args.worker: raise ValueError('Explicit root-released metadata worker invocation required')
    return worker(args.worker)


if __name__=='__main__': raise SystemExit(main())
