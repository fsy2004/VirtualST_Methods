"""NEW stdlib-only clock arithmetic contracts; exact root release required.

Invoke actual old/new main and argparse; a Context constructor sentinel ends
accepted clock admission before plan/payload/scientific work or output writes.
"""
import argparse
import ast
import hashlib
import importlib.abc
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[3]
TOOLS=REPO/'tools/research_hub_20261016'
OLD_PROFILE=TOOLS/'profile_image_study_local_v002.py'
NEW_PROFILE=TOOLS/'profile_image_study_local_v003.py'
OLD_SUPERVISOR=TOOLS/'supervise_image_study_local_v002.py'
NEW_SUPERVISOR=TOOLS/'supervise_image_study_local_v003.py'
FORBIDDEN={'virtualst','torch','torchvision','numpy','PIL','timm'}


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


class NoScientificImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in FORBIDDEN:raise AssertionError('Forbidden scientific import '+fullname)


class ContextBoundaryReached(RuntimeError):pass


def load_tool(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def worker(out):
    out=Path(out);started=time.monotonic();observations={};failures=[];count=0
    if not sys.flags.no_site or not sys.flags.no_user_site:raise ValueError('Worker requires -S -s')
    blocker=NoScientificImports();sys.meta_path.insert(0,blocker)
    def check(name,call):
        nonlocal count
        count+=1
        try:observations[name]=call()
        except BaseException:failures.append(dict(contract=name,traceback=traceback.format_exc()))
    try:
        old=load_tool(OLD_PROFILE,'executor_clock_old_v002')
        new=load_tool(NEW_PROFILE,'executor_clock_new_v003')
        def pure_delta_and_AST():
            before=OLD_PROFILE.read_text(encoding='utf-8-sig');after=NEW_PROFILE.read_text(encoding='utf-8-sig')
            oldguard='not 0 < deadline-started <= 7200'
            newguard='not started < deadline <= started+7200'
            assert before.count(oldguard)==after.count(newguard)==1
            normalized=after.replace('profile_image_study_local_v003.py','profile_image_study_local_v002.py').replace(
                'supervise_image_study_local_v003.py','supervise_image_study_local_v002.py').replace(newguard,oldguard)
            assert normalized==before,'Unexpected profile changes outside path names/clock guard'
            oldtree=ast.parse(before);newtree=ast.parse(after)
            oldfunctions={n.name:n for n in oldtree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
            newfunctions={n.name:n for n in newtree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))}
            assert set(oldfunctions)==set(newfunctions)
            same=[]
            for name in oldfunctions:
                if name!='main':
                    assert ast.dump(oldfunctions[name])==ast.dump(newfunctions[name]),name
                    same.append(name)
            assert {'fresh_grouped_system','execute','Context','validate_plan'}<=set(same)
            normalized_tree=ast.parse(normalized)
            normalized_main=next(n for n in normalized_tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
            assert ast.dump(normalized_main)==ast.dump(oldfunctions['main'])
            actualmain=newfunctions['main']
            clockguard=next(n for n in ast.walk(actualmain) if isinstance(n,ast.If) and any(
                isinstance(c,ast.Constant) and c.value=='Invalid supervisor monotonic clock' for c in ast.walk(n)))
            assert ast.unparse(ast.parse(newguard,mode='eval').body) in ast.unparse(clockguard.test)
            constructor=next(n for n in ast.walk(actualmain) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='Context')
            assert clockguard.lineno<constructor.lineno
            assert 'deadline != started + ctx.plan[\'total_seconds\']' in ast.unparse(actualmain)
            oldsuper=OLD_SUPERVISOR.read_text(encoding='utf-8-sig')
            newsuper=NEW_SUPERVISOR.read_text(encoding='utf-8-sig').replace('profile_image_study_local_v003.py','profile_image_study_local_v002.py').replace(
                'supervise_image_study_local_v003.py','supervise_image_study_local_v002.py')
            assert newsuper==oldsuper,'Unexpected supervisor changes outside own program paths'
            assert ast.dump(ast.parse(newsuper))==ast.dump(ast.parse(oldsuper))
            return dict(profile_delta_only_absolute_clock_guard_and_own_paths=True,supervisor_delta_only_own_paths=True,
                unchanged_functions_and_classes=same,actual_factory_and_execute_unchanged=True,
                guard_precedes_Context=True,postplan_exact_mode_deadline_binding_unchanged=True,no_epsilon_or_changed_deadline=True)
        check('01_exact_source_delta_and_AST_function_identity',pure_delta_and_AST)
        def two_help():
            rows=[]
            for path in (NEW_PROFILE,NEW_SUPERVISOR):
                result=subprocess.run([sys.executable,'-S','-s','-B','-X','utf8',str(path),'--help'],cwd=REPO,
                    stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                assert result.returncode==0 and result.stdout.startswith(b'usage:'),result.stderr.decode(errors='replace')
                rows.append(dict(path=path.relative_to(REPO).as_posix(),exit=0,help_bytes=len(result.stdout)))
            return rows
        check('02_two_NEW_stdlib_help_CLIs',two_help)
        def actual_mains():
            def invoke(module,start,stop,now):
                calls=[]
                def context(*args):calls.append(args);raise ContextBoundaryReached('PURE_CONTEXT_CONSTRUCTOR_SENTINEL')
                def forbidden(*args,**kwargs):raise AssertionError('Scientific/data/output boundary entered')
                argv=['--repo',str(REPO),'--plan',str(NEW_PROFILE),'--output',str(out),
                    '--started-monotonic',repr(start),'--deadline-monotonic',repr(stop),
                    '--launch-id','CLOCK_METADATA_ONLY','--supervisor-pid','1','--supervisor-create-time','1.0']
                before={p.relative_to(out).as_posix():(p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.rglob('*') if p.is_file()}
                with patch.object(module,'Context',side_effect=context),patch.object(module.time,'monotonic',return_value=now),\
                     patch.object(module,'validate_plan',side_effect=forbidden),patch.object(module,'read_json',side_effect=forbidden),\
                     patch.object(module,'execute',side_effect=forbidden),patch.object(module,'pinned',side_effect=forbidden):
                    try:module.main(argv)
                    except ContextBoundaryReached:outcome='CONTEXT_SENTINEL_REACHED'
                    except ValueError as error:
                        assert str(error)=='Invalid supervisor monotonic clock',str(error)
                        outcome='CLOCK_REJECTED_BEFORE_CONTEXT'
                    else:raise AssertionError('main unexpectedly returned')
                after={p.relative_to(out).as_posix():(p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()) for p in out.rglob('*') if p.is_file()}
                assert before==after,'Clock-only main call wrote output'
                assert len(calls)==(1 if outcome=='CONTEXT_SENTINEL_REACHED' else 0)
                if calls:assert calls[0][2:4]==(start,stop),'Clock changed before Context'
                return outcome
            failed_start=26528.671;failed_deadline=33728.671
            assert failed_deadline==failed_start+7200. and failed_deadline-failed_start>7200.
            pairs=[('original_failed_7200',failed_start,failed_deadline,failed_start+1.,True),
                ('resource_900',failed_start,failed_start+900.,failed_start+1.,True),
                ('cross32768_7200',32000.123,32000.123+7200.,32001.,True),
                ('cross32768_900',32700.123,32700.123+900.,32701.,True),
                ('large_clock_7200',2.**40+.125,2.**40+.125+7200.,2.**40+1.,True),
                ('large_clock_900',2.**40+.125,2.**40+.125+900.,2.**40+1.,True),
                ('one_ULP_above_7200_ceiling',failed_start,math.nextafter(failed_start+7200.,math.inf),failed_start+1.,False),
                ('large_one_ULP_above_ceiling',2.**40+.125,math.nextafter(2.**40+.125+7200.,math.inf),2.**40+1.,False),
                ('reversed',100.,99.,101.,False),('zero_duration',100.,100.,101.,False),
                ('nonfinite_start_nan',math.nan,7300.,101.,False),('nonfinite_start_inf',math.inf,7300.,101.,False),
                ('nonfinite_deadline_nan',100.,math.nan,101.,False),('nonfinite_deadline_inf',100.,math.inf,101.,False),
                ('future_start',100.,1000.,99.,False)]
            rows=[]
            for name,start,stop,now,admitted in pairs:
                previous=invoke(old,start,stop,now);actual=invoke(new,start,stop,now)
                assert (actual=='CONTEXT_SENTINEL_REACHED')==admitted,name
                if name=='original_failed_7200':assert previous=='CLOCK_REJECTED_BEFORE_CONTEXT'
                rows.append(dict(case=name,started_repr=repr(start),deadline_repr=repr(stop),now_repr=repr(now),
                    old_difference_repr=repr(stop-start),old=previous,new=actual,
                    unchanged_absolute_clock=True,plan_data_scientific_admission=False))
            return dict(cases=rows,actual_argparse_and_main=True,accepted_900_and_7200=True,
                original_failure_reproduced_and_new_accepts=True,no_output_or_payload_writes=True,
                Context_sentinel_before_scientific_admission=True,
                scope='Pre-Context ceiling gate; unchanged post-plan binding still enforces exact mode-specific started+900 or started+7200')
        check('03_actual_old_NEW_main_argparse_clock_boundaries',actual_mains)
        assert not any(n.split('.')[0] in FORBIDDEN for n in sys.modules),'Scientific module leaked'
    except BaseException:failures.append(dict(contract='worker_setup_or_cleanup',traceback=traceback.format_exc()))
    finally:sys.meta_path.remove(blocker)
    report=dict(schema='virtualst.image_study.executor_clock.metadata_checks.v001',successful=not failures,testsRun=count,
        failures=len(failures),errors=0,elapsed_seconds=time.monotonic()-started,observations=observations,failure_details=failures,
        scientific_imports=0,payload_reads=0,models=0,scope='Only clock admission/source identity/NEW CLI metadata; no Tiny fit or real model/resource run')
    write(out/'test_result.json',report)
    print(json.dumps({k:report[k] for k in ('successful','testsRun','failures','elapsed_seconds')}),flush=True)
    return 0 if report['successful'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True)
    raise SystemExit(worker(parser.parse_args().worker))
