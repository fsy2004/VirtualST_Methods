"""NEW v003 T02-only fixture correction; root-pinned finite release required.

The seven passing v002 contracts are reused under identical production bytes.
Only the actual supervisor nested disk scan/callsites are executed with injected
pure directory entries. No tool import or scientific runtime is entered.
"""
import argparse
import ast
import json
import os
from pathlib import Path
import stat
import sys
import time
import traceback
import types
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[3]
SUPERVISOR=REPO/'tools/research_hub_20261016/supervise_image_study_local_v001.py'


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def must_raise(kind,call,text=''):
    try:call()
    except kind as error:
        if text and text not in str(error):raise AssertionError('Unexpected rejection: '+str(error))
        return str(error)
    raise AssertionError('Expected '+kind.__name__)


def worker(out):
    out=Path(out);observations={};failures=[];count=0;started=time.monotonic()
    if not sys.flags.no_site or not sys.flags.no_user_site:raise ValueError('Worker requires -S -s')
    def check(name,call):
        nonlocal count
        count+=1
        try:observations[name]=call()
        except BaseException:failures.append(dict(contract=name,traceback=traceback.format_exc()))
    try:
        stree=ast.parse(SUPERVISOR.read_text(encoding='utf-8-sig'))
        def atomic_scan():
            main=next(n for n in stree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
            fn=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='scan_output')
            namespace=dict(os=os,Path=Path,stat=stat,time=time,wall=lambda:None,out=out,
                plan={'max_output_bytes':8},child=types.SimpleNamespace(poll=lambda:None),
                io=dict(disk_scan_attempts=0,disk_scan_returns=0,disk_scan_entries=0,disk_scan_elapsed_seconds=0.),gauges={'sampled_output_disk_peak_bytes':'UNKNOWN'})
            exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(SUPERVISOR),'exec'),namespace)
            scan=namespace['scan_output'];results=[]
            class Entry:
                def __init__(self,name,mode=stat.S_IFREG,size=1,error=None):self.path=str(out/name);self.mode=mode;self.size=size;self.error=error
                def is_symlink(self):return False
                def stat(self,**kw):
                    if self.error:raise self.error('injected')
                    return types.SimpleNamespace(st_mode=self.mode,st_size=self.size)
            class Listing:
                def __init__(self,entries):self.entries=entries
                def __iter__(self):return iter(self.entries)
                def __enter__(self):return self
                def __exit__(self,*args):return False
            def run(entries,active=False):
                with patch.object(os,'scandir',return_value=Listing(entries)):return scan(active=active)
            for name in ['progress.json.pending','bundle.partial-'+'a'*32+'/member.json']:
                assert run([Entry(name,error=FileNotFoundError)],True)==0
                results.append(must_raise(FileNotFoundError,lambda:run([Entry(name,error=FileNotFoundError)],False)))
            must_raise(FileNotFoundError,lambda:run([Entry('ordinary.json',error=FileNotFoundError)],True))
            must_raise(FileNotFoundError,lambda:run([Entry('bundle.partial-short/x',error=FileNotFoundError)],True))
            must_raise(PermissionError,lambda:run([Entry('progress.json.pending',error=PermissionError)],True))
            namespace['child']=types.SimpleNamespace(poll=lambda:0)
            must_raise(FileNotFoundError,lambda:run([Entry('progress.json.pending',error=FileNotFoundError)],True))
            namespace['child']=types.SimpleNamespace(poll=lambda:None)
            transition={'exited':False,'polls':0}
            def poll_transition():
                transition['polls']+=1
                return 0 if transition['exited'] else None
            class RenameThenExit(Entry):
                def stat(self,**kw):
                    transition['exited']=True
                    raise FileNotFoundError('owned atomic rename, then child exit')
            namespace['child']=types.SimpleNamespace(poll=poll_transition)
            assert run([RenameThenExit('transition.json.pending')],True)==0
            assert transition['exited'] and transition['polls']==1
            must_raise(FileNotFoundError,lambda:run([Entry('transition.json.pending',error=FileNotFoundError)]))
            namespace['child']=types.SimpleNamespace(poll=lambda:None)
            must_raise(MemoryError,lambda:run([Entry('large.json',size=9)],True),'OUTPUT_DISK_CAP')
            assert run([Entry('final.json',size=7)])==7
            transient=out/('bundle.partial-'+'b'*32)
            def directories(path):
                if Path(path)==transient:raise FileNotFoundError('atomic rename')
                return Listing([Entry(transient.name,mode=stat.S_IFDIR)])
            with patch.object(os,'scandir',side_effect=directories):assert scan(active=True)==0
            with patch.object(os,'scandir',side_effect=directories):must_raise(FileNotFoundError,scan)
            scan_calls=[n for n in ast.walk(main) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='scan_output']
            assert sum(any(k.arg=='active' and isinstance(k.value,ast.Constant) and k.value.value is True for k in n.keywords) for n in scan_calls)==1
            assert len([n for n in scan_calls if not n.keywords])>=2
            return dict(disappearing_owned_paths=namespace['io']['disk_scan_disappearing_owned_paths'],stable_final_bytes=7,strict_final=True,
                atomic_rename_then_child_exit_tolerated_only_in_entry_live_scan=True,cap_permission_and_ordinary_errors_preserved=True)
        check('T02_actual_nested_scan_and_callsites',atomic_scan)
        forbidden={'virtualst','torch','torchvision','numpy','PIL','timm'}
        if any(n.split('.')[0] in forbidden for n in sys.modules):raise AssertionError('Scientific module present')
    except BaseException:failures.append(dict(contract='worker_setup_or_cleanup',traceback=traceback.format_exc()))
    report=dict(schema='virtualst.image_study.actual_tools.metadata_checks.v003',successful=not failures,testsRun=count,
        failures=len(failures),errors=0,elapsed_seconds=time.monotonic()-started,observations=observations,failure_details=failures,
        scientific_imports=0,payload_reads=0,models=0,reused_contracts=7,
        scope='Only T02 fixture correction; seven v002 same-production passes reused; no tool imports, scientific runtime or actual job')
    write(out/'test_result.json',report)
    print(json.dumps({k:report[k] for k in ('successful','testsRun','failures','elapsed_seconds')}),flush=True)
    return 0 if report['successful'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True)
    raise SystemExit(worker(parser.parse_args().worker))
