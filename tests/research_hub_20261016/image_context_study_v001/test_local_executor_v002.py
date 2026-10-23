"""NEW reject-only metadata contracts. Execute only under the root-pinned runner.

AST extraction executes the actual nested scan and receipt expressions with pure
fixtures. No scientific package, data payload, model or CUDA is admitted.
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
import site
import stat
import subprocess
import sys
import time
import traceback
import types
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
PROFILE = REPO/'tools/research_hub_20261016/profile_image_study_local_v001.py'
SUPERVISOR = REPO/'tools/research_hub_20261016/supervise_image_study_local_v001.py'
FORBIDDEN = {'torch','torchvision','numpy','PIL','timm','virtualst'}


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def pin(path):
    raw = path.read_bytes()
    return dict(path=path.relative_to(REPO).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def must_raise(kind, call, text=''):
    try: call()
    except kind as error:
        if text and text not in str(error): raise AssertionError('Unexpected rejection: '+str(error))
        return str(error)
    raise AssertionError('Expected '+kind.__name__)


def expected_core_paths():
    groups = {
        'image_context_study_v001':'__init__ contracts data initialization model persistence training workflow',
        'image_context_measure_v002':'__init__ adapters contracts geometry layout model persistence training',
        'native_context_measure_v001':'__init__ contracts learning model objective persistence',
        'native_response_optimized_v001':'__init__ adapters assay_cache contracts imaging learning model operator persistence preparation source study',
        'native_response_v002':'__init__ operator solver', 'he_st_tokens_v001':'__init__ loader'}
    return {'src/virtualst/__init__.py'} | {'src/virtualst/'+p+'/'+n+'.py' for p,names in groups.items() for n in names.split()}


def project_closure():
    pending=['virtualst.image_context_study_v001.data','virtualst.image_context_study_v001.workflow',
             'virtualst.image_context_measure_v002.adapters','virtualst.he_st_tokens_v001.loader']
    visited={}; edges=[]
    def locate(name):
        base=REPO/'src'/name.replace('.','/')
        if base.with_suffix('.py').is_file(): return base.with_suffix('.py')
        if (base/'__init__.py').is_file(): return base/'__init__.py'
    def include(name):
        parts=name.split('.')
        for n in range(1,len(parts)+1):
            item='.'.join(parts[:n])
            if item not in visited and locate(item) is not None: pending.append(item)
    while pending:
        name=pending.pop()
        if name in visited: continue
        path=locate(name)
        if path is None: continue
        visited[name]=path.relative_to(REPO).as_posix(); include(name)
        package=name if path.name=='__init__.py' else name.rpartition('.')[0]
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))):
            names=[]
            if isinstance(node,ast.Import): names=[a.name for a in node.names]
            elif isinstance(node,ast.ImportFrom):
                base=importlib.util.resolve_name('.'*node.level+(node.module or ''),package) if node.level else (node.module or '')
                names=[base]+[base+'.'+a.name for a in node.names if a.name!='*']
            for imported in names:
                if imported.startswith('virtualst') and locate(imported) is not None:
                    edges.append((name,imported,node.lineno)); include(imported)
    return set(visited.values()),edges


class NoScientificImports(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in FORBIDDEN: raise AssertionError('Forbidden scientific import '+fullname)


def load_tool(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def metadata_fixture(out):
    root=out/'invented'; root.mkdir()
    source=dict(case_id='F',patient_id='p',reported_patient_id='p',source_id='s',alias_ids=['p'],
                files={'counts':{'path':'NEVER_OPEN_COUNTS_PAYLOAD'}})
    upstream=root/'inputs.json'; panel=root/'panel.json'; interfaces=root/'interfaces.json'
    write(upstream,{'cases':[source]}); write(panel,{'bundle':{'gene_ids':['g1','g2']}})
    plan=dict(input_manifest=pin(upstream),panel_metadata_pin=pin(panel),panel_genes_key_path=['bundle','gene_ids'],genes=['g1','g2'])
    interface=dict(panel=dict(pin=plan['panel_metadata_pin'],key=plan['panel_genes_key_path'],genes=plan['genes']),
                   inputsSHA=[{'path':plan['input_manifest']['path'],'sha256':plan['input_manifest']['sha256'].upper()}],
                   cases=[{'source':copy.deepcopy(source)}])
    write(interfaces,interface); plan['data_interfaces_pin']=pin(interfaces)
    return plan,interfaces,interface,panel,upstream


def worker(out):
    out=Path(out); observations={}; failures=[]; count=0; started=time.monotonic()
    if not sys.flags.no_site or not sys.flags.no_user_site: raise ValueError('Worker requires -S -s')
    blocker=NoScientificImports(); sys.meta_path.insert(0,blocker)
    def check(name,call):
        nonlocal count
        count+=1
        try: observations[name]=call()
        except BaseException: failures.append(dict(contract=name,traceback=traceback.format_exc()))
    try:
        profile=load_tool('v029_metadata_profile',PROFILE)
        supervisor=load_tool('v029_metadata_supervisor',SUPERVISOR)
        ptree=ast.parse(PROFILE.read_text(encoding='utf-8-sig'))
        stree=ast.parse(SUPERVISOR.read_text(encoding='utf-8-sig'))
        def cli():
            result=[]
            for script in (PROFILE,SUPERVISOR):
                done=subprocess.run([sys.executable,'-S','-s','-B','-X','utf8',str(script),'--help'],
                    cwd=REPO,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if done.returncode or not done.stdout.startswith(b'usage:'): raise AssertionError(done.stderr.decode(errors='replace'))
                result.append(dict(path=script.relative_to(REPO).as_posix(),exit=done.returncode,help_bytes=len(done.stdout)))
            return result
        check('two_stdlib_help_clis',cli)
        def closure():
            paths,edges=project_closure()
            declared=set(profile.SOURCE_PATHS)|{'src/virtualst/native_response_optimized_v001/adapters.py','src/virtualst/he_st_tokens_v001/__init__.py','src/virtualst/he_st_tokens_v001/loader.py'}
            assert paths==expected_core_paths()==declared,(paths^declared)
            assert any(a=='virtualst.image_context_study_v001.data' and b=='virtualst.native_response_optimized_v001.adapters' for a,b,_ in edges)
            return dict(count=len(paths),paths=sorted(paths),lazy_held_edge=True,package_initializers=True)
        check('recursive_project_closure',closure)
        fixture,ipath,interface,panel,upstream=metadata_fixture(out)
        def metadata_guards():
            assert profile.authenticate_input_metadata(REPO,fixture)==interface
            reached=[]
            def numeric(ctx): reached.append('runtime'); raise RuntimeError('NUMERIC_BOUNDARY_SENTINEL')
            def context(plan): return types.SimpleNamespace(repo=REPO,plan=plan,guard=lambda:None,io=None,measured=lambda *a:nullcontext())
            with patch.object(profile,'admit_runtime',side_effect=numeric):
                must_raise(RuntimeError,lambda:profile.execute(context(fixture)),'NUMERIC_BOUNDARY_SENTINEL')
                assert reached==['runtime']; reached.clear()
                rejected=[]
                variants=[]
                p=copy.deepcopy(fixture);p['input_manifest']['sha256']='0'*64;variants.append(('input_hash',p,ValueError))
                p=copy.deepcopy(fixture);p['panel_metadata_pin']['sha256']='0'*64;variants.append(('panel_hash',p,ValueError))
                p=copy.deepcopy(fixture);p['data_interfaces_pin']['sha256']='0'*64;variants.append(('interfaces_hash',p,ValueError))
                p=copy.deepcopy(fixture);p['panel_genes_key_path']=['missing'];variants.append(('wrong_key_path',p,ValueError))
                p=copy.deepcopy(fixture);p['genes'].reverse();variants.append(('wrong_order',p,ValueError))
                p=copy.deepcopy(fixture);p['input_manifest']['bytes']=4194305;variants.append(('metadata_bound',p,ValueError))
                for name,p,kind in variants:
                    rejected.append(dict(case=name,error=must_raise(kind,lambda p=p:profile.execute(context(p)))))
                for name,mutate in [('interface_panel_pin',lambda d:d['panel']['pin'].update(sha256='1'*64)),
                    ('interface_input_provenance',lambda d:d['inputsSHA'][0].update(sha256='1'*64)),
                    ('interface_case_identity',lambda d:d['cases'][0]['source'].update(patient_id='other')),
                    ('interface_raw_ancestry',lambda d:d['cases'][0]['source']['files'].update(counts={'path':'other'})),
                    ('duplicate_case_identity',lambda d:d['cases'].append(copy.deepcopy(d['cases'][0])))]:
                    value=copy.deepcopy(interface);mutate(value);write(ipath,value)
                    p=copy.deepcopy(fixture);p['data_interfaces_pin']=pin(ipath)
                    rejected.append(dict(case=name,error=must_raise(ValueError,lambda:profile.execute(context(p)))))
                write(ipath,interface)
                assert not reached,'Numerical import boundary entered for invalid metadata'
            # Actual execute and validation callsites must retain this gate.
            for name in ('execute','validate_plan'):
                fn=next(n for n in ptree.body if isinstance(n,ast.FunctionDef) and n.name==name)
                calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
                gate=next(n.lineno for n in calls if n.func.id=='authenticate_input_metadata')
                if name=='execute': assert gate<next(n.lineno for n in calls if n.func.id=='admit_runtime')
            return dict(rejections=rejected,positive_fixture_reached_only_sentinel=True,numerical_calls_for_invalid=0)
        check('T01_execute_provenance_before_numerical_import',metadata_guards)
        def early_and_lease():
            output=out/'NEVER_ACTUAL_RUN'
            p=dict(schema=profile.SCHEMA,qualification_id='PURE_REJECT',mode='train_resource',**profile.CAPS)
            rejected=[]
            for name,mode,seconds in [('wrong_mode','other',900),('resource_7200','train_resource',7200),('grouped_900','grouped_effect',900)]:
                candidate=dict(p,mode=mode,total_seconds=seconds);path=out/(name+'.json');write(path,candidate)
                with patch.object(profile,'pinned',side_effect=AssertionError('Unexpected hash')):
                    rejected.append(must_raise(ValueError,lambda:profile.validate_plan(REPO,path,output)))
            must_raise(ValueError,lambda:profile.main(['--repo',str(REPO),'--plan',str(upstream),'--output',str(output)]),'launch lease')
            ctx=profile.Context(REPO,out,time.monotonic(),time.monotonic()+10,'PURE_LEASE')
            ctx.supervisor_pid=os.getpid()+1
            must_raise(ValueError,ctx.check_supervisor,'PARENT_LEASE_LOST')
            assert not output.exists()
            return dict(rejections=rejected,missing_and_parent_lease_rejected=True,output_created=False)
        check('mode_caps_and_launch_lease',early_and_lease)
        def binding():
            calls=[]
            def poison(*a,**k):calls.append('factory');raise AssertionError('Factory/payload entered')
            def stub(name,**items):
                value=types.ModuleType(name)
                for k,v in items.items():setattr(value,k,v)
                return value
            base=copy.deepcopy(profile.EXPECTED_BASE_REFERENCE)
            loader=stub('loader',base_reference=lambda:copy.deepcopy(base),load_base=poison)
            stubs={name:stub(name) for name in ['virtualst','virtualst.native_response_optimized_v001','virtualst.image_context_measure_v002','virtualst.image_context_study_v001']}
            for name,names in {'native_response_optimized_v001.contracts':'Limits Ledger','native_response_optimized_v001.adapters':'hcase_her2st',
                'native_response_optimized_v001.source':'HOnlySession','image_context_measure_v002.contracts':'MeasureSpec',
                'image_context_measure_v002.adapters':'retained_system System','image_context_study_v001.data':'fit_scenes OnceHeldTruth',
                'image_context_study_v001.training':'fit','image_context_study_v001.initialization':'initialize_common',
                'image_context_study_v001.persistence':'save load','image_context_study_v001.contracts':'StudyPlan','image_context_study_v001.workflow':'run_study'}.items():
                stubs['virtualst.'+name]=stub(name,**{n:poison for n in names.split()})
            stubs['virtualst.he_st_tokens_v001']=stub('virtualst.he_st_tokens_v001',loader=loader)
            stubs['virtualst.he_st_tokens_v001.loader']=loader
            rejects=[]
            for name in ('reference','weight'):
                p=copy.deepcopy(fixture);p['base_reference']=copy.deepcopy(base)
                p['weight_pin']={k:base['weight_'+k] for k in ('path','bytes','sha256')}
                if name=='reference':p['base_reference']['constructor']['pretrained']=True
                else:p['weight_pin']['bytes']+=1
                ctx=types.SimpleNamespace(repo=REPO,plan=p,guard=lambda:None,io=None,measured=lambda *a:nullcontext(),write=lambda *a,**k:None)
                with patch.dict(sys.modules,stubs),patch.object(profile,'admit_runtime',return_value={}):
                    rejects.append(must_raise(ValueError,lambda:profile.execute(ctx)))
            assert not calls
            return dict(rejections=rejects,factory_calls=0,installed_runtime_validated=False)
        check('actual_loader_weight_binding',binding)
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
                def __enter__(self):return iter(self.entries)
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
        def scope_receipts():
            markerroot=out/'scope';(markerroot/'study').mkdir(parents=True)
            terminal=next(n for n in ast.walk(stree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='dict' and any(k.arg=='scientific_scope' for k in n.keywords))
            fields={k.arg:k.value for k in terminal.keywords if k.arg in {'scientific_scope','truth_access_started','truth_consumed'}}
            observed=[]
            for state,expected in [('unopened',False),('started','UNKNOWN_AFTER_ACCESS_STARTED'),('sealed',True)]:
                if state=='started':write(markerroot/'study/truth_access_started.json',{})
                if state=='sealed':write(markerroot/'study/truth_sealed.json',{})
                child=profile.scientific_receipt('grouped_effect',markerroot)
                actual={k:eval(compile(ast.Expression(v),str(SUPERVISOR),'eval'),dict(plan={'mode':'grouped_effect'},out=markerroot)) for k,v in fields.items()}
                assert child==actual and child['truth_consumed']==expected
                observed.append(dict(state=state,**actual))
            resource=profile.scientific_receipt('train_resource',out/'no_truth')
            assert resource['truth_consumed'] is False and resource['scientific_scope']=='RESOURCE_ONLY_NO_HELD_TRUTH_OR_EFFICACY'
            ctx=profile.Context(REPO,markerroot,time.monotonic(),time.monotonic()+10,'PURE_SCOPE');ctx.plan={'mode':'grouped_effect'}
            assert ctx.progress()['truth_consumed'] is True
            return dict(grouped=observed,resource=resource,actual_progress_checked=True)
        check('T03_mode_truth_receipts',scope_receipts)
        def bootstrap_binding():
            user=out/'user_site';isolated=out/'isolated';user.mkdir();isolated.mkdir()
            origin=user/'dep.py';origin.write_text('raise AssertionError("must not import")\n',encoding='utf-8')
            (user/'poison.pth').write_text('import NEVER_EXECUTE_PTH\n',encoding='utf-8')
            runtime=dict(declared_user_site=str(user),isolated_timm_root=isolated.relative_to(REPO).as_posix(),dependencies={'dep':{'origin':str(origin)}})
            before=list(sys.path)
            try:
                with patch.object(site,'ENABLE_USER_SITE',False),patch.object(site,'getusersitepackages',return_value=str(user)),patch.object(importlib.util,'find_spec',return_value=types.SimpleNamespace(origin=str(origin))):
                    result=profile.bind_declared_dependency_path(REPO,runtime)
                assert result=={'dep':str(origin.resolve())} and 'dep' not in sys.modules and 'NEVER_EXECUTE_PTH' not in sys.modules
            finally:sys.path[:]=before
            return dict(explicit_append_no_user_pth=True,system_site_startup='INHERITED_UNKNOWN_NOT_AUDITED',full_binary_dynamic_closure=False)
        check('explicit_dependency_append_bootstrap_boundary',bootstrap_binding)
        if any(n.split('.')[0] in FORBIDDEN for n in sys.modules):raise AssertionError('Scientific module leaked')
    except BaseException:failures.append(dict(contract='worker_setup_or_cleanup',traceback=traceback.format_exc()))
    finally:sys.meta_path.remove(blocker)
    report=dict(schema='virtualst.image_study.actual_tools.metadata_checks.v002',successful=not failures,testsRun=count,
        failures=len(failures),errors=0,elapsed_seconds=time.monotonic()-started,observations=observations,failure_details=failures,
        scientific_imports=0,payload_reads=0,models=0,scope='NEW tools affected metadata contracts only; no real card, weights, numerical runtime, CUDA, server or efficacy')
    write(out/'test_result.json',report);print(json.dumps({k:report[k] for k in ('successful','testsRun','failures','elapsed_seconds')}),flush=True)
    return 0 if report['successful'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True)
    raise SystemExit(worker(parser.parse_args().worker))
