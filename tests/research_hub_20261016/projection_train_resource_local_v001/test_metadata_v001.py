"""NEW stdlib-only executor boundaries; ROOT release is required to execute."""
import argparse
import ast
from contextlib import nullcontext
import copy
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import time
import traceback
import types
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
SCOPE = Path(__file__).resolve().parent
PROFILE = REPO/'tools/research_hub_20261016/profile_projection_train_resource_local_v001.py'
SUPERVISOR = REPO/'tools/research_hub_20261016/supervise_projection_train_resource_local_v001.py'
FORBIDDEN = {'virtualst','torch','torchvision','numpy','PIL','timm'}


def write(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')


def pin(path):
    raw=path.read_bytes()
    return dict(path=path.relative_to(REPO).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load_tool(path, name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def must_raise(kind, call, text=''):
    try:call()
    except kind as error:
        assert text in str(error),(text,str(error))
        return str(error)
    raise AssertionError('Expected '+kind.__name__)


class BlockScientific(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in FORBIDDEN:raise AssertionError('Scientific import '+fullname)


def recursive_paths():
    """Independently resolve actual execute roots, package init and lazy imports."""
    pending=['virtualst.image_native_projection_v002.public',
        'virtualst.native_response_optimized_v001.contracts','virtualst.native_response_optimized_v001.adapters',
        'virtualst.native_response_optimized_v001.source','virtualst.native_response_optimized_v001.imaging',
        'virtualst.image_context_study_v001.data','virtualst.image_context_measure_v002.adapters',
        'virtualst.image_native_projection_v001.contracts','virtualst.he_st_tokens_v001.loader']
    found={}
    def locate(name):
        p=REPO/'src'/name.replace('.','/')
        if p.with_suffix('.py').is_file():return p.with_suffix('.py')
        if (p/'__init__.py').is_file():return p/'__init__.py'
    def include(name):
        for count in range(1,len(name.split('.'))+1):
            part='.'.join(name.split('.')[:count])
            if part not in found and locate(part):pending.append(part)
    while pending:
        name=pending.pop()
        if name in found:continue
        path=locate(name)
        if path is None:continue
        found[name]=path.relative_to(REPO).as_posix();include(name)
        pkg=name if path.name=='__init__.py' else name.rpartition('.')[0]
        for n in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            imports=[]
            if isinstance(n,ast.Import):imports=[a.name for a in n.names]
            elif isinstance(n,ast.ImportFrom):
                base=importlib.util.resolve_name('.'*n.level+(n.module or ''),pkg) if n.level else (n.module or '')
                imports=[base]+[base+'.'+a.name for a in n.names if a.name!='*']
            for item in imports:
                if item.startswith('virtualst') and locate(item):include(item)
    return set(found.values())


def worker(out):
    out=Path(out);observations={};failures=[];started=time.monotonic()
    assert sys.flags.no_site and sys.flags.no_user_site,'Require -S -s'
    blocker=BlockScientific();sys.meta_path.insert(0,blocker)
    def check(name,fn):
        try:observations[name]=fn()
        except BaseException:failures.append(dict(contract=name,traceback=traceback.format_exc()))
    try:
        profile=load_tool(PROFILE,'projection_resource_metadata_profile')
        supervisor=load_tool(SUPERVISOR,'projection_resource_metadata_supervisor')
        ptree=ast.parse(PROFILE.read_text(encoding='utf-8-sig'))
        stree=ast.parse(SUPERVISOR.read_text(encoding='utf-8-sig'))
        def imports_and_closure():
            rows=[]
            for path in (PROFILE,SUPERVISOR):
                result=subprocess.run([sys.executable,'-S','-s','-B',str(path),'--help'],
                    cwd=REPO,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                    timeout=5,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                assert result.returncode==0 and result.stdout.startswith(b'usage:'),result.stderr
                rows.append(dict(path=path.relative_to(REPO).as_posix(),exit=0))
            actual=recursive_paths()
            assert actual==set(profile.SOURCE_PATHS),(sorted(actual-set(profile.SOURCE_PATHS)),sorted(set(profile.SOURCE_PATHS)-actual))
            assert len(actual)==49
            # Reuse same-version mechanism proof: compare bodies instead of rerunning old tests.
            old=ast.parse((PROFILE.parent/'profile_image_study_local_v003.py').read_text(encoding='utf-8-sig'))
            oldsuper=ast.parse((PROFILE.parent/'supervise_image_study_local_v003.py').read_text(encoding='utf-8-sig'))
            def bodies(tree):return {n.name:ast.dump(n) for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
            a,b=bodies(old),bodies(ptree);c,d=bodies(oldsuper),bodies(stree)
            reused=['Context','admit_runtime','authenticate_input_metadata','bind_declared_dependency_path',
                'strict_json','encoded','plain_path','repo_path','read_json','pin_shape','signature','pinned','_pin_list','is_gauge']
            for name in reused:assert a[name]==b[name],name
            for name in ['_plain','_json','_bytes','_write','_bootstrap_pin','_commit_terminal_record']:assert c[name]==d[name],name
            return dict(help=rows,actual_recursive_paths=sorted(actual),same_body_profile_helpers=reused,
                old_method_suite_rerun=False,old_supervisor_mechanisms_reused_by_exact_AST=True)
        check('M01_stdlib_help_recursive_closure_and_unchanged_body_reuse',imports_and_closure)

        def reject_schema_and_bootstrap():
            errors=[]
            for i,changes in enumerate([{'schema':'old'}, {'mode':'train_resource'}, {'total_seconds':7200},
                    {'fit_cutoff_seconds':1201},{'max_gpu_allocator_bytes':4294967297}]):
                value=dict(schema=profile.SCHEMA,mode='projection_train_resource',qualification_id='INVENTED',
                    **profile.CAPS,fit_cutoff_seconds=1200,export_reserve_seconds=600);value.update(changes)
                path=out/('bad_'+str(i)+'.json');write(path,value)
                with patch.object(profile,'pinned',side_effect=AssertionError('Hash/payload unexpectedly entered')):
                    errors.append(must_raise(ValueError,lambda:profile.validate_plan(REPO,path,out/'NEVER_CREATED')))
            io=dict(raw_pin_hash_attempts=0,raw_pin_hash_read_bytes=0,raw_pin_hash_failures=0,raw_pin_hash_returns=0)
            actual=pin(PROFILE);bad=dict(actual,sha256='0'*64)
            must_raise(ValueError,lambda:supervisor._bootstrap_pin(REPO,bad,lambda:None,io),'raw source changed')
            assert supervisor._bootstrap_pin(REPO,actual,lambda:None,io)==PROFILE
            assert io['raw_pin_hash_failures']==1 and io['raw_pin_hash_returns']==1
            assert not (out/'NEVER_CREATED').exists()
            return dict(early_rejections=errors,bootstrap_stale_pin_rejected=True,raw_IO=io,output_created=False)
        check('M02_NEW_schema_caps_and_stale_bootstrap_no_payload',reject_schema_and_bootstrap)

        def clock_caps():
            class Boundary(RuntimeError):pass
            argv=['--repo',str(REPO),'--plan',str(PROFILE),'--output',str(out),
                '--launch-id','PURE_CLOCK','--supervisor-pid','1','--supervisor-create-time','1']
            rows=[]
            for start in (26528.671,32700.123,2.**40+.125):
                for stop,ok in [(start+1800,True),(math.nextafter(start+1800,math.inf),False)]:
                    args=argv+['--started-monotonic',repr(start),'--deadline-monotonic',repr(stop)]
                    with patch.object(profile.time,'monotonic',return_value=start+1),\
                         patch.object(profile,'Context',side_effect=Boundary('CONTEXT')):
                        if ok:must_raise(Boundary,lambda:profile.main(args))
                        else:must_raise(ValueError,lambda:profile.main(args),'Invalid supervisor monotonic clock')
                    rows.append(dict(start=repr(start),deadline=repr(stop),admitted=ok))
            ctx=profile.Context(REPO,out,100.,1900.,'CAPS');ctx.plan=dict(device='cpu',max_gpu_allocator_bytes=8)
            with patch.object(profile.time,'monotonic',return_value=1900.):must_raise(TimeoutError,ctx.guard)
            for allocated,reserved in [(9,0),(0,9)]:
                ctx.torch=types.SimpleNamespace(cuda=types.SimpleNamespace(max_memory_allocated=lambda d:allocated,max_memory_reserved=lambda d:reserved))
                with patch.object(profile.time,'monotonic',return_value=101.):must_raise(MemoryError,ctx.guard)
            return dict(absolute_clock_rows=rows,late_context_rejected=True,both_GPU_gauges_independently_capped=True)
        check('M03_actual_clock_argparse_and_independent_allocator_caps',clock_caps)

        def late_fit():
            fn=next(n for n in ptree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
            admit=next(n for n in fn.body if isinstance(n,ast.FunctionDef) and n.name=='admit_fit')
            block=next(n for n in fn.body if isinstance(n,ast.With) and any(isinstance(v,ast.Constant) and v.value=='one_outer_transaction_and_final_allF_head' for v in ast.walk(n)))
            rows=[]
            for label,clock,advance in [('already_late',1300.,False),('digest_crosses_cutoff',1299.,True)]:
                calls=[];now=[clock]
                directory=out/label;directory.mkdir()
                ctx=profile.Context(REPO,directory,100.,1900.,label)
                ctx.plan=dict(mode='projection_train_resource',fit_cutoff_seconds=1200)
                def digest(features):
                    calls.append('digest')
                    if advance:now[0]=1300.
                    return 'identity'
                def fit(*args,**kwargs):calls.append('FIT_ENTERED');raise AssertionError('Fit after cutoff')
                ns=dict(ctx=ctx,time=profile.time,param_digest=digest,system=types.SimpleNamespace(features=object(),fit=fit),cases=[])
                with patch.object(profile.time,'monotonic',side_effect=lambda:now[0]):
                    must_raise(TimeoutError,lambda:exec(compile(ast.fix_missing_locations(ast.Module(body=[admit,block],type_ignores=[])),str(PROFILE),'exec'),ns))
                assert 'FIT_ENTERED' not in calls
                assert calls==(['digest'] if advance else [])
                rows.append(dict(case=label,calls=calls,fit_entered=False))
            return rows
        check('M04_actual_nested_fit_block_rejects_late_before_and_after_digest',late_fit)

        def source_pairing():
            directory=out/'pairing';directory.mkdir();files={}
            for name in ('image','selection','counts'):
                p=directory/(name+'.invented');p.write_bytes(('invented '+name).encode());files[name]=pin(p)
            source=dict(files=files);supports=['s0','s1']
            def manifest():return dict(support_ids=supports,measurement='author_retained_catalogue_native_captured_integer_counts',
                missing='NaN_iff_unobserved_explicit_stored_zero_is_observed',provenance=dict(kind='HER2ST_original_gzip_TSV_conversion',
                **{k:dict(v,path=str(REPO/v['path'])) for k,v in files.items()}))
            p=directory/'assay.json';write(p,manifest());ctx=profile.Context(REPO,directory,time.monotonic(),time.monotonic()+10,'PAIR')
            assert profile.authenticate_converted_pair(ctx,p,source,supports)['support_ids']==supports
            rejected=[]
            for name in ('image','selection','counts'):
                value=manifest();value['provenance'][name]['sha256']='0'*64;write(p,value)
                rejected.append(must_raise(ValueError,lambda:profile.authenticate_converted_pair(ctx,p,source,supports),'pairing mismatch'))
            value=manifest();value['support_ids']=list(reversed(supports));write(p,value)
            must_raise(ValueError,lambda:profile.authenticate_converted_pair(ctx,p,source,supports),'support/native')
            return dict(wrong_raw_chain_rejections=rejected,support_order_rejected=True,invented_bytes_only=True)
        check('M05_actual_converted_metadata_pair_binding',source_pairing)

        def partial_and_deployment():
            phases=['one_outer_transaction_and_final_allF_head','own_save_drop_public_load','public_loaded_A1_full_and_subset']
            rows=[]
            for i,phase in enumerate(phases):
                directory=out/('partial_'+str(i));directory.mkdir();started=time.monotonic();deadline=started+1800
                launch=dict(launch_id='PARTIAL',supervisor_pid=os.getppid(),supervisor_create_time=1.,
                    started_monotonic=started,deadline_monotonic=deadline,output=str(directory),plan={'identity':'invented'})
                plan=dict(mode='projection_train_resource',total_seconds=1800)
                class Failure(RuntimeError):pass
                def fail(ctx):
                    ctx.stage=phase
                    error=Failure('invented failure');error.receipt={'status':'FAILED','completed_work':7};raise error
                argv=['--repo',str(REPO),'--plan',str(PROFILE),'--output',str(directory),
                    '--started-monotonic',repr(started),'--deadline-monotonic',repr(deadline),'--launch-id','PARTIAL',
                    '--supervisor-pid',str(os.getppid()),'--supervisor-create-time','1.0']
                with patch.object(profile,'read_json',return_value=(launch,b'{}')),\
                     patch.object(profile,'validate_plan',return_value=(plan,launch['plan'])),patch.object(profile,'execute',side_effect=fail):
                    assert profile.main(argv)==1
                result=json.loads((directory/'FAILED.json').read_text())
                expected='INCOMPLETE_TRAIN_RESOURCE' if i==0 else 'INCOMPLETE_DEPLOYMENT_RESOURCE'
                assert result['status']==expected and result['failure_phase']==phase
                assert result['nested_failure']=={'status':'FAILED','completed_work':7}
                assert not (directory/'result.json').exists()
                rows.append(dict(phase=phase,status=result['status'],partial_work_preserved=True))
            main=next(n for n in stree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
            terminal=next(n for n in ast.walk(main) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='terminal' for t in n.targets))
            scope=next(k.value for k in terminal.value.keywords if k.arg=='scientific_scope')
            actual=eval(compile(ast.Expression(scope),str(SUPERVISOR),'eval'),{})
            assert actual=='RESOURCE_ONLY_NO_HELD_TRUTH_OR_EFFICACY'
            return dict(partial_rows=rows,actual_supervisor_scientific_scope=actual)
        check('M06_actual_main_partial_receipts_and_resource_only_terminal_scope',partial_and_deployment)

        def import_inventory():
            ctx=types.SimpleNamespace(repo=REPO,plan=dict(source_pins=[],runtime_metadata_pins=[]),write=lambda *a,**k:None)
            fake=types.ModuleType('virtualst.unpinned');fake.__file__=str(PROFILE)
            with patch.dict(sys.modules,{'virtualst.unpinned':fake}):
                must_raise(RuntimeError,lambda:profile.verify_loaded_project(ctx),'Unpinned project import')
            return dict(unpinned_actual_project_origin_rejected=True)
        check('M07_actual_import_origin_boundary',import_inventory)

        def public_codec_scan():
            main=next(n for n in stree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
            fn=next(n for n in main.body if isinstance(n,ast.FunctionDef) and n.name=='scan_output')
            ns=dict(os=os,Path=Path,stat=stat,time=time,wall=lambda:None,out=out,
                plan={'max_output_bytes':8},child=types.SimpleNamespace(poll=lambda:None),
                io=dict(disk_scan_attempts=0,disk_scan_returns=0,disk_scan_entries=0,disk_scan_elapsed_seconds=0.),
                gauges={'sampled_output_disk_peak_bytes':'UNKNOWN'})
            exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),str(SUPERVISOR),'exec'),ns)
            scan=ns['scan_output']
            class Listing:
                def __init__(self,entries):self.entries=entries
                def __iter__(self):return iter(self.entries)
                def __enter__(self):return self
                def __exit__(self,*args):return False
            class Entry:
                def __init__(self,name,error=FileNotFoundError,size=0):self.path=str(out/name);self.error=error;self.size=size
                def is_symlink(self):return False
                def stat(self,**kwargs):
                    if self.error:raise self.error('fixture atomic rename')
                    return types.SimpleNamespace(st_mode=stat.S_IFREG,st_size=self.size)
            def invoke(name,*,active=True,error=FileNotFoundError,size=0):
                with patch.object(os,'scandir',return_value=Listing([Entry(name,error,size)])):
                    return scan(active=active)
            paths=['trained_bundle.'+'a'*32+'.partial/model/feature.npy','bank.partial-'+'b'*32+'/meta.json','child_progress.json.pending']
            for path in paths:
                assert invoke(path)==0
                must_raise(FileNotFoundError,lambda:invoke(path,active=False))
            for path in ['trained_bundle.short.partial/model/f.npy','trained_bundle.'+'A'*32+'.partial/model/f.npy','ordinary.npy']:
                must_raise(FileNotFoundError,lambda:invoke(path))
            must_raise(PermissionError,lambda:invoke(paths[0],error=PermissionError))
            must_raise(MemoryError,lambda:invoke('large.npy',error=None,size=9),'OUTPUT_DISK_CAP')
            assert invoke('final.npy',active=False,error=None,size=7)==7
            return dict(v002_public_codec_atomic_stage=paths[0],entry_live_only=True,strict_final=True,
                malformed_nonowned_permission_and_cap_failures_preserved=True)
        check('M08_actual_nested_scan_accepts_NEW_public_codec_stage_only_while_live',public_codec_scan)
        assert not any(n.split('.')[0] in FORBIDDEN for n in sys.modules),'Scientific module leaked'
    except BaseException:failures.append(dict(contract='worker_setup',traceback=traceback.format_exc()))
    finally:sys.meta_path.remove(blocker)
    report=dict(schema='virtualst.projection.resource.metadata_checks.v001',successful=not failures,
        testsRun=len(observations)+len(failures),observations=observations,failure_details=failures,
        elapsed_seconds=time.monotonic()-started,scope='NEW stdlib executor boundaries only; no model/GPU/real payload/weights')
    write(out/'metadata_result.json',report)
    return 0 if report['successful'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True)
    raise SystemExit(worker(parser.parse_args().worker))
