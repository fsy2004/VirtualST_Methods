"""NEW actual executor factory lifecycle contracts; root finite release only.

Invented RGB/native integer counts and the existing retained Tiny backbone are
used with canonical production ImageEngine/System/training/public persistence.
Only the heavyweight retained builder and original weight-pin I/O are injected.
No old suite, actual data, retained weight, GPU or server is exercised.
"""
import argparse
import ast
from contextlib import contextmanager
import copy
from dataclasses import replace
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import traceback
import types
import weakref
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[3]
SCOPE=Path(__file__).resolve().parent
PROFILE=REPO/'tools/research_hub_20261016/profile_image_study_local_v002.py'
SUPERVISOR=REPO/'tools/research_hub_20261016/supervise_image_study_local_v002.py'
OLD_PROFILE=REPO/'tools/research_hub_20261016/profile_image_study_local_v001.py'
USER_SITE=Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def must_raise(kind,call,text=''):
    try:call()
    except kind as error:
        if text and text not in str(error):raise AssertionError('Unexpected rejection: '+str(error))
        return str(error)
    raise AssertionError('Expected '+kind.__name__)


def load_tool(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def nested_factory(tree):
    execute=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute')
    return execute,next(n for n in ast.walk(execute) if isinstance(n,ast.FunctionDef) and n.name=='factory')


def compile_nested(node,namespace,path):
    exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(node)],type_ignores=[])),str(path),'exec'),namespace)
    return namespace[node.name]


def worker(out,deadline):
    out=Path(out);started=time.monotonic();observations={};failures=[];count=0;shared={}
    if not sys.flags.no_site or not sys.flags.no_user_site:raise ValueError('Worker requires -S -s')
    if not math.isfinite(deadline) or not started<deadline<=started+300.:raise ValueError('Root common finite deadline required')
    def check(name,call):
        nonlocal count
        count+=1
        try:observations[name]=call()
        except BaseException:failures.append(dict(contract=name,traceback=traceback.format_exc()))
        write(out/'checkpoint.json',dict(testsRun=count,failures=failures,observations=observations))
    tree=ast.parse(PROFILE.read_text(encoding='utf-8-sig'))
    oldtree=ast.parse(OLD_PROFILE.read_text(encoding='utf-8-sig'))
    profile=load_tool(PROFILE,'actual_executor_factory_v002')

    def static_callsites_and_help():
        cli=[]
        for path in (PROFILE,SUPERVISOR):
            result=subprocess.run([sys.executable,'-S','-s','-B','-X','utf8',str(path),'--help'],cwd=REPO,
                stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            assert result.returncode==0 and result.stdout.startswith(b'usage:'),result.stderr.decode(errors='replace')
            cli.append(dict(path=path.relative_to(REPO).as_posix(),exit=0,help_bytes=len(result.stdout)))
        execute,factorynode=nested_factory(tree)
        calls=[n for n in ast.walk(factorynode) if isinstance(n,ast.Call)]
        helper=next(n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='fresh_grouped_system')
        kwargs={k.arg:k.value for k in helper.keywords}
        assert isinstance(kwargs['retained_factory'],ast.Name) and kwargs['retained_factory'].id=='retained_system'
        assert ast.unparse(kwargs['base_reference'])=='loader.base_reference'
        assert ast.unparse(kwargs['ledger'])=='ledger' and ast.unparse(kwargs['limits'])=='limits'
        assert any(isinstance(n,ast.ImportFrom) and n.module=='virtualst.image_context_measure_v002.adapters'
                   and any(a.name=='retained_system' for a in n.names) for n in ast.walk(execute))
        assert not any(isinstance(n,ast.Name) and n.id in {'engine','initial','System'} for n in ast.walk(factorynode))
        deletions=[n for n in ast.walk(execute) if isinstance(n,ast.Delete) and
                   {'initial','engine'}<=set(x.id for x in n.targets if isinstance(x,ast.Name))]
        assert len(deletions)==1 and deletions[0].lineno<factorynode.lineno
        helperdef=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fresh_grouped_system')
        pinner=next(n for n in ast.walk(helperdef) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='pinned')
        assert {k.arg:ast.unparse(k.value) for k in pinner.keywords}=={'guard':'ctx.guard','io':'ctx.io'}
        assert any(isinstance(n,ast.Call) and ast.unparse(n.func)=='system.engine.close' for n in ast.walk(helperdef))
        assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='prepare' for n in ast.walk(helperdef))
        return dict(two_stdlib_CLIs=cli,execute_calls_actual_helper=True,canonical_retained_factory_binding=True,
            initial_and_old_engine_deleted_before_factory=True,pinned_weight_IO_guard_and_accounting_wired=True,
            no_prefix_prepare_inside_arm_factory=True,actual_nested_factory_source_selected_for_lifecycle=True)
    check('01_new_CLIs_and_actual_execute_factory_callsites',static_callsites_and_help)

    # Existing declared paths are appended without site.main/addsitedir/.pth.
    sys.path.append(str(Path(sys.executable).parent/'Lib/site-packages'))
    sys.path.append(str(USER_SITE));sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(SCOPE))
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from _fixtures_v001 import BASE,GENES,factory as tiny_factory,limits,make_hcase,trusted_layout
    from virtualst.native_response_optimized_v001.contracts import Ledger
    from virtualst.native_response_optimized_v001.imaging import ImageEngine
    from virtualst.native_response_optimized_v001.source import HOnlySession
    from virtualst.image_context_measure_v002.adapters import System
    from virtualst.image_context_measure_v002.contracts import MeasureSpec,FitScene
    from virtualst.image_context_study_v001.contracts import ARMS
    from virtualst.image_context_study_v001.initialization import initialize_common,state_hash
    from virtualst.image_context_study_v001.training import fit
    from virtualst.image_context_study_v001.persistence import save,load
    from virtualst.he_st_tokens_v001 import loader

    def spec(mode='dynamic',programs=4,width=16,seed=41):
        return MeasureSpec(feature_dim=16,genes=GENES,programs=programs,rank=2,width=width,mode=mode,seed=seed,
            assay_id='invented_native_integer_counts',feature_provenance='actual_executor_helper_retained_Tiny_RGB',
            area_unit='one_original_native_support_identity_A')
    def context(name):
        directory=out/name;directory.mkdir()
        value=profile.Context(REPO,directory,deadline-300.,deadline,'FACTORY_CONSTRUCTED_ONLY')
        reference=loader.base_reference()
        value.plan=dict(mode='grouped_effect',device='cpu',base_reference=reference,
            weight_pin={k:reference['weight_'+k] for k in ('path','bytes','sha256')})
        value.native=Ledger()
        return value
    def invented_builder(records):
        def retained(root,parsed,*,device,limits,ledger,seed):
            assert root==REPO and device=='cpu' and seed==parsed.seed==41
            engine=ImageEngine(tiny_factory,device=device,base_reference=BASE,limits=limits,ledger=ledger)
            assert not engine._closed and engine._backbone is not None
            system=System(engine,parsed,architecture='constructed_fake')
            records.append(dict(engine=weakref.ref(engine),system=weakref.ref(system),constructor_foundation_live=True,
                ancestry_count=len(system.ancestry),tail_hash=state_hash(system.model.tail.state_dict()),
                encoder_hash=state_hash(system.model.core.encoder.state_dict())))
            return system
        return retained
    def weight_seam(ctx,calls):
        def pinned(repo,pin,*,guard,io):
            guard()
            assert repo==REPO and pin==ctx.plan['weight_pin'] and io is ctx.io
            calls.append(dict(pin=copy.deepcopy(pin),common_deadline=ctx.deadline,real_weight_bytes_read=0))
            guard();return Path('INJECTED_NO_ORIGINAL_WEIGHT_OPEN')
        return pinned

    def lifecycle_and_public_roundtrip():
        lim=limits();ledger=Ledger();base_spec=spec()
        fit_h,_=make_hcase(out/'inputs','fit','patient_F',1)
        held_h,_=make_hcase(out/'inputs','held','patient_H',-1)
        hsession=HOnlySession({'fit':fit_h,'held':held_h},limits=lim,ledger=ledger)
        engine=ImageEngine(tiny_factory,device='cpu',base_reference=BASE,limits=lim,ledger=ledger)
        initial=System(engine,base_spec,architecture='constructed_fake')
        scenes=initial.prepare(hsession,('fit','held'),out/'shared_bank',deadline,k=2)
        fit_scene,held_scene=scenes;bank=fit_scene.bank
        assert held_scene.bank is bank and engine._closed and engine._backbone is None
        old_execute,oldnode=nested_factory(oldtree)
        oldns=dict(ctx=types.SimpleNamespace(guard=lambda:None),torch=torch,System=System,engine=engine,
            spec=base_spec,replace=replace,bank=bank)
        oldfactory=compile_nested(oldnode,oldns,OLD_PROFILE)
        old_error=must_raise(ValueError,lambda:oldfactory(arm='dynamic',mode='dynamic',programs=4,width=16,seed=41),'Foundation released')
        oldsystem_ref=weakref.ref(initial);oldengine_ref=weakref.ref(engine)
        del oldfactory,oldns,initial,engine;gc.collect()
        assert oldsystem_ref() is None and oldengine_ref() is None,'Initial or old engine reference retained'
        y=torch.tensor([[2.,1.,3.],[4.,2.,1.],[1.,3.,2.],[0.,2.,4.],[2.,1.,1.]],dtype=torch.float64)
        cases=[FitScene(fit_scene,y,torch.ones_like(y,dtype=torch.bool),'patient_F')]
        ctx=context('six_arm_context');records=[];pin_calls=[]
        builder=invented_builder(records)
        execute,newnode=nested_factory(tree)
        namespace=dict(ctx=ctx,torch=torch,replace=replace,spec=base_spec,bank=bank,retained_system=builder,
            loader=loader,limits=lim,ledger=ctx.native,fresh_grouped_system=profile.fresh_grouped_system)
        actualfactory=compile_nested(newnode,namespace,PROFILE)
        systems={};states={};signatures=set();storage_sets=[];arm_records={}
        prefix_before=ledger.counts.get('prefix_batch_attempts',0)
        with patch.object(profile,'pinned',side_effect=weight_seam(ctx,pin_calls)):
            for arm,(mode,k,frozen) in ARMS.items():
                system=actualfactory(arm=arm,mode=mode,programs=k,width=16,seed=41)
                assert system.engine._closed and system.engine._backbone is None
                assert system.bank is bank and system.spec is system.model.spec
                assert (system.spec.mode,system.spec.programs,system.spec.width,system.spec.seed)==(mode,k,16,41)
                init=initialize_common(system,cases)
                signatures.add((init['tail_hash'],init['encoder_hash'],tuple(init['mean'])))
                pointers={p.untyped_storage().data_ptr() for p in system.model.parameters()}
                pointers|={p.untyped_storage().data_ptr() for p in system.ancestry.values()}
                for prior in storage_sets:assert not (pointers&prior),'Arm parameters/ancestry share storage'
                storage_sets.append(pointers);systems[arm]=system;states[arm]=state_hash(system.model.state_dict())
                arm_records[arm]=dict(mode=mode,programs=k,width=16,seed=41,frozen_image_during_fit=frozen,
                    constructor_foundation_live=records[-1]['constructor_foundation_live'],foundation_closed=True,
                    shared_bank_identity=bank.identity,init=init)
        assert len(systems)==6 and len(signatures)==1 and len(pin_calls)==6
        assert ledger.counts.get('prefix_batch_attempts',0)==prefix_before
        assert ctx.native.counts['grouped_fresh_factory_attempts']==ctx.native.counts['grouped_fresh_factory_returns']==6
        assert ctx.native.counts['image_factory_attempts']==ctx.native.counts['image_factory_returns']==6
        assert ctx.native.counts['image_foundation_releases']==6
        trained=systems.pop('dynamic');before=state_hash(trained.model.state_dict())
        report=fit(trained,cases,steps=2,lr=.003,deadline=min(deadline-5.,ctx.deadline))
        report.pop('optimizer_state')
        assert report['status']=='complete' and report['attempts']==report['commits']==2 and report['rollbacks']==0
        assert state_hash(trained.model.state_dict())!=before
        for arm,system in systems.items():assert state_hash(system.model.state_dict())==states[arm]
        prediction=trained.predict(held_scene)
        assert prediction.shape==(5,3) and bool(torch.isfinite(prediction).all()) and bool((prediction>0).all())
        bundle=save(trained,out/'dynamic_public_bundle',provenance=dict(init=arm_records['dynamic']['init'],fit=report))
        trained_ref=weakref.ref(trained);del trained;gc.collect()
        assert trained_ref() is None,'Trained model retained after public export/drop'
        reload_calls=[]
        def reload_factory():reload_calls.append(1);return tiny_factory()
        def no_original_weight(*args,**kwargs):raise AssertionError('Original retained weight opened during public reload')
        reload_ledger=Ledger()
        with patch.object(loader,'load_base',side_effect=no_original_weight):
            restored=load(bundle,root=REPO,device='cpu',limits=lim,ledger=reload_ledger,
                constructed_factory=reload_factory,trusted_layout=trusted_layout())
            torch.testing.assert_close(restored.predict(held_scene),prediction,rtol=0,atol=0)
            new_h,_=make_hcase(out/'new_H_only','newH','patient_newH',1)
            new_scene=restored.prepare(HOnlySession({'newH':new_h},limits=lim,ledger=reload_ledger),('newH',),out/'new_H_bank',deadline,k=2)[0]
            assert restored.engine._closed and restored.engine._backbone is None
            new_prediction=restored.predict(new_scene)
            assert new_prediction.shape==(5,3) and bool(torch.isfinite(new_prediction).all()) and bool((new_prediction>0).all())
        assert reload_calls==[1]
        np.save(out/'new_H_only_prediction.npy',new_prediction.numpy(),allow_pickle=False)
        shared.update(bank=bank,limits=lim,spec=base_spec)
        return dict(old_actual_factory_rejected=old_error,initial_and_old_engine_dropped=True,arms=arm_records,
            actual_nested_execute_factory_used=True,independent_storage=True,matched_tail_encoder_and_common_mean=True,
            shared_bank_prepared_once=True,grouped_factory_counts=dict(ctx.native.counts),
            injected_weight_binding_calls=len(pin_calls),original_weight_bytes_read=0,weight_pin_accounting='Injected seam; actual guarded/charged pinned call verified in source',
            dynamic_fit=report,public_save_drop_reload_exact=True,new_H_only_prediction=True,public_reload_factory_calls=len(reload_calls),
            actual_common_deadline=deadline,common_context_deadline=ctx.deadline)
    check('02_old_rejection_actual_six_factory_lifecycle_and_public_roundtrip',lifecycle_and_public_roundtrip)

    def binding_deadline_cleanup():
        if 'bank' not in shared:raise AssertionError('Lifecycle fixture failed before bank was available')
        bank=shared['bank'];lim=shared['limits'];parsed=shared['spec'];results=[]
        for kind in ('base_mismatch','weight_mismatch','expired_before_factory','post_factory_deadline','image_spec_mismatch','opaque_factory_failure'):
            ctx=context(kind);records=[];pins=[];normal=invented_builder(records)
            if kind=='base_mismatch':ctx.plan['base_reference']=dict(ctx.plan['base_reference'],unexpected='reject')
            if kind=='weight_mismatch':ctx.plan['weight_pin']=dict(ctx.plan['weight_pin'],bytes=1)
            if kind=='expired_before_factory':ctx.deadline=time.monotonic()-1.
            def builder(*args,**kwargs):
                if kind=='opaque_factory_failure':raise RuntimeError('INVENTED_OPAQUE_FACTORY_FAILURE_BEFORE_ALLOCATION')
                system=normal(*args,**kwargs)
                if kind=='post_factory_deadline':ctx.deadline=time.monotonic()-1.
                return system
            candidate_bank=types.SimpleNamespace(image_spec={'wrong':'injected'}) if kind=='image_spec_mismatch' else bank
            expected=TimeoutError if kind in {'expired_before_factory','post_factory_deadline'} else (RuntimeError if kind=='opaque_factory_failure' else ValueError)
            with patch.object(profile,'pinned',side_effect=weight_seam(ctx,pins)):
                error=must_raise(expected,lambda:profile.fresh_grouped_system(ctx,parsed,candidate_bank,
                    retained_factory=builder,base_reference=loader.base_reference,limits=lim,ledger=ctx.native,seed=41))
            early=kind in {'base_mismatch','weight_mismatch','expired_before_factory'}
            assert len(pins)==(0 if early else 1)
            assert ctx.native.counts.get('grouped_fresh_factory_attempts',0)==(0 if early else 1)
            assert ctx.native.counts.get('grouped_fresh_factory_returns',0)==0
            if records:
                # Even if the exception traceback keeps the System alive, its
                # actual engine must already have released the foundation.
                engine=records[0]['engine']()
                assert engine is None or (engine._closed and engine._backbone is None)
                assert ctx.native.counts['image_foundation_releases']==1
            results.append(dict(case=kind,error=error,weight_binding_calls=len(pins),counts=dict(ctx.native.counts),
                foundation_cleanup_on_returned_system=True if records else 'NOT_ALLOCATED_BY_FIXTURE',deadline=ctx.deadline))
        return dict(cases=results,early_binding_and_common_deadline_guards=True,
            returned_system_cleanup=True,failed_factory_partial_internal_work='UNKNOWN_IN_GENERAL; fixture failure occurs before allocation')
    check('03_weight_binding_common_deadline_failure_cleanup_and_counters',binding_deadline_cleanup)
    imported={n:str(m.__file__) for n,m in sys.modules.items() if n.startswith('virtualst') and getattr(m,'__file__',None)}
    report=dict(schema='virtualst.image_study.executor_factory.constructed.v001',successful=not failures,testsRun=count,
        failures=len(failures),errors=0,elapsed_seconds=time.monotonic()-started,observations=observations,
        failure_details=failures,actual_project_imports=imported,
        scope='NEW actual factory lifecycle only; invented RGB/retained Tiny CPU; original suites and real data/weights/CUDA/server not run')
    write(out/'test_result.json',report)
    print(json.dumps({k:report[k] for k in ('successful','testsRun','failures','elapsed_seconds')}),flush=True)
    return 0 if report['successful'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True);parser.add_argument('--deadline-monotonic',type=float,required=True)
    args=parser.parse_args();raise SystemExit(worker(args.worker,args.deadline_monotonic))
