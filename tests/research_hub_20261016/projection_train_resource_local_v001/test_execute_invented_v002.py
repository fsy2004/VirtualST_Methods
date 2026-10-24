"""ONE invented integration through NEW execute and genuine v002 public learner.

Four cases x three supports, three genes, fake retained 8dim/197token backbone.
Admission and external pretrained/untrained constructors are explicit fixture
boundaries. No real scientific input, pretrained weight, CUDA or score is used.
"""
import argparse
from dataclasses import asdict
import gc
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
import weakref
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[3]
SCOPE=Path(__file__).resolve().parent
USER_SITE=Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
PROFILE=REPO/'tools/research_hub_20261016/profile_projection_train_resource_local_v002.py'


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')


def pin(path):
    raw=path.read_bytes()
    return dict(path=path.relative_to(REPO).as_posix(),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def worker(out):
    out=Path(out);started=time.monotonic();observations={};failure=None
    assert sys.flags.no_user_site,'Automatic user site must be disabled'
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='-1','CPU-only fixture'
    sys.path.append(str(USER_SITE));sys.path.insert(0,str(REPO/'src'))
    try:
        import numpy as np
        from PIL import Image
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        assert not torch.cuda.is_initialized(),'Fixture must not initialize CUDA'
        from virtualst.native_response_optimized_v001.contracts import Limits,Ledger
        from virtualst.native_response_optimized_v001.adapters import ingest_her2st
        import virtualst.native_response_optimized_v001.adapters as adapters
        import virtualst.image_context_measure_v002.adapters as image_adapters
        import virtualst.image_context_study_v001.data as study_data
        import virtualst.image_native_projection_v002.public as public
        from virtualst.he_st_tokens_v001 import loader
        profile=load(PROFILE,'projection_resource_invented_profile')
        fixture=load(REPO/'tests/native_response_optimized_v001/_fixtures.py','projection_resource_tiny')
        limits=Limits(row_block=4,gene_block=32,max_supports=16,max_genes=16,
            max_edges=1000,max_candidates=10000,max_view_bytes=32<<20,max_array_bytes=64<<20,
            max_artifact_bytes=32<<20,max_store_bytes=64<<20)
        ids=['A1','B1','C1','D1'];genes=['g0','g1','g2']
        data=out/'invented_inputs';data.mkdir();interfaces={'cases':[]}
        for j,cid in enumerate(ids):
            yy,xx=np.meshgrid(np.arange(48),np.arange(80),indexing='ij')
            rgb=np.stack((30+(3*xx+j*17+yy)%170,40+(2*yy+j*29+xx)%160,50+(xx+yy*2+j*11)%150),axis=2).astype(np.uint8)
            image=data/(cid+'.png');Image.fromarray(rgb).save(image)
            selection=data/(cid+'_selection.tsv')
            selection.write_text('x\ty\tpixel_x\tpixel_y\n0\t0\t12\t12\n1\t0\t38\t24\n2\t0\t70\t40\n',encoding='utf8')
            counts=data/(cid+'_counts.tsv.gz')
            with gzip.open(counts,'wt',encoding='utf8',newline='') as stream:
                stream.write('spot\tg0\tg1\tg2\n')
                for i,row in enumerate([[2+j,0,4],[1,3+j,2],[4,1,2+j]]):
                    if cid=='C1' and i==2:continue
                    stream.write(str(i)+'x0\t'+'\t'.join(map(str,row))+'\n')
            source=dict(case_id=cid,patient_id='patient_'+cid,reported_patient_id='reported_'+cid,
                source_id='invented_only',alias_ids=['alias_'+cid],files=dict(image=pin(image),selection=pin(selection),counts=pin(counts)))
            hspec={k:v for k,v in source.items() if k!='files'}
            hspec.update({k:dict(v,path=str(REPO/v['path'])) for k,v in source['files'].items()})
            hc,reader=ingest_her2st(hspec,data/(cid+'_converted'),limits=limits,ledger=Ledger(),deadline=time.monotonic()+30)
            interfaces['cases'].append(dict(source=source,converted=pin(reader.directory/'assay.json')))
            del hc,reader
        weight=data/'invented_untrained_identity.bin';weight.write_bytes(b'No pretrained weights: invented fixture identity only')
        weightpin=pin(weight)
        reference=dict(fixture.BASE,weight_path=weightpin['path'],weight_bytes=weightpin['bytes'],weight_sha256=weightpin['sha256'])
        model=dict(profile.MODEL_CONFIG,embedding_dim=8)
        plan=dict(mode='projection_train_resource',fit_ids=ids,support_count=12,genes=genes,
            model_config=model,graph_k=8,device='cpu',limits=asdict(limits),base_reference=reference,weight_pin=weightpin,
            fit_cutoff_seconds=1200,requested_support_indices=[0,2],requested_gene_indices=[0,2],
            panel_metadata_pin={'fixture':'invented_three_genes'},data_interfaces_pin={'fixture':'invented_F4_sources'})
        calls={'retained_factory':0,'architecture_requests':0,'architecture_factory':0,'prepare':0,'fit':0,'save':0,'load':0,'inventory':0,'held_truth_constructor':0}
        saved_refs={};bank_refs=[];fit_refs=[];factory_drop_checks=[]
        original_init,original_prepare,original_fit=public.System.__init__,public.System.prepare,public.System.fit
        original_save,original_load=public.System.save,public.load_system
        def retained(repo,*,device,ledger,seed):
            assert repo==REPO and device=='cpu' and seed==41
            def construct():calls['retained_factory']+=1;return fixture.factory()
            return construct
        def architecture(repo,ref):
            assert repo==REPO and ref==reference;calls['architecture_requests']+=1
            def construct():
                gc.collect()
                factory_drop_checks.append({k:r() is None for k,r in saved_refs.items()})
                assert saved_refs and all(r() is None for r in saved_refs.values()),'Original training objects survived into reload factory'
                calls['architecture_factory']+=1
                return fixture.factory()
            return construct
        def init(self,*args,**kwargs):
            assert calls['prepare']==0,'System must precede prepare foundation release'
            original_init(self,*args,**kwargs)
        def prepare(self,session,case_ids,directory,deadline,**kwargs):
            calls['prepare']+=1;assert list(case_ids)==ids
            assert directory.name=='shared_bank' and not directory.exists()
            scenes=original_prepare(self,session,case_ids,directory,deadline,**kwargs)
            assert len({id(s.bank) for s in scenes})==1
            bank_refs.append(weakref.ref(scenes[0].bank))
            return scenes
        def fit(self,cases,**kwargs):
            calls['fit']+=1
            assert [c.scene.case_id for c in cases]==ids
            assert len({c.patient_id for c in cases})==4
            assert sum(len(c.scene.support_ids) for c in cases)==12
            assert any(bool((c.counts[c.observed]==0).any()) for c in cases)
            assert any(bool((~c.observed).any()) for c in cases)
            for c in cases:assert bool(torch.isnan(c.counts[~c.observed]).all())
            fit_refs.extend(weakref.ref(c) for c in cases)
            assert kwargs['frozen_representation'] is False
            assert self.config.embedding_dim==8 and self.config.head_steps==16 and self.config.outer_steps==1 and self.config.row_block==4
            return original_fit(self,cases,**kwargs)
        def save(self,*args,**kwargs):
            calls['save']+=1
            saved_refs.update(system=weakref.ref(self),features=weakref.ref(self.features),predictor=weakref.ref(self.predictor))
            saved_refs.update({'ancestry_'+k:weakref.ref(v) for k,v in self.ancestry.items()})
            assert all(r() is None for r in fit_refs),'Fit cases survive disposal'
            return original_save(self,*args,**kwargs)
        def restore(*args,**kwargs):
            calls['load']+=1
            assert bank_refs[0]() is not None,'Original source-bound bank lost before reload'
            value=original_load(*args,**kwargs)
            assert value.projection_route==public.ROUTE
            return value
        def inventory(ctx):
            calls['inventory']+=1
            paths=sorted({str(Path(m.__file__).resolve().relative_to(REPO)).replace('\\','/') for n,m in sys.modules.items()
                if n.startswith('virtualst') and getattr(m,'__file__',None)})
            assert set(paths)<=profile.SOURCE_PATHS
            ctx.write('actual_runtime_import_inventory.json',dict(project=paths,fixture_runtime_coverage='Invented CPU integration only'),replace=True)
            return paths
        def forbidden_truth(*args,**kwargs):
            calls['held_truth_constructor']+=1
            raise AssertionError('Held truth capability requested by resource executor')
        def context(name):
            directory=out/name;directory.mkdir()
            ctx=profile.Context(REPO,directory,time.monotonic(),time.monotonic()+180.,name)
            ctx.plan=plan;ctx.plan_path=PROFILE
            return ctx
        from contextlib import ExitStack
        with ExitStack() as stack:
            for target,name,value in [(profile,'authenticate_input_metadata',lambda *a,**k:interfaces),
                (profile,'admit_runtime',lambda ctx:{'torch':torch,'numpy':np}),
                (profile,'verify_loaded_project',inventory),
                (profile,'validate_plan',lambda *a,**k:(plan,{'fixture':'admission deliberately injected'})),
                (loader,'base_reference',lambda:reference),(adapters,'retained_kaiko_factory',retained),
                (image_adapters,'architecture_factory',architecture),(public.System,'__init__',init),
                (public.System,'prepare',prepare),(public.System,'fit',fit),(public.System,'save',save),
                (public,'load_system',restore),(study_data,'OnceHeldTruth',forbidden_truth),(torch.cuda,'empty_cache',lambda:None)]:
                stack.enter_context(patch.object(target,name,new=value))
            # A validly pinned converted manifest from a different raw chain fails before a factory.
            first=interfaces['cases'][0];manifest_path=REPO/first['converted']['path'];raw=manifest_path.read_bytes()
            malformed=json.loads(raw);malformed['provenance']['counts']=dict(malformed['provenance']['counts'],sha256='0'*64)
            write(manifest_path,malformed);first['converted']=pin(manifest_path)
            rejected=context('wrong_pair')
            try:profile.execute(rejected)
            except ValueError as error:assert 'pairing mismatch' in str(error),str(error)
            else:raise AssertionError('Wrong converted ancestry accepted')
            assert calls['retained_factory']==0 and calls['prepare']==0 and calls['fit']==0
            manifest_path.write_bytes(raw);first['converted']=pin(manifest_path)
            good=context('actual_execute')
            result=profile.execute(good)
            assert result['status']=='COMPLETE_RESOURCE_QUALIFIED' and result['outer_transactions']==1
            assert result['fit']['algorithm']=='bounded_projection.v002' and result['fit']['status']=='SUCCESS'
            assert any(t['step']==0 and t['margin']>0 for t in result['fit']['trials'])
            assert result['fit']['terminal_objective']<result['fit']['baseline_objective']
            assert result['fit']['final_head']['status'] in ('CONVERGED','MAX_STEPS')
            assert len(result['fit']['fold_scalers'])==4 and len(result['fit']['patient_denominators'])==4
            assert calls['fit']==calls['prepare']==calls['save']==calls['load']==1
            assert calls['retained_factory']==1 and calls['architecture_factory']>=2
            assert calls['held_truth_constructor']==0
            assert (good.out/'trained_bundle/projection.json').is_file()
            agreement=json.loads((good.out/'reload_agreement.json').read_text())
            assert agreement['rtol']==1e-10 and agreement['atol']==1e-12
            assert np.load(good.out/'A1_trainingcase_H_prediction.npy',allow_pickle=False).shape==(3,3)
            assert not torch.cuda.is_initialized(),'Integration initialized CUDA'
            observations=dict(result=result,calls=calls,original_objects_released_at_every_reload_factory=factory_drop_checks,
                source_bank_preserved=True,wrong_pair_rejected_before_factory=True,
                actual_project_imports=inventory(good),config=plan['model_config'],N=12,G=3,embedding_dim=8,
                admission_stubs=['upstream manifest routing','runtime admission','final plan validation','runtime-origin inventory'],
                external_factory_stubs=['pretrained retained factory -> explicit fake8dim untrained backbone','untrained architecture -> same fake8dim structure'],
                actual_route='NEW execute -> public.v002.System.prepare/fit/save -> public.v002.load_system -> full/subset',
                no_full768_or_real_configuration_qualification=True)
    except BaseException:failure=traceback.format_exc()
    report=dict(schema='virtualst.projection.resource.invented_execute_checks.v002',successful=failure is None,
        testsRun=1,observations=observations,failure=failure,elapsed_seconds=time.monotonic()-started,
        scope='ONE actual NEW execute with public v002 fit/own codec; invented F4/12supports/G3/fake8dim CPU; real768 feasibility UNKNOWN')
    write(out/'integration_result.json',report)
    return 0 if report['successful'] else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True)
    raise SystemExit(worker(parser.parse_args().worker))
