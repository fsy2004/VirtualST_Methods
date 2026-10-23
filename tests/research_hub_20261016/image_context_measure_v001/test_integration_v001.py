"""D332 NEW integration checks. ROOT releases execution after all writers STOP.

Reuse the accepted dense molecular core as an independent tiny equation oracle;
do not rerun its old13 suites. Real RGB preprocessing and RoleTail are production.
"""
from pathlib import Path
import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import unittest
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[3]
USER_SITE=Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
if str(USER_SITE) not in sys.path:sys.path.append(str(USER_SITE))
sys.path.insert(0,str(REPO/'src'))
import numpy as np
import torch
from fixtures_v001 import (BASE,GENES,factory,limits,spec,make_hcase,make_system,dense_neighbors,trusted_layout)
from virtualst.native_context_measure_v001 import HOnlyCase
from virtualst.native_response_optimized_v001.source import HOnlySession,SourceSession,DirectoryAssay
from virtualst.native_response_optimized_v001.contracts import Ledger
from virtualst.image_context_measure_v001 import (Graph,Scene,FitScene,build_graph,fit,load,preflight)

ARTIFACTS=None
OBS={}
torch.set_num_threads(1)


def state(model):return {k:v.detach().clone() for k,v in model.state_dict().items()}
def flags(model):return {k:bool(v.requires_grad) for k,v in model.named_parameters()}
def modes(model):return {k:bool(v.training) for k,v in model.named_modules()}
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def dense_case(system,scene,features):
    s=system.model.spec;n=len(scene.support_ids)
    return HOnlyCase(features,torch.eye(n,dtype=torch.float64),dense_neighbors(scene.graph,n),
                     scene.support_ids,s.assay_id,s.feature_provenance,s.area_unit)


def dense_loss(system,cases,feature_grads=None):
    denominators={}
    for case in cases:denominators[case.patient_id]=denominators.get(case.patient_id,0)+int(case.observed.sum())
    result=torch.zeros((),dtype=torch.float64)
    for case in cases:
        with case.scene.bank.lease([case.scene.case_id]):
            f=system.model.features(case.scene,system.limits.row_block)
            if feature_grads is not None:f.retain_grad();feature_grads.append(f)
            mu=system.model.core.native_mean(dense_case(system,case.scene,f))
            pred=mu[case.observed];y=case.counts[case.observed]
            result=result+(pred-y*pred.log()).sum()/denominators[case.patient_id]/len(denominators)
    return result


class IntegrationTests(unittest.TestCase):
    def location(self,name):
        path=ARTIFACTS/name;path.mkdir(exist_ok=False);return path

    def test_01_production_RGB_native_mapping_and_sparse_dense(self):
        system,scenes,cases,session,calls=make_system(self.location('mapping'))
        self.assertEqual(calls,['initial_constructed_backbone'])
        self.assertTrue(system.engine._closed)
        self.assertTrue(all(not v.requires_grad for v in system.ancestry.values()))
        self.assertTrue(any(p.requires_grad for p in system.model.tail.parameters()))
        self.assertFalse(system.model.tail.training)
        for c in cases:
            c.validate(system.model.spec)
            self.assertEqual(c.scene.support_ids,session.case(c.scene.case_id).support_ids)

        self.assertTrue(torch.isnan(cases[-1].counts[-1]).all())
        self.assertEqual(float(cases[1].counts[0,1]),0.) # original source gene order was permuted
        errors={}
        for mode,programs in [('dynamic',2),('fixed',2),('local',2),('direct',2),('fixed',4)]:
            system.model.spec=spec(mode,programs)
            from virtualst.native_context_measure_v001 import MolecularMeasure
            system.model.core=MolecularMeasure(system.model.spec);system.model.eval()
            maxerr=0.
            for scene in scenes:
                with scene.bank.lease([scene.case_id]),torch.no_grad():
                    features=system.model.features(scene,2)
                    self.assertEqual(features.dtype,torch.float64);self.assertEqual(features.device.type,'cpu')
                    expected=system.model.core.native_mean(dense_case(system,scene,features))
                    actual=torch.cat([system.model.rows(features,scene.graph,s,min(s+2,len(features))) for s in range(0,len(features),2)])
                    maxerr=max(maxerr,float((actual-expected).abs().max()))
                    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-12)
                    if mode!='direct':
                        components=system.model.core.components(dense_case(system,scene,features))
                        torch.testing.assert_close(actual.sum(1),components['a'].sum(1),rtol=2e-12,atol=2e-12)
                subset=system.predict(scene,support_indices=[3,0],gene_indices=[2,0])
                torch.testing.assert_close(subset,expected[[3,0]][:,[2,0]],rtol=2e-12,atol=2e-12)
            errors[mode+str(programs)]=maxerr
        # Exact ties use IDs, other components are excluded; isolated row is self.
        centers=torch.tensor([[0.,0.],[1.,0.],[-1.,0.],[0.,0.]],dtype=torch.float64)
        components=torch.tensor([0,0,0,1],dtype=torch.int64)
        g=build_graph(centers,components,('q','z','a','iso'),k=2)
        self.assertEqual(g.indices[0].tolist(),[0,2]);self.assertEqual(g.indices[3,0].item(),3)
        self.assertEqual(g.weights[3].tolist(),[1.,0.])

        # Unrequested same-component sender differs; query's own local/context prefix identical.
        with scenes[0].bank.lease([s.case_id for s in scenes]):
            ca=scenes[0].bank.rows(scenes[0].case_id,0,2);cb=scenes[1].bank.rows(scenes[1].case_id,0,2)
            torch.testing.assert_close(ca.local[0],cb.local[0],rtol=0,atol=0)
            torch.testing.assert_close(ca.context[0],cb.context[0],rtol=0,atol=0)
            self.assertGreater(float((ca.local[1]-cb.local[1]).abs().max()),1e-4)
        # Failed authenticated leases invalidate their source; negative cases own fixtures.
        wrong_system,wrong_scenes,wrong_cases,_,_=make_system(self.location('badpatient'))
        with self.assertRaises((ValueError,TypeError)):
            dataclasses.replace(wrong_cases[0],patient_id='wrong_patient').validate(wrong_system.model.spec)
        wrong_system,wrong_scenes,wrong_cases,_,_=make_system(self.location('badsupport'))
        with self.assertRaises((ValueError,TypeError)):
            dataclasses.replace(wrong_scenes[0],support_ids=tuple(reversed(wrong_scenes[0].support_ids))).validate()
        OBS['sparse_dense']={'max_absolute_errors':errors,'initial_factory_calls':len(calls),'identity_A':True,'allG_subsets':True,'source_order_checked':True}

    def test_02_dense_joint_gradient_vs_actual_replay_and_float32_FD(self):
        system,scenes,cases,_,_=make_system(self.location('gradient'))
        # Only query observed in two scenes; unobserved sender must receive covectors.
        cases=[dataclasses.replace(c,observed=torch.tensor([[True,True,True]]+[[False]*3]*4),
                    counts=torch.where(torch.tensor([[True,True,True]]+[[False]*3]*4),c.counts,torch.full_like(c.counts,float('nan')))) for c in cases]
        original=state(system.model);prefix={k:v.clone() for k,v in system.ancestry.items()}
        leaves=[];loss=dense_loss(system,cases,leaves);loss.backward()
        dense={n:p.grad.detach().clone() for n,p in system.model.named_parameters() if p.requires_grad}
        sender_norms=[float(f.grad[1].abs().sum()) for f in leaves]
        self.assertTrue(all(x>1e-9 for x in sender_norms))
        self.assertTrue(all(torch.isfinite(g).all() for g in dense.values()))
        self.assertGreater(sum(float(g.abs().sum()) for n,g in dense.items() if n.startswith('tail.')),1e-6)
        system.model.zero_grad(set_to_none=True);captured={};realstep=torch.optim.Adam.step
        def checked_step(optimizer,*args,**kwargs):
            captured.update({n:p.grad.detach().clone() for n,p in system.model.named_parameters() if p.requires_grad})
            return realstep(optimizer,*args,**kwargs)
        with patch.object(torch.optim.Adam,'step',checked_step):receipt=fit(system,cases,steps=1,lr=.003)
        errors={}
        for name,gradient in dense.items():
            errors[name]=float((gradient-captured[name]).abs().max())
            torch.testing.assert_close(captured[name],gradient,rtol=2e-4 if name.startswith('tail.') else 2e-10,atol=2e-7 if name.startswith('tail.') else 2e-11)
        self.assertEqual(len(receipt),1);self.assertEqual(system.ledger.counts['joint_commits'],1)
        self.assertTrue(any(not torch.equal(original[k],v) for k,v in system.model.state_dict().items() if k.startswith('tail.')))
        for k,v in prefix.items():torch.testing.assert_close(system.ancestry[k],v,rtol=0,atol=0)
        system.model.load_state_dict(original);system.model.zero_grad(set_to_none=True)
        fd=[];named=dict(system.model.named_parameters())
        for prefixname in ('tail.block.','tail.norm.'):
            name=max((n for n in dense if n.startswith(prefixname)),key=lambda n:float(dense[n].abs().max()))
            gradient=dense[name];flat=int(gradient.abs().argmax());p=named[name];index=np.unravel_index(flat,tuple(p.shape))
            analytic=float(gradient[index]);self.assertGreater(abs(analytic),1e-7)
            value=float(p[index]);entries=[]
            for eps in (.01,.003,.001):
                with torch.no_grad():
                    p[index]=value+eps;plus=float(dense_loss(system,cases))
                    p[index]=value-eps;minus=float(dense_loss(system,cases));p[index]=value
                numeric=(plus-minus)/(2*eps);error=abs(numeric-analytic)
                entries.append({'epsilon':eps,'centered_difference':numeric,'absolute_error':error})
            for entry in entries[:2]:self.assertLessEqual(entry['absolute_error'],2e-6+.05*abs(analytic))
            fd.append({'parameter':name,'index':[int(i) for i in index],'autograd':analytic,'ladder':entries})
        OBS['joint_gradients']={'dense_loss':float(loss.detach()),'max_absolute_errors':errors,'sender_covector_L1':sender_norms,'float32_FD':fd,'selected_tail_updated':True,'prefix_unchanged':True}

    def test_03_rollback_after_actual_optimizer_mutation(self):
        system,_,cases,_,_=make_system(self.location('rollback'))
        before=state(system.model);beforeflags=flags(system.model);optimizers=[]
        realAdam=torch.optim.Adam
        def build(*args,**kwargs):
            optimizer=realAdam(*args,**kwargs);optimizers.append(optimizer)
            step=optimizer.step
            def fail(*a,**kw):step(*a,**kw);raise RuntimeError('invented poststep failure')
            optimizer.step=fail;return optimizer
        with patch.object(torch.optim,'Adam',build):
            with self.assertRaisesRegex(RuntimeError,'invented poststep failure'):fit(system,cases,steps=1,lr=.01)
        self.assertEqual(flags(system.model),beforeflags)
        for name,value in before.items():torch.testing.assert_close(system.model.state_dict()[name],value,rtol=0,atol=0)
        self.assertEqual(optimizers[0].state_dict()['state'],{})
        self.assertEqual(system.ledger.counts.get('joint_commits',0),0)
        self.assertEqual(system.ledger.counts['joint_rollbacks'],1)
        OBS['rollback']={'actual_step_then_throw':True,'tail_core_optimizer_restored':True}

    def test_04_RGB_count_learning_and_full_public_roundtrip(self):
        directory=self.location('public')
        system,scenes,cases,session,calls=make_system(directory,programs=1,width=8,learning=True)
        with torch.no_grad():initial=float(dense_loss(system,cases))
        before=state(system.model);receipt=fit(system,cases,steps=180,lr=.03)
        with torch.no_grad():final=float(dense_loss(system,cases))
        predictions=[system.predict(scene)[0] for scene in scenes]
        checkpoint={'initial_native_objective':initial,'final_native_objective':final,
                    'query_means':[p.tolist() for p in predictions],
                    'MSE':float(torch.stack([((pred-case.counts[0])**2).mean() for pred,case in zip(predictions,cases)]).mean()),
                    'fit_receipt':receipt,'actual_ledger':system.ledger.snapshot(),
                    'scope':'Pre-assertion learning evidence; not a PASS declaration'}
        OBS['public_learning_before_assertions']=checkpoint
        write(directory/'learning_checkpoint.json',checkpoint)
        self.assertLess(final,initial-.2*max(1.,abs(initial)))
        self.assertGreater(float(predictions[0][0]/predictions[0][1]),1.5)
        self.assertGreater(float(predictions[1][1]/predictions[1][0]),1.5)
        mse=float(torch.stack([((pred-case.counts[0])**2).mean() for pred,case in zip(predictions,cases)]).mean())
        self.assertLess(mse,9.)
        self.assertTrue(any(not torch.equal(before[k],v) for k,v in system.model.state_dict().items() if k.startswith('tail.')))
        saved=system.save(directory/'predictor');expectedstate=state(system.model)
        expectedflags=flags(system.model);expectedmodes=modes(system.model)
        restored=load(saved,root=REPO,device='cpu',limits=system.limits,ledger=Ledger(),constructed_factory=factory,trusted_layout=trusted_layout())
        self.assertEqual(flags(restored.model),expectedflags)
        self.assertEqual(modes(restored.model),expectedmodes)
        for k,v in expectedstate.items():torch.testing.assert_close(restored.model.state_dict()[k],v,rtol=0,atol=0)
        hc,params=make_hcase(directory,'new_rgb','new_patient',sign=-1)
        newH=HOnlySession({hc.case_id:hc},limits=system.limits,ledger=Ledger())
        newscene=restored.prepare(newH,[hc.case_id],directory/'new_bank',math.inf,k=2)[0]
        expected=system.predict(newscene)
        torch.testing.assert_close(restored.predict(newscene),expected,rtol=0,atol=0)
        torch.testing.assert_close(restored.predict(newscene,support_indices=[4,0],gene_indices=[2,0]),expected[[4,0]][:,[2,0]],rtol=0,atol=0)
        manifest=json.loads((saved/'bundle.json').read_text())
        self.assertEqual(set(manifest['inventory']),{'ancestry','model'})
        self.assertEqual(set(manifest['inventory']['model']),set(expectedstate))
        self.assertTrue(all('counts' not in k and 'observed' not in k for group in manifest['inventory'].values() for k in group))
        write(directory/'child_request.json',{'bundle':str(saved),'H_params':params,'expected_flags':expectedflags,'expected_modes':expectedmodes})
        np.save(directory/'expected_new_rgb.npy',expected.numpy(),allow_pickle=False)
        # Remove every fit/session/bank/optimizer reference before child invocation.
        del cases,scenes,session,system,restored,newscene,newH,hc;gc.collect()
        command=[sys.executable,'-s','-B','-X','utf8',str(Path(__file__).resolve()),'--fresh-child',str(directory/'child_request.json'),'--child-output',str(directory/'child')]
        completed=subprocess.run(command,cwd=str(REPO),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        (directory/'child_stdout.txt').write_bytes(completed.stdout);(directory/'child_stderr.txt').write_bytes(completed.stderr)
        self.assertEqual(completed.returncode,0,completed.stderr.decode(errors='replace'))
        actual=np.load(directory/'child'/'new_rgb.npy',allow_pickle=False)
        np.testing.assert_array_equal(actual,expected.numpy())
        child=json.loads((directory/'child'/'receipt.json').read_text());self.assertTrue(child['zero_RNA_access'])
        OBS['public_workflow']={'steps':len(receipt),'initial_native_objective':initial,'final_native_objective':final,'query_means':[p.tolist() for p in predictions],'MSE':mse,'full_saved_ancestry':True,'same_and_fresh_process_newRGB_equal':True,'child':child}

    def test_05_preflight_source_shape_and_flags_before_factory(self):
        directory=self.location('preflight');system,_,_,_,_=make_system(directory)
        saved=system.save(directory/'valid');base=json.loads((saved/'bundle.json').read_text());counts=[]
        def poison():counts.append(1);raise AssertionError('factory ran before preflight rejection')
        def attempt(name,mutate):
            destination=directory/name;shutil.copytree(saved,destination)
            meta=copy.deepcopy(base);mutate(destination,meta);write(destination/'bundle.json',meta)
            with self.assertRaises((ValueError,TypeError,FileNotFoundError,MemoryError)):
                load(destination,root=REPO,device='cpu',limits=limits(),ledger=Ledger(),constructed_factory=poison,trusted_layout=trusted_layout())
            self.assertEqual(counts,[])
        # Authenticated NPY/header/hash agrees; independent shape admission must reject.
        def wrongshape(destination,meta):
            record=meta['inventory']['model']['core.V'];path=destination/record['file']
            array=np.load(path,allow_pickle=False);array=np.concatenate((array,array[:1]),axis=0)
            np.save(path,array,allow_pickle=False)
            record.update(shape=list(array.shape),dtype=str(array.dtype),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        attempt('bad_shape',wrongshape)
        attempt('bad_flag',lambda d,m:m['flags'].__setitem__('tail.norm.weight','false'))
        attempt('huge_spec',lambda d,m:m['spec'].__setitem__('width',10**9))
        sourcekeys=[key for key in ('source_sha256','source_pins','sources') if key in base]
        self.assertTrue(sourcekeys,'bundle must bind source architecture provenance')
        def sourcechange(destination,meta):
            value=meta[sourcekeys[0]]
            if isinstance(value,dict):
                key=next(iter(value))
                if isinstance(value[key],str):value[key]='0'*64
                else:value[key]['sha256']='0'*64
            else:value[0]['sha256']='0'*64
        attempt('bad_source',sourcechange)
        OBS['preflight']={'bad_shape_authenticated':True,'bad_flags':True,'huge_spec':True,'source_mismatch':True,'poison_factory_calls':len(counts)}

    def test_06_cached_source_mutation_rejects_prediction(self):
        directory=self.location('mutation');system,scenes,_,_,_=make_system(directory)
        scene=scenes[0];before=state(system.model)
        candidate=next(path for path in scene.bank.directory.glob('*.npy') if '_local.npy' in path.name)
        data=bytearray(candidate.read_bytes());data[-1]^=1;candidate.write_bytes(data)
        with self.assertRaises((ValueError,RuntimeError)):system.predict(scene)
        for name,value in before.items():torch.testing.assert_close(system.model.state_dict()[name],value,rtol=0,atol=0)
        OBS['mutation']={'authenticated_bank_member_mutated':True,'prediction_rejected':True,'model_unchanged':True}

    def test_07_same_grad_mode_chunk_extraction_and_replay(self):
        system,scenes,cases,_,_=make_system(self.location('gradmode'))
        original=system.model.tail.forward;observed=[]
        def branch_sensitive(chunk):
            active=torch.is_grad_enabled();observed.append(active)
            value=original(chunk)
            # Represents the real branch risk without pretending to probe CUDA.
            return value if active else value+.025
        with patch.object(system.model.tail,'forward',branch_sensitive):
            with scenes[0].bank.lease([scenes[0].case_id]),torch.no_grad():
                frozen=system.model.features(scenes[0],2,detach_chunks=True)
            self.assertFalse(frozen.requires_grad)
            with scenes[0].bank.lease([scenes[0].case_id]):
                differentiable=system.model.features(scenes[0],2)
            self.assertTrue(differentiable.requires_grad)
            torch.testing.assert_close(frozen,differentiable.detach(),rtol=0,atol=0)
            receipt=fit(system,cases,steps=1,lr=.001)
        self.assertEqual(len(receipt),1);self.assertTrue(observed and all(observed))
        OBS['sameforward']={'all_initial_and_replay_tail_chunks_grad_enabled':True,
                            'initial_chunks_detached':True,'dense_oracle_graph_retained':True,
                            'strict_forward_equality_retained':True,'tail_chunk_forwards':len(observed),
                            'actualCUDA_numerical_behavior':'UNTESTED'}

def fresh_child(request,output):
    output=Path(output);output.mkdir(exist_ok=False)
    data=json.loads(Path(request).read_text());counter={'RNA':0,'base_load':0,'factory':0}
    def forbidden(*args,**kwargs):counter['RNA']+=1;raise AssertionError('RNA unavailable in H-only deployment')
    def forbidden_base(*args,**kwargs):counter['base_load']+=1;raise AssertionError('original pretrained source unavailable after save')
    def counted_factory():counter['factory']+=1;return factory()
    from virtualst.native_response_optimized_v001.adapters import hcase_her2st
    from virtualst.he_st_tokens_v001 import loader
    import virtualst.native_response_optimized_v001.source as sources
    with patch.object(SourceSession,'assay_block',forbidden),patch.object(DirectoryAssay,'read',forbidden),patch.object(sources,'aligned_read',forbidden),patch.object(loader,'load_base',forbidden_base):
        system=load(data['bundle'],root=REPO,device='cpu',limits=limits(),ledger=Ledger(),constructed_factory=counted_factory,trusted_layout=trusted_layout())
        if flags(system.model)!=data['expected_flags'] or modes(system.model)!=data['expected_modes']:raise AssertionError('flags not restored')
        if 'counts' in data['H_params']:raise AssertionError('RNA source supplied')
        hc=hcase_her2st(data['H_params'],limits=limits(),ledger=Ledger(),deadline=math.inf)
        session=HOnlySession({hc.case_id:hc},limits=limits(),ledger=Ledger())
        if hasattr(session,'assays') or hasattr(session,'assay_block'):raise AssertionError('H-only graph exposes RNA')
        scene=system.prepare(session,[hc.case_id],output/'new_bank',math.inf,k=2)[0]
        mean=system.predict(scene);subset=system.predict(scene,support_indices=[4,0],gene_indices=[2,0])
        torch.testing.assert_close(subset,mean[[4,0]][:,[2,0]],rtol=0,atol=0)
        np.save(output/'new_rgb.npy',mean.numpy(),allow_pickle=False)
    write(output/'receipt.json',{'zero_RNA_access':counter['RNA']==0,'original_base_loads':counter['base_load'],'architecture_factory_calls':counter['factory'],'requires_grad_match':True,'module_modes_match':True,'newRGB_supports':len(hc.support_ids),'full_genes':len(GENES),'subset_fullscene_equal':True,'scientific_scope':'invented RGB/retained Tiny only'})

class RecordingResult(unittest.TextTestResult):
    def startTest(self,test):
        self.method_started=time.monotonic();super().startTest(test)
    def checkpoint(self,test,kind,err):
        record={'method':test.id(),'kind':kind,'traceback':''.join(traceback.format_exception(*err)),
                'observations':OBS,'elapsed_method_seconds':time.monotonic()-self.method_started}
        write(ARTIFACTS/(test._testMethodName+'_'+kind+'.json'),record)
        self.stream.write(record['traceback']);self.stream.flush()
    def addFailure(self,test,err):
        super().addFailure(test,err);self.checkpoint(test,'failure',err)
    def addError(self,test,err):
        super().addError(test,err);self.checkpoint(test,'error',err)
    def stopTest(self,test):
        OBS.setdefault('method_elapsed_seconds',{})[test.id()]=time.monotonic()-self.method_started
        write(ARTIFACTS/'completed_methods_checkpoint.json',{'testsRun':self.testsRun,
              'failures':len(self.failures),'errors':len(self.errors),'observations':OBS})
        super().stopTest(test)

def main():
    global ARTIFACTS
    parser=argparse.ArgumentParser();parser.add_argument('--artifact-dir');parser.add_argument('--methods',nargs='*');parser.add_argument('--fresh-child');parser.add_argument('--child-output');args=parser.parse_args()
    if args.fresh_child:return fresh_child(args.fresh_child,args.child_output)
    ARTIFACTS=Path(args.artifact_dir);ARTIFACTS.mkdir(exist_ok=True)
    suite=unittest.TestSuite(IntegrationTests(name) for name in args.methods) if args.methods else unittest.defaultTestLoader.loadTestsFromTestCase(IntegrationTests)
    started=time.monotonic();result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(suite)
    imported={n:str(m.__file__) for n,m in sys.modules.items() if n.startswith('virtualst') and getattr(m,'__file__',None)}
    report={'schema':'image_context_measure.constructed_validation.v001','testsRun':result.testsRun,'successful':result.wasSuccessful(),'failures':len(result.failures),'errors':len(result.errors),'elapsed_seconds':time.monotonic()-started,'observations':OBS,'actual_project_imports':imported,'scope':'NEW invented RGB+production retained ImageEngine/RoleTail integration; no actual Kaiko/realpayload/GPU/server/efficacy','torch_version':torch.__version__,'failure_details':[(str(t),tb) for t,tb in result.failures+result.errors]}
    write(ARTIFACTS/'test_result.json',report)
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()