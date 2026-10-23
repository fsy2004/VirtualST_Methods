"""Finite v002 repair checks; execution requires a separate root release.

Only invented RGB and the retained Tiny architecture are used. The old core's
native_mean uses tanh and is deliberately NOT the v002 equation oracle.
"""
from pathlib import Path
import argparse
import copy
import dataclasses
import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
if str(USER_SITE) not in sys.path: sys.path.append(str(USER_SITE))
sys.path.insert(0, str(REPO/'src'))
import numpy as np
import torch
from torch.nn import functional as F
from fixtures_v002 import (GENES, factory, limits, spec, make_hcase, make_system,
                           dense_neighbors, trusted_layout)
from virtualst.native_response_optimized_v001.source import HOnlySession, SourceSession, DirectoryAssay
from virtualst.native_response_optimized_v001.contracts import Ledger
from virtualst.image_context_measure_v002 import fit, load
from virtualst.image_context_measure_v002.model import ImageNativeMeasure

ARTIFACTS = None
OBS = {}
torch.set_num_threads(1)


def state(model): return {k: v.detach().clone() for k, v in model.state_dict().items()}
def flags(model): return {k: bool(v.requires_grad) for k, v in model.named_parameters()}
def modes(model): return {k: bool(v.training) for k, v in model.named_modules()}
def write(path, value): Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def reference_rows(model, scene, features):
    """Literal independent dense v002 equations, with ALL genes before slicing."""
    c = model.core
    z = F.silu(F.linear(features, c.encoder[0].weight, c.encoder[0].bias))
    context = dense_neighbors(scene.graph, len(features)) @ z
    if model.spec.mode == 'local': context = torch.zeros_like(z)
    h = torch.cat((z, context, z*context), 1)
    if model.spec.mode == 'direct':
        hidden = F.silu(F.linear(h, c.direct[0].weight, c.direct[0].bias))
        return F.softplus(F.linear(hidden, c.direct[2].weight, c.direct[2].bias))+1e-12
    amplitude = F.softplus(F.linear(h, c.amplitude.weight, c.amplitude.bias))+1e-12
    q = F.linear(h, c.modulation.weight, c.modulation.bias)
    logits = c.V[None].expand(len(features), -1, -1)
    if model.spec.mode != 'fixed':
        # No tanh. Per-program matrix multiplication is independent of einsum.
        d = c.D-c.D.mean(1, keepdim=True)
        logits = logits+torch.stack([(q*c.S[k]) @ d for k in range(model.spec.programs)], 1)
    return (amplitude[:, :, None]*torch.softmax(logits, -1)).sum(1)


def dense_loss(system, cases, feature_grads=None):
    denominators = {}
    for c in cases:
        denominators[c.patient_id] = denominators.get(c.patient_id, 0)+int(c.observed.sum())
    result = torch.zeros((), dtype=torch.float64)
    for c in cases:
        with c.scene.bank.lease([c.scene.case_id]):
            features = system.model.features(c.scene, system.limits.row_block)
            if feature_grads is not None:
                features.retain_grad(); feature_grads.append(features)
            mu = reference_rows(system.model, c.scene, features)
            pred = mu[c.observed]
            result = result+(pred-c.counts[c.observed]*pred.log()).sum()/denominators[c.patient_id]/len(denominators)
    return result


def final_chain(system, cases):
    records = []
    with torch.no_grad():
        for c in cases:
            with c.scene.bank.lease([c.scene.case_id]):
                f = system.model.features(c.scene, system.limits.row_block, detach_chunks=True)
                z = system.model.core.encoder(f)
                context = dense_neighbors(c.scene.graph, len(f)) @ z
                h = torch.cat((z, context, z*context), 1)
                q = system.model.core.modulation(h)
                d = system.model.core.D-system.model.core.D.mean(1, keepdim=True)
                logits = system.model.core.V[None]+torch.einsum('tr,kr,rg->tkg', q, system.model.core.S, d)
                records.append({'case_id': c.scene.case_id, 'query_features': f[0].tolist(),
                    'sender_features': f[1].tolist(), 'query_context': context[0].tolist(),
                    'query_q': q[0].tolist(), 'query_logits': logits[0].tolist(),
                    'query_profile': logits.softmax(-1)[0].tolist()})
    return {'cases': records, 'parameter_norms': {k: float(v.norm()) for k, v in state(system.model).items()},
            'note': 'Final saved predictor enables later saved-only diagnosis; no causal failure attribution.'}


class RepairTests(unittest.TestCase):
    def location(self, name):
        path = ARTIFACTS/name; path.mkdir(exist_ok=False); return path

    def test_01_changed_equations_and_initial_Jacobian(self):
        system, scenes, _, _, _ = make_system(self.location('equations'), programs=1, width=8, learning=True)
        d = system.model.core.D.detach()
        expected = torch.tensor([[1/math.sqrt(2), -1/math.sqrt(2), 0.],
                                 [1/math.sqrt(6), 1/math.sqrt(6), -2/math.sqrt(6)]], dtype=torch.float64)
        torch.testing.assert_close(d, expected, rtol=0, atol=2e-16)
        torch.testing.assert_close(system.model.core.S, torch.ones((1, 2), dtype=torch.float64), rtol=0, atol=0)
        torch.testing.assert_close(d.sum(1), torch.zeros(2, dtype=torch.float64), rtol=0, atol=2e-16)
        torch.testing.assert_close(d @ d.T, torch.eye(2, dtype=torch.float64), rtol=0, atol=5e-16)
        delta = torch.tensor([.7, -.2], dtype=torch.float64)
        torch.testing.assert_close((delta @ d).square().sum(), delta.square().sum(), rtol=0, atol=3e-16)
        # Same architecture, no extra backbone/source construction or fitting.
        excess = ImageNativeMeasure(dataclasses.replace(system.model.spec, rank=3), copy.deepcopy(system.model.tail))
        torch.testing.assert_close(excess.core.D[2], expected[0], rtol=0, atol=2e-16)
        self.assertFalse(torch.allclose(excess.core.D @ excess.core.D.T, torch.eye(3, dtype=torch.float64)))
        single = ImageNativeMeasure(dataclasses.replace(system.model.spec, genes=('solo',)), copy.deepcopy(system.model.tail))
        torch.testing.assert_close(single.core.D, torch.zeros((2, 1), dtype=torch.float64), rtol=0, atol=0)
        self.assertEqual(len(dict(system.model.named_buffers())), 0)
        errors = {}
        original_spec = system.model.spec
        for mode in ('dynamic', 'local', 'fixed', 'direct'):
            system.model.spec = dataclasses.replace(original_spec, mode=mode)
            for scene in scenes:
                with scene.bank.lease([scene.case_id]), torch.no_grad():
                    f = system.model.features(scene, 2, detach_chunks=True)
                    expected_mean = reference_rows(system.model, scene, f)
                    actual = torch.cat([system.model.rows(f, scene.graph, s, min(s+2, len(f))) for s in range(0, len(f), 2)])
                torch.testing.assert_close(actual, expected_mean, rtol=2e-14, atol=2e-14)
                errors[mode+':'+scene.case_id] = float((actual-expected_mean).abs().max())
                if mode == 'dynamic':
                    one = single.rows(f, scene.graph, 0, len(f))
                    amp = F.softplus(single.core.amplitude(torch.cat((single.core.encoder(f),
                        dense_neighbors(scene.graph, len(f)) @ single.core.encoder(f),
                        single.core.encoder(f)*(dense_neighbors(scene.graph, len(f)) @ single.core.encoder(f))), 1)))+1e-12
                    torch.testing.assert_close(one[:, 0], amp.sum(1), rtol=1e-14, atol=1e-14)
        system.model.spec = original_spec
        OBS['independent_equations'] = {'max_absolute_errors': errors, 'initial_r2_g3_isometry': True,
            'excess_rank_isometry_not_claimed': True, 'single_gene_composition_constant': True,
            'no_new_buffers': True, 'old_core_native_mean_not_used': True}

    # Focused gradient, rollback, RGB/public and preflight methods follow.
    def test_02_full_joint_gradient_replay_and_float32_FD(self):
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
        observed_grad_modes=[];real_forward=system.model.tail.forward
        def branch_sensitive(chunk):
            observed_grad_modes.append(torch.is_grad_enabled())
            value=real_forward(chunk)
            return value if torch.is_grad_enabled() else value+.025
        with patch.object(torch.optim.Adam,'step',checked_step),patch.object(system.model.tail,'forward',branch_sensitive):
            with scenes[0].bank.lease([scenes[0].case_id]),torch.no_grad():
                detached=system.model.features(scenes[0],2,detach_chunks=True)
            with scenes[0].bank.lease([scenes[0].case_id]):
                differentiable=system.model.features(scenes[0],2)
            self.assertFalse(detached.requires_grad);self.assertTrue(differentiable.requires_grad)
            torch.testing.assert_close(detached,differentiable.detach(),rtol=0,atol=0)
            del detached,differentiable
            receipt=fit(system,cases,steps=1,lr=.003)
        self.assertTrue(observed_grad_modes and all(observed_grad_modes))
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
        name='core.modulation.weight';p=named[name];gradient=dense[name]
        index=np.unravel_index(int(gradient.abs().argmax()),tuple(p.shape));value=float(p[index]);eps=1e-5
        with torch.no_grad():
            p[index]=value+eps;plus=float(dense_loss(system,cases))
            p[index]=value-eps;minus=float(dense_loss(system,cases));p[index]=value
        numeric=(plus-minus)/(2*eps);analytic=float(gradient[index])
        self.assertLess(abs(numeric-analytic),1e-8+1e-5*abs(analytic))
        OBS['joint_gradients']={'dense_loss':float(loss.detach()),'max_absolute_errors':errors,'sender_covector_L1':sender_norms,'float32_FD':fd,'selected_tail_updated':True,'prefix_unchanged':True,
            'linear_modulation_FD':{'analytic':analytic,'numeric':numeric,'epsilon':eps},
            'same_forward_grad_enabled_extraction_and_replay':True,'tail_replay_calls':len(observed_grad_modes)}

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
        mse=checkpoint['MSE']
        tail_updated=any(not torch.equal(before[k],v) for k,v in system.model.state_dict().items() if k.startswith('tail.'))
        write(directory/'terminal_chain.json',final_chain(system,cases))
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
        self.assertEqual(manifest['schema'],'virtualst.image_context_measure.bundle.v002')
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

        self.assertLess(final,initial-.2*max(1.,abs(initial)))
        self.assertGreater(float(predictions[0][0]/predictions[0][1]),1.5)
        self.assertGreater(float(predictions[1][1]/predictions[1][0]),1.5)
        self.assertLess(mse,9.)
        self.assertTrue(tail_updated)

    def test_05_preflight_source_shape_and_flags_before_factory(self):
        directory=self.location('preflight');system,scenes,_,_,_=make_system(directory)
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
        attempt('wrong_boolean_flag',lambda d,m:m['flags'].__setitem__('core.direct.0.weight',True))
        attempt('huge_spec',lambda d,m:m['spec'].__setitem__('width',10**9))
        sourcekeys=[key for key in ('source_sha256','source_pins','sources') if key in base]
        self.assertTrue(sourcekeys,'bundle must bind source architecture provenance')
        required={'__init__.py','native_response_v002/__init__.py','native_response_v002/operator.py','native_response_v002/solver.py'}
        self.assertTrue(required.issubset(base['source_pins']))
        imported={str(Path(m.__file__).resolve().relative_to(REPO/'src/virtualst')).replace('\\','/')
                  for n,m in sys.modules.items() if n.startswith('virtualst') and getattr(m,'__file__',None)}
        self.assertTrue(imported.issubset(base['source_pins']))
        attempt('missing_actual_import',lambda d,m:m['source_pins'].pop('native_response_v002/solver.py'))
        def sourcechange(destination,meta):
            value=meta[sourcekeys[0]]
            if isinstance(value,dict):
                key=next(iter(value))
                if isinstance(value[key],str):value[key]='0'*64
                else:value[key]['sha256']='0'*64
            else:value[0]['sha256']='0'*64
        attempt('bad_source',sourcechange)
        before=state(system.model);scene=scenes[0]
        candidate=next(path for path in scene.bank.directory.glob('*.npy') if '_local.npy' in path.name)
        data=bytearray(candidate.read_bytes());data[-1]^=1;candidate.write_bytes(data)
        with self.assertRaises((ValueError,RuntimeError)):system.predict(scene)
        for name,value in before.items():torch.testing.assert_close(system.model.state_dict()[name],value,rtol=0,atol=0)
        OBS['preflight']={'bad_shape_authenticated':True,'bad_flags':True,'huge_spec':True,'source_mismatch':True,'poison_factory_calls':len(counts),
            'all_actual_imports_bound':True,'missing_actual_import_rejected':True,'canonical_boolean_flag_rejected':True,
            'mutated_cached_source_prediction_rejected':True,'mutation_model_unchanged':True}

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
    suite=unittest.TestSuite(RepairTests(name) for name in args.methods) if args.methods else unittest.defaultTestLoader.loadTestsFromTestCase(RepairTests)
    started=time.monotonic();result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(suite)
    imported={n:str(m.__file__) for n,m in sys.modules.items() if n.startswith('virtualst') and getattr(m,'__file__',None)}
    report={'schema':'image_context_measure.repair_validation.v002','testsRun':result.testsRun,'successful':result.wasSuccessful(),'failures':len(result.failures),'errors':len(result.errors),'elapsed_seconds':time.monotonic()-started,'observations':OBS,'actual_project_imports':imported,'scope':'NEW invented RGB+production retained ImageEngine/RoleTail integration; no actual Kaiko/realpayload/GPU/server/efficacy','torch_version':torch.__version__,'failure_details':[(str(t),tb) for t,tb in result.failures+result.errors]}
    write(ARTIFACTS/'test_result.json',report)
    raise SystemExit(0 if result.wasSuccessful() else 1)

if __name__=='__main__':main()
