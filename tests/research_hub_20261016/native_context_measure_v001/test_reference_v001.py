"""Independent constructed evidence for the NEW dense context measure only.

Run only through the dedicated bounded runner after root release. No real data,
encoder weights, CUDA, old model packages, or old tests are used.
"""
import argparse
import copy
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

USER_SITE = Path('C:/Users/fsy/AppData/Roaming/Python/Python312/site-packages')
REPO = Path(__file__).resolve().parents[3]
sys.path.append(str(USER_SITE))
sys.path.insert(0, str(REPO / 'src'))
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from virtualst.native_context_measure_v001 import (
    MeasureSpec, HOnlyCase, TrainingCase, MolecularMeasure, marginal_loss,
    allocation_loss, FitConfig, fit, save, load,
)

ARTIFACTS = None
OBSERVATIONS = {}


def spec(mode='dynamic', programs=2, genes=('g0','g1','g2'), feature_dim=2):
    return MeasureSpec(feature_dim, genes, programs=programs, rank=1,
                       width=8, mode=mode, seed=731, assay_id='constructed',
                       feature_provenance='independent known-law fixtures',
                       area_unit='declared constructed unit')


def hcase(s, features=None, overlap=None, neighbors=None, suffix=''):
    x = torch.tensor([[.3,-.7],[1.1,.2],[-.8,.9]], dtype=torch.float64) if features is None else torch.as_tensor(features,dtype=torch.float64)
    t=len(x)
    a = torch.tensor([[1.,.2,0.],[0.,.5,1.]],dtype=torch.float64) if overlap is None else torch.as_tensor(overlap,dtype=torch.float64)
    w = torch.tensor([[0.,1.,0.],[.2,0.,.8],[1.,0.,0.]],dtype=torch.float64) if neighbors is None else torch.as_tensor(neighbors,dtype=torch.float64)
    return HOnlyCase(x,a,w,tuple('support'+str(i)+suffix for i in range(len(a))),s.assay_id,s.feature_provenance,s.area_unit)


def traincase(s, patient='P0'):
    im=hcase(s)
    y=torch.tensor([[2.,0.,float('nan')],[1.,3.,4.]],dtype=torch.float64)
    mask=torch.tensor([[True,True,False],[True,True,True]])
    return TrainingCase(im,y,mask,patient)


def grads(model, loss):
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    values=torch.autograd.grad(loss,[p for _,p in named],allow_unused=True)
    return {n:torch.zeros_like(p) if g is None else g for (n,p),g in zip(named,values)}


class ReferenceTests(unittest.TestCase):
    def test_01_independent_forward_mass_and_fixed_reduction(self):
        s=spec();m=MolecularMeasure(s);im=hcase(s);co=m.components(im)
        # Scalar loop reconstructs the biological operation independently.
        expected=torch.zeros((3,3),dtype=torch.float64)
        for t in range(3):
            for k in range(2):
                logits=[]
                for g in range(3):
                    centered=m.D[0,g]-m.D[0].mean()
                    logits.append(m.V[k,g]+co['q'][t,0]*m.S[k,0]*centered)
                denom=sum(torch.exp(v) for v in logits)
                for g in range(3):expected[t,g]+=co['a'][t,k]*torch.exp(logits[g])/denom
        torch.testing.assert_close(co['field'],expected,rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(co['field'].sum(1),co['a'].sum(1),rtol=1e-12,atol=1e-12)
        with torch.no_grad():m.S.zero_()
        fixed=MolecularMeasure(dataclasses.replace(s,mode='fixed'));fixed.load_state_dict(m.state_dict())
        torch.testing.assert_close(m.native_mean(im),fixed.native_mean(im),rtol=0,atol=0)

    def test_02_full_scene_subset_and_support_additivity(self):
        s=spec();m=MolecularMeasure(s);im=hcase(s)
        full=m.native_mean(im)
        got=m.native_mean(im,support_indices=[1,0],gene_indices=[2,0])
        torch.testing.assert_close(got,full[[1,0]][:,[2,0]],rtol=0,atol=0)
        union=dataclasses.replace(im,overlap=im.overlap.sum(0,keepdim=True),support_ids=('union',))
        torch.testing.assert_close(m.native_mean(union)[0],full.sum(0),rtol=1e-12,atol=1e-12)
        # Changing requested supports cannot remove neighbors from the field.
        torch.testing.assert_close(m.field_mean(union),m.field_mean(im),rtol=0,atol=0)

    def test_05_context_and_feature_gradient_is_not_only_abundance(self):
        s=spec();m=MolecularMeasure(s);im=hcase(s)
        alt=dataclasses.replace(im,neighbors=torch.eye(3,dtype=torch.float64))
        b=m.components(im)['B'];b_alt=m.components(alt)['B']
        delta=float((b-b_alt).abs().max().detach());self.assertGreater(delta,1e-9)
        features=im.features.detach().clone().requires_grad_(True)
        moving=dataclasses.replace(im,features=features);prediction=m.native_mean(moving)
        derivative=torch.autograd.grad(prediction[0,0],features)[0]
        self.assertGreater(float(derivative.abs().sum()),1e-9)
        OBSERVATIONS['dynamic_context']={'profile_max_change':delta,'input_gradient_l1':float(derivative.abs().sum())}

    def test_07_auxiliary_finite_fit_acceptance_and_native_descent(self):
        s=spec();cases=[traincase(s)];initial=float(marginal_loss(MolecularMeasure(s),cases,.01).detach())
        model,ledger=fit(cases,s,FitConfig(steps=12,learning_rate=.2,optimizer='auxiliary',penalty=.01))
        self.assertEqual(ledger['attempted'],12);self.assertEqual(ledger['backward_calls'],12)
        self.assertEqual(ledger['accepted']+ledger['rejected'],12);self.assertGreater(ledger['accepted'],0)
        prior=initial
        for row in ledger['history']:
            if row['accepted']:self.assertLessEqual(row['proposal_objective_after'],row['proposal_objective_before']+1e-12)
            self.assertLessEqual(row['native_objective'],prior+1e-10);prior=row['native_objective']
        self.assertLess(prior,initial)
        OBSERVATIONS['auxiliary_fit']={'initial_native':initial,'ledger':ledger}

    def test_08_known_law_finite_learning_with_strong_controls(self):
        # The independent law has identical local query appearance and panel mass.
        # Only the lawful neighboring feature changes gene ratios.
        results={};cases_by_mode={}
        for mode,k in [('dynamic',1),('fixed',1),('local',1),('fixed',2),('direct',1)]:
            s=spec(mode,k,genes=('g0','g1'),feature_dim=1)
            cases=[]
            for sign,counts in [(-1.,[16.,4.]),(1.,[4.,16.])]:
                im=hcase(s,features=[[0.],[sign]],overlap=[[1.,0.]],neighbors=[[0.,1.],[1.,0.]],suffix=str(sign))
                cases.append(TrainingCase(im,torch.tensor([counts],dtype=torch.float64),torch.ones((1,2),dtype=torch.bool),'P'+str(sign)))
            model,ledger=fit(cases,s,FitConfig(steps=300,learning_rate=.04,optimizer='adam'))
            error=sum(float((model.native_mean(c.image).detach()-c.counts).square().mean()) for c in cases)/2
            label=mode+'_K'+str(k);results[label]={'MSE':error,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'ledger':ledger}
            self.assertEqual(ledger['attempted'],300);self.assertEqual(ledger['backward_calls'],300)
            self.assertEqual(ledger['accepted']+ledger['rejected'],300)
        OBSERVATIONS['known_law_learning']={'law':'querylocal0; neighbor+-1; countmeans[16,4]/[4,16]; total20','equal_steps_are_not_optima':True,'fits':results}
        self.assertLess(results['dynamic_K1']['MSE'],1.)
        self.assertLess(results['direct_K1']['MSE'],1.)
        self.assertLess(results['fixed_K2']['MSE'],1.)
        self.assertGreater(results['fixed_K1']['MSE'],20.)
        self.assertGreater(results['local_K1']['MSE'],20.)

    def test_09_public_fit_reload_newH_and_targets_absent(self):
        s=spec();cases=[traincase(s)];model,ledger=fit(cases,s,FitConfig(steps=10,learning_rate=.02))
        new=hcase(s,features=[[.1,.4],[-.9,.7],[.8,-.1]],overlap=[[.1,.8,.3],[.5,0.,.2]],suffix='NEW')
        expected=model.native_mean(new).detach()
        with tempfile.TemporaryDirectory(dir=ARTIFACTS,prefix='public-') as tmp:
            path=Path(tmp)/'predictor';save(model,path);restored=load(path)
            torch.testing.assert_close(restored.native_mean(new),expected,rtol=0,atol=0)
            torch.testing.assert_close(restored.native_mean(new,[1],[2,0]),expected[[1]][:,[2,0]],rtol=0,atol=0)
            metadata=json.loads((path/'predictor.json').read_text())
            self.assertNotIn('counts',metadata);self.assertNotIn('observed',metadata);self.assertNotIn('patient_id',metadata)
            self.assertTrue(all(v.dtype==torch.float64 and v.device.type=='cpu' for v in restored.state_dict().values()))
            OBSERVATIONS['public_fit_reload']={'ledger':ledger,'newH_prediction':expected.tolist(),'subset_bitwise_equal':True}
            before_bad={name:value.detach().clone() for name,value in restored.state_dict().items()}
            # Refusal is required; the contract does not prescribe an exception.
            try:
                restored.native_mean(cases[0])
            except TypeError:
                pass
            except AttributeError as error:
                self.assertEqual(str(error), "'TrainingCase' object has no attribute 'overlap'")
            else:
                self.fail('TrainingCase was accepted for H-only prediction')
            for name,value in restored.state_dict().items():
                torch.testing.assert_close(value,before_bad[name],rtol=0,atol=0)
            torch.testing.assert_close(restored.native_mean(new),expected,rtol=0,atol=0)
            OBSERVATIONS['public_fit_reload']['bad_input_state_and_prediction_unchanged']=True

    def test_10_persistence_rejects_state_and_source_tampering(self):
        s=spec();model=MolecularMeasure(s)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS,prefix='tamper-') as tmp:
            path=Path(tmp)/'predictor';save(model,path);meta=path/'predictor.json';raw=meta.read_text();manifest=json.loads(raw)
            key=next(iter(manifest['source_sha256']));manifest['source_sha256'][key]='0'*64
            meta.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):load(path)
            meta.write_text(raw);statefile=path/json.loads(raw)['state'][0]['file'];payload=bytearray(statefile.read_bytes());payload[-1]^=1;statefile.write_bytes(payload)
            with self.assertRaises(ValueError):load(path)

    def test_11_manifest_dimensions_admitted_before_model_allocation(self):
        # A small malformed manifest must fail before constructing huge tensors.
        from unittest.mock import patch
        import virtualst.native_context_measure_v001.persistence as persistence
        s=spec();model=MolecularMeasure(s)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS,prefix='shape-') as tmp:
            path=Path(tmp)/'predictor';save(model,path);meta=path/'predictor.json';manifest=json.loads(meta.read_text());manifest['spec']['width']=10**9;meta.write_text(json.dumps(manifest))
            with patch.object(persistence,'MolecularMeasure',side_effect=AssertionError('allocated before admission')):
                with self.assertRaises((ValueError,MemoryError)):persistence.load(path,max_bytes=1024*1024)

    def test_12_regime_mask_and_geometry_rejections(self):
        s=spec();m=MolecularMeasure(s);im=hcase(s)
        for bad in [dataclasses.replace(im,assay_id='unknown'),dataclasses.replace(im,overlap=torch.zeros_like(im.overlap)),dataclasses.replace(im,neighbors=torch.zeros_like(im.neighbors)),dataclasses.replace(im,support_ids=('same','same'))]:
            with self.assertRaises(ValueError):m.native_mean(bad)
        c=traincase(s)
        with self.assertRaises(ValueError):marginal_loss(m,[dataclasses.replace(c,counts=torch.full_like(c.counts,float('nan')))])
        with self.assertRaises(ValueError):marginal_loss(m,[dataclasses.replace(c,observed=torch.zeros_like(c.observed))])


class RecordingResult(unittest.TextTestResult):
    def startTest(self,test):
        self.started=time.monotonic();super().startTest(test)
    def stopTest(self,test):
        OBSERVATIONS.setdefault('test_elapsed_seconds',{})[test.id()]=time.monotonic()-self.started
        super().stopTest(test)


def main():
    global ARTIFACTS
    parser=argparse.ArgumentParser();parser.add_argument('--artifact-dir',required=True);parser.add_argument('--methods',nargs='*');args=parser.parse_args()
    ARTIFACTS=Path(args.artifact_dir);ARTIFACTS.mkdir(exist_ok=True)
    loader=unittest.TestLoader()
    suite=unittest.TestSuite(ReferenceTests(name) for name in args.methods) if args.methods else loader.loadTestsFromTestCase(ReferenceTests)
    math_module=None
    if not args.methods and (Path(__file__).parent/'test_gradient_contracts.py').exists():
        import importlib
        math_module=importlib.import_module('test_gradient_contracts')
        suite.addTests(loader.loadTestsFromModule(math_module))
    started=time.monotonic();result=unittest.TextTestRunner(verbosity=2,resultclass=RecordingResult).run(suite)
    if math_module is not None:OBSERVATIONS['independent_math_agent']=getattr(math_module,'OBSERVATIONS',{})
    OBSERVATIONS['actual_project_imports']={name:str(module.__file__) for name,module in sys.modules.items() if name.startswith('virtualst') and getattr(module,'__file__',None)}
    report={'schema':'context_measure.constructed_validation.v001','testsRun':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'successful':result.wasSuccessful(),'elapsed_seconds':time.monotonic()-started,'observations':OBSERVATIONS,'scope':'Invented law/dense CPU reference only; no scientific efficacy/physicalresolution/clinical claim','torch_version':torch.__version__,'numpy_version':np.__version__,'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'torch_num_threads':torch.get_num_threads(),'failure_details':[(str(t),tb) for t,tb in result.failures+result.errors]}
    (ARTIFACTS/'test_result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
