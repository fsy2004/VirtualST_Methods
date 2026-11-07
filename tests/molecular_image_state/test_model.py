import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import torch
from virtualst.molecular_image_state.model import Config,ImageCase,TrainingCase,Learner,Predictor,draw,kl

torch.set_num_threads(1)
def cases(optical=False):
    g=torch.Generator().manual_seed(11);result=[]
    for patient in ('A','B'):
        x=torch.randn(5,3,generator=g,dtype=torch.float64)
        y=torch.arange(10,dtype=torch.float64).reshape(5,2)%4
        mask=torch.ones_like(y,dtype=torch.bool);mask[1,1]=False;y[1,1]=float('nan')
        obs=torch.rand(5,2,3,generator=g,dtype=torch.float64) if optical else None
        result.append(TrainingCase(ImageCase(x,tuple(f'{patient}{i}' for i in range(5))),y,mask,patient,obs))
    return result

class ModelTests(unittest.TestCase):
    def test_joint_fit_reload_new_query_and_subset(self):
        cfg=Config(3,2,states=2,hidden=6,draws=3)
        model=Learner(cfg).double();before={k:v.clone() for k,v in model.state_dict().items()}
        predictor,history=model.fit(cases(),panel=('g1','g2'),steps=3)
        self.assertEqual(len(history),3)
        for module in ('deployment.state_encoder','posterior','prior','image_decoder'):
            self.assertTrue(any(not torch.equal(before[k],v) for k,v in model.state_dict().items() if k.startswith(module)),module)
        query=ImageCase(torch.tensor([[.1,.2,.3],[.9,.4,-.1]],dtype=torch.float64),('new1','new2'))
        expected=predictor.predict(query)
        self.assertTrue(torch.isfinite(expected).all());self.assertTrue((expected>0).all())
        torch.testing.assert_close(predictor.predict(query,indices=[1]),expected[[1]],rtol=0,atol=0)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt';predictor.save(path)
            payload=torch.load(path,weights_only=True)
            self.assertFalse(any(k.startswith(('prior','posterior','image_decoder')) for k in payload['state']))
            torch.testing.assert_close(Predictor.load(path).predict(query),expected,rtol=0,atol=0)
            code="import torch,json; from virtualst.molecular_image_state import Predictor,ImageCase; m=Predictor.load(r'%s'); q=ImageCase(torch.tensor([[.1,.2,.3],[.9,.4,-.1]],dtype=torch.float64),('new1','new2')); print(json.dumps(m.predict(q).tolist()))"%path
            out=subprocess.check_output([sys.executable,'-c',code],text=True,env=os.environ.copy())
            torch.testing.assert_close(torch.tensor(json.loads(out),dtype=torch.float64),expected,rtol=0,atol=0)

    def test_missing_values_do_not_change_objective_or_gradient(self):
        model=Learner(Config(3,2,hidden=6,states=2)).double();case=cases()[0]
        y=case.counts.clone();y[~case.mask]=1e9
        other=TrainingCase(case.image,y,case.mask,case.patient)
        losses=[];grads=[]
        for item in (case,other):
            model.zero_grad();loss,_=model.objective(item,torch.Generator().manual_seed(1));loss.backward()
            losses.append(loss.detach());grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None]))
        torch.testing.assert_close(losses[0],losses[1],rtol=0,atol=0)
        torch.testing.assert_close(grads[0],grads[1],rtol=0,atol=0)

    def test_optical_density_vertical_path_and_color_geometry(self):
        model=Learner(Config(3,2,states=2,hidden=6,observation='optical_density',pixels=2)).double()
        predictor,history=model.fit(cases(True),panel=('g1','g2'),steps=2)
        s=torch.randn(3,5,2,dtype=torch.float64,requires_grad=True);v=torch.randn(3,2,dtype=torch.float64,requires_grad=True)
        decoded=model.decode_image(s,v);self.assertEqual(tuple(decoded.shape),(3,5,2,3))
        self.assertTrue((decoded>0).all());decoded.square().mean().backward()
        self.assertGreater(float(s.grad.abs().sum()),0);self.assertGreater(float(v.grad.abs().sum()),0)
        self.assertTrue(torch.isfinite(predictor.predict(cases()[0].image)).all())

    def test_same_observation_generic_control(self):
        cfg=Config(3,2,states=2,hidden=6,observation='optical_generic',pixels=2)
        predictor,history=Learner(cfg).double().fit(cases(True),panel=('g1','g2'),steps=2)
        self.assertTrue(torch.isfinite(predictor.predict(cases()[0].image)).all())

    def test_patient_balanced_preprocessing(self):
        a,b=cases();a=TrainingCase(ImageCase(torch.zeros_like(a.image.features),a.image.ids),a.counts,a.mask,a.patient)
        b=TrainingCase(ImageCase(torch.ones_like(b.image.features)*10,b.image.ids),b.counts,b.mask,b.patient)
        model=Learner(Config(3,2)).double()
        predictor,_=model.fit([a,a,b],panel=('g1','g2'),steps=0)
        torch.testing.assert_close(predictor.model.center,torch.ones(3,dtype=torch.float64)*5)

    def test_gaussian_kl_matches_torch_distribution(self):
        q=(torch.tensor([.4,-.2],dtype=torch.float64),torch.tensor([.7,1.2],dtype=torch.float64))
        p=(torch.tensor([-.1,.3],dtype=torch.float64),torch.tensor([1.3,.8],dtype=torch.float64))
        expected=torch.distributions.kl_divergence(torch.distributions.Normal(*q),torch.distributions.Normal(*p)).sum()
        torch.testing.assert_close(kl(q,p),expected)

    def test_unbiased_native_mean_risk_gradient_by_exact_enumeration(self):
        # Independent two-point draws: enumerate all four pairs, no Monte Carlo tolerance.
        t=torch.tensor(.7,dtype=torch.float64,requires_grad=True);y=torch.tensor(2.)
        samples=[torch.nn.functional.softplus(t-1),torch.nn.functional.softplus(t+1)]
        pair=sum((a-y)*(b-y) for a in samples for b in samples)/4
        exact=(sum(samples)/2-y).square()
        torch.testing.assert_close(pair,exact)
        g1=torch.autograd.grad(pair,t,retain_graph=True)[0];g2=torch.autograd.grad(exact,t)[0]
        torch.testing.assert_close(g1,g2)

if __name__=='__main__':unittest.main()
