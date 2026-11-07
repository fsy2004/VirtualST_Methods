import unittest,tempfile,math
from pathlib import Path
import numpy as np,torch
from virtualst.molecular_image_state.tissue_measure import TokenBank
from virtualst.molecular_image_state.amount_composition import *

torch.set_num_threads(1)
class AmountTests(unittest.TestCase):
 def test_poisson_multinomial_identity(self):
  y=torch.tensor([2.,0.,3.],dtype=torch.float64);mu=torch.tensor([1.2,.8,4.],dtype=torch.float64);T=y.sum();tau=mu.sum();pi=mu/tau
  direct=(mu-y*mu.log()+torch.lgamma(y+1)).sum()
  total=tau-T*tau.log()+torch.lgamma(T+1)
  composition=-torch.lgamma(T+1)+torch.lgamma(y+1).sum()-(y*pi.log()).sum()
  torch.testing.assert_close(direct,total+composition)
 def test_masked_gradient_and_total_parameterization(self):
  rng=np.random.default_rng(5);x=torch.tensor(np.column_stack((np.ones(4),rng.normal(size=(4,2)))),dtype=torch.float64);base=torch.tensor([1.,2.,.5],dtype=torch.float64);y=torch.ones(4,3,dtype=torch.float64);w=torch.ones_like(y)/12;w[0,1]=0;y[0,1]=float('nan')
  for mode in ['joint','constant_amount','independent']:
   cfg=AmountConfig(mode=mode);d=x.shape[1];n=d*(len(base)+1) if mode=='joint' else d*len(base);p=torch.tensor(rng.normal(scale=.1,size=n),dtype=torch.float64,requires_grad=True);direction=torch.tensor(rng.normal(size=n),dtype=torch.float64)
   loss,_=loss_and_parts(p,x,y,w,base,cfg);grad=torch.autograd.grad(loss,p)[0];eps=1e-6
   plus=loss_and_parts(p.detach()+eps*direction,x,y,w,base,cfg)[0];minus=loss_and_parts(p.detach()-eps*direction,x,y,w,base,cfg)[0]
   self.assertAlmostEqual(float(grad@direction),float((plus-minus)/(2*eps)),places=6)
   if mode=='joint':torch.testing.assert_close(means_from_parameters(p,x,base,mode).sum(-1),base.sum()*torch.nn.functional.softplus(x@p[:d]))
 def test_complete_all_modes_and_saved_query(self):
  rng=np.random.default_rng(405);bank=TokenBank(rng.normal(size=(8,2,5,3)),np.ones((8,4)),['A']*3+['B']*3+['Q']*2,[str(i) for i in range(8)]);y=np.abs(rng.normal(size=(6,3)));m=np.ones_like(y,dtype=bool);m[0,1]=False;y[0,1]=np.nan
  fields=[dict(rows=list(range(3)),y=y[:3],mask=m[:3]),dict(rows=list(range(3,6)),y=y[3:],mask=m[3:])]
  for mode in ['joint','constant_amount','independent']:
   pred,report=AmountLearner(AmountConfig(mode=mode,rank=3,max_steps=20)).fit(bank,fields,['g1','g2','g3']);out=pred.predict(bank,[6,7]);self.assertTrue(np.isfinite(out).all());self.assertTrue((out>=0).all());self.assertLessEqual(report['last_objective'],report['first_objective'])
   with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'m.npz';pred.save(p);np.testing.assert_array_equal(AmountPredictor.load(p).predict(bank,[6,7]),out)
if __name__=='__main__':unittest.main()
