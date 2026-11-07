import unittest
import numpy as np,torch
from virtualst.molecular_image_state.amount_composition import AmountConfig,loss_and_parts,means_from_parameters
from virtualst.molecular_image_state.amount_fisher import Geometry,cg_step
class FisherTests(unittest.TestCase):
 def test_original_objective_gradient_jacobian_and_curvature(self):
  rng=np.random.default_rng(405);x=np.column_stack((np.ones(5),rng.normal(size=(5,2))));y=np.abs(rng.normal(size=(5,3)));w=np.ones_like(y)/15;w[1,2]=0;y[1,2]=np.nan;base=np.array([.5,2.,1.])
  for mode in ['joint','constant_amount','independent']:
   cfg=AmountConfig(mode=mode);n=3*(4 if mode=='joint' else 3);p=rng.normal(scale=.2,size=n);v=rng.normal(size=n);geo=Geometry(p,x,y,w,base,cfg)
   pt=torch.tensor(p,dtype=torch.float64,requires_grad=True);xt=torch.from_numpy(x);bt=torch.from_numpy(base);loss,_=loss_and_parts(pt,xt,torch.from_numpy(y),torch.from_numpy(w),bt,cfg);gradient=torch.autograd.grad(loss,pt)[0].numpy()
   np.testing.assert_allclose(geo.value,float(loss.detach()),rtol=1e-12);np.testing.assert_allclose(geo.gradient,gradient,rtol=1e-10,atol=1e-12)
   jac=torch.autograd.functional.jacobian(lambda t:means_from_parameters(t,xt,bt,mode).log(),pt).detach().numpy().reshape(-1,n)
   np.testing.assert_allclose(geo.jvp(v).ravel(),jac@v,rtol=1e-10,atol=1e-12)
   expected=jac.T@(geo.h.ravel()*(jac@v))+geo.reg*v;np.testing.assert_allclose(geo.product(v),expected,rtol=1e-10,atol=1e-12)
   np.testing.assert_allclose(geo.diagonal(),(jac*jac).T@geo.h.ravel()+geo.reg,rtol=1e-10,atol=1e-12)
   direction,record=cg_step(geo,.1);self.assertLess(geo.gradient@direction,0);self.assertLess(record['relative_residual'],.01)
 def test_complete_solver_path(self):
  from virtualst.molecular_image_state.tissue_measure import TokenBank
  from virtualst.molecular_image_state.amount_fisher import AmountFisherLearner
  from virtualst.molecular_image_state.amount_composition import AmountPredictor
  import tempfile
  from pathlib import Path
  rng=np.random.default_rng(405);bank=TokenBank(rng.normal(size=(8,2,5,3)),np.ones((8,4)),['A']*3+['B']*3+['Q']*2,[str(i) for i in range(8)]);y=np.abs(rng.normal(size=(6,3)));m=np.ones_like(y,dtype=bool)
  fields=[dict(rows=list(range(3)),y=y[:3],mask=m[:3]),dict(rows=list(range(3,6)),y=y[3:],mask=m[3:])]
  for mode in ['joint','constant_amount','independent']:
   pred,report=AmountFisherLearner(AmountConfig(mode=mode,rank=3,max_steps=30)).fit(bank,fields,['g1','g2','g3'])
   self.assertLessEqual(report['last_objective'],report['first_objective']);self.assertLess(report['original_objective_discrepancy'],1e-8)
   trace=[row['objective'] for row in report['trace']];self.assertTrue(all(b<=a for a,b in zip(trace,trace[1:])))
   with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'m.npz';pred.save(p);np.testing.assert_array_equal(AmountPredictor.load(p).predict(bank,[6,7]),pred.predict(bank,[6,7]))
if __name__=='__main__':unittest.main()
