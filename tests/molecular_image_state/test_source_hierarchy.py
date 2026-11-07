import unittest,tempfile
from pathlib import Path
import numpy as np,torch
from virtualst.molecular_image_state.source_hierarchy import posterior_mean,HierarchyConfig,HierarchyLearner,HierarchyPredictor
from virtualst.molecular_image_state.model import ImageCase,TrainingCase

torch.set_num_threads(1)
class HierarchyTests(unittest.TestCase):
 def test_conjugate_limit_and_empty_exposure(self):
  total=np.array([[4.,0.],[7.,0.]]);n=np.array([[3.,0.],[5.,0.]]);grid=np.exp(np.linspace(-14,6,4096));logs=np.log([2.,3.,1e5])
  exact=(2+total.sum(0))/(3+n.sum(0));np.testing.assert_allclose(posterior_mean(total,n,logs,grid,False),exact)
  np.testing.assert_allclose(posterior_mean(total,n,logs,grid,True),exact,rtol=.001)
 def test_complete_hierarchy_and_native_mass(self):
  x=torch.tensor([[0.,1.],[1.,0.],[.5,1.]],dtype=torch.float64);y=torch.tensor([[0.,2.],[1.,3.],[2.,1.]],dtype=torch.float64)
  cases=[TrainingCase(ImageCase(x,('a','b','c')),y,torch.ones_like(y,dtype=torch.bool),'A'),TrainingCase(ImageCase(x+1,('d','e','f')),y*2,torch.ones_like(y,dtype=torch.bool),'B')]
  for hierarchy in [True,False]:
   pred,h=HierarchyLearner(HierarchyConfig(2,2,hierarchy=hierarchy,nodes=128)).fit(cases,panel=('g1','g2'),total_steps=20)
   q=ImageCase(x+.3,('q1','q2','q3'));out=pred.predict(q);np.testing.assert_allclose(out.numpy().mean(0),pred.state['mean'],rtol=1e-12)
   self.assertTrue(torch.isfinite(out).all());self.assertTrue((out>=0).all())
   with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'m.pt';pred.save(p);torch.testing.assert_close(HierarchyPredictor.load(p).predict(q),out,rtol=0,atol=0)
if __name__=='__main__':unittest.main()
