import tempfile,unittest
from pathlib import Path
import torch
from virtualst.molecular_image_state.model import ImageCase,TrainingCase
from virtualst.molecular_image_state.anchored_program import factorize,ProgramConfig,ProgramLearner,ProgramPredictor

torch.set_num_threads(1)
class AnchoredTests(unittest.TestCase):
 def test_weighted_masked_dictionary_descent_and_scale(self):
  y=torch.tensor([[1.,float('nan'),0.],[2.,3.,1.],[0.,2.,4.]],dtype=torch.float64);mask=torch.isfinite(y);w=torch.tensor([.1,.2,.3],dtype=y.dtype)
  a,b,h=factorize(y,mask,w,2,20,405)
  self.assertTrue(all(v<=u+1e-10 for u,v in zip(h,h[1:])))
  torch.testing.assert_close(a.mean(0),torch.ones(2,dtype=y.dtype))
  alt=y.clone();alt[~mask]=1e9;aa,bb,hh=factorize(alt,mask,w,2,20,405)
  torch.testing.assert_close(a@b,aa@bb,rtol=0,atol=0)
 def test_complete_anchored_and_direct_paths(self):
  x=torch.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]],dtype=torch.float64);y=torch.tensor([[1.,0.],[3.,1.],[0.,2.],[2.,3.]],dtype=torch.float64)
  cases=[TrainingCase(ImageCase(x[:2],('a','b')),y[:2],torch.ones(2,2,dtype=torch.bool),'A'),TrainingCase(ImageCase(x[2:],('c','d')),y[2:],torch.ones(2,2,dtype=torch.bool),'B')]
  for mode in ['anchored','direct']:
   pred,history=ProgramLearner(ProgramConfig(2,2,rank=2,hidden=4,mode=mode)).fit(cases,panel=('g1','g2'),total_steps=10)
   image=ImageCase(x,('a','b','c','d'));value=pred.predict(image)
   self.assertTrue(torch.isfinite(value).all());self.assertTrue((value>=0).all())
   with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'predictor.pt';pred.save(p);torch.testing.assert_close(ProgramPredictor.load(p).predict(image),value,rtol=0,atol=0)
if __name__=='__main__':unittest.main()
