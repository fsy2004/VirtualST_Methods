import tempfile,unittest
from pathlib import Path
import numpy as np
from virtualst.molecular_image_state.tissue_measure import *

class MeasureTests(unittest.TestCase):
 def test_weighted_quantile_and_permutation(self):
  x=np.array([-2.,1.,4.]);w=np.array([.25,.5,.25]);p=np.array([.1,.3,.7,.9]);expected=np.array([-2.,1.,1.,4.]);np.testing.assert_array_equal(weighted_quantiles(x,w,p),expected)
  idx=np.array([2,0,1]);np.testing.assert_array_equal(weighted_quantiles(x[idx],w[idx],p),expected)
 def test_equal_means_distinct_tissue_distributions(self):
  tokens=np.zeros((2,2,3,1));tokens[0,:,1:,0]=[-1,1];tokens[1,:,1:,0]=[-2,2]
  bank=TokenBank(tokens,np.ones((2,2)),['A','B'],['a','b']);state=dict(token_mean=np.zeros((2,1)),token_scale=np.ones((2,1)),active=np.ones((2,1)),directions=np.ones((1,1)),probabilities=np.array([.25,.75]))
  mean=MeasureConfig(mode='mean',directions=1,quantiles=2);full=MeasureConfig(directions=1,quantiles=2)
  np.testing.assert_array_equal(encode(bank,0,state,mean),encode(bank,1,state,mean))
  self.assertGreater(np.linalg.norm(encode(bank,0,state,full)-encode(bank,1,state,full)),.1)
 def test_complete_native_fit_reload_and_mask(self):
  rng=np.random.default_rng(405);tokens=rng.normal(size=(8,2,5,3));weights=rng.uniform(.1,1,size=(8,4));bank=TokenBank(tokens,weights,['A']*3+['B']*3+['Q']*2,[str(i) for i in range(8)])
  y=np.abs(rng.normal(size=(6,2)));mask=np.ones_like(y,dtype=bool);mask[0,1]=False;y[0,1]=np.nan
  fields=[dict(rows=list(range(3)),y=y[:3],mask=mask[:3]),dict(rows=list(range(3,6)),y=y[3:],mask=mask[3:])]
  for mode in ['sliced','mean','moments']:
   pred,report=MeasureLearner(MeasureConfig(mode=mode,directions=4,quantiles=8)).fit(bank,fields,['g1','g2']);out=pred.predict(bank,[6,7]);self.assertTrue(np.isfinite(out).all());self.assertTrue((out>=0).all());self.assertLess(report['maximum_relative_residual'],1e-10)
   with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'m.npz';pred.save(p);np.testing.assert_array_equal(MeasurePredictor.load(p).predict(bank,[6,7]),out)
if __name__=='__main__':unittest.main()
