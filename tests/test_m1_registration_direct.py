import inspect,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from m1_registration_direct import DirectReports,report_features

def test_direct_input_contract_and_fit_only_scaler():
    rng=np.random.default_rng(31);x=rng.normal(size=(4,3,8,2));r=np.ones((4,3))/3
    a=np.zeros((4,2,8));a[:,0,:4]=-.25;a[:,0,4:]=.25;a[:,1,:]=np.linspace(-1,1,8)/8
    c=np.full((4,8),3);n=np.full((4,8),20)
    m=DirectReports(.1).fit(x,r,a,c,n);mu=m.mean.copy();scale=m.scale.copy()
    out=m.predict(x+12,r,a)
    assert out.shape==(4,2) and np.isfinite(out).all()
    assert np.array_equal(mu,m.mean) and np.array_equal(scale,m.scale)
    assert set(inspect.signature(m.predict).parameters)=={'features','prior','operators'}
    assert report_features(x,r,a).shape[:2]==(4,2)

def test_direct_rejects_invalid_count_and_operator_contracts():
    x=np.zeros((3,5,8,2));r=np.full((3,5),.2);a=np.zeros((3,2,8));c=np.ones((3,8));n=np.full((3,8),20.)
    for value in (np.nan,.5,-1,21):
        bad=c.copy();bad[0,0]=value
        try:DirectReports(.1).fit(x,r,a,bad,n)
        except ValueError:pass
        else:raise AssertionError('invalid count admitted')
    bad=a.copy();bad[0,0,0]=np.nan
    try:report_features(x,r,bad)
    except ValueError:pass
    else:raise AssertionError('invalid operator admitted')
