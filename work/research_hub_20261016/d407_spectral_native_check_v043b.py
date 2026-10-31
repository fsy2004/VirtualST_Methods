"""Small invented analytic/integrated checks for the NEW spectral learner.

No real arrays, assay metadata or fitting packets are read. The outer process
bounds the entire worker at 60 seconds; every source revision keeps its receipt.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_name] = '1'
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODEL = HERE / 'd407_spectral_native_v043b.py'
RECEIPT = HERE / 'd407_spectral_native_check_v043b.json'
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p,value):
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def close(actual,expected,tol=1e-9):
    import numpy as np
    if not np.allclose(actual,expected,rtol=tol,atol=tol):
        raise AssertionError(dict(max_error=float(np.max(np.abs(np.asarray(actual)-expected))),tolerance=tol))


def fresh_query(directory):
    import numpy as np
    from work.research_hub_20261016 import d407_spectral_native_v043b as M
    def forbidden(*a,**kw): raise AssertionError('saved-only fresh query attempted fit')
    M.fit=M.fit_once=forbidden
    with np.load(directory/'state.npz',allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    meta=json.loads((directory/'meta.json').read_text())
    with np.load(directory/'query.npz',allow_pickle=False) as z:
        h=dict(case='invented_QUERY',ids=tuple(z['ids'].tolist()),x=z['x'],raw_x=z['raw_x'],positions=z['positions'])
    p=M.predict(dict(arrays=arrays,meta=meta),h,{})
    np.save(directory/'fresh_prediction.npy',p)


def perform(directory):
    import numpy as np
    from work.research_hub_20261016 import d407_spectral_native_v043b as M
    checks=[]; metrics={}
    # Direct prox behavior and two exact strictly convex nonzero-penalty examples.
    a=np.array([[2.,-1.],[.5,3.]])
    assert np.array_equal(M._svt(a,0),a)
    d=[np.eye(2)]; target=np.diag([3.,1.]); weight=np.full((2,2),2.)
    cfg=dict(mode='joint',solver_seconds=2.,max_iterations=10000,gap_relative=1e-12)
    coeff,report=M._solve(d,target,weight,cfg,.5,[.4])
    optimum=np.diag([(6.-.4)/2.5,(2.-.4)/2.5])
    def obj(v):
        return .5*float((weight*(v-target)**2).sum())+.25*float((v*v).sum())+.4*float(np.linalg.svd(v,compute_uv=False).sum())
    diff=obj(coeff[0])-obj(optimum)
    assert report['status']=='QUALIFIED' and diff<=report['gap_bound']+1e-12 and diff>=-1e-12
    close(coeff[0],optimum,1e-10)
    metrics['nonzero_joint_exact_svt']=dict(objective_excess=diff,gap_bound=report['gap_bound'])
    cfg['mode']='separate'
    coeff,report=M._solve([np.eye(2)[:,:1],np.eye(2)[:,1:]],target,weight,cfg,.5,[.4,.2])
    optimum=np.diag([(6.-.4)/2.5,(2.-.2)/2.5])
    close(np.concatenate(coeff,0),optimum,1e-10)
    assert report['status']=='QUALIFIED'
    checks.append('zero-threshold identity and nonzero separate/joint SVT analytic optimum')

    # Unequal invented patient sizes, feature scales, masked cells, and real zeros.
    def field(case,raw,y,mask):
        raw=np.asarray(raw,dtype=float);n=len(raw)
        rel=np.column_stack((np.linspace(-1,1,n),np.zeros(n)))
        x=np.column_stack((999.+raw*17.,rel)) # poison packet-standardized block
        return dict(case=case,source='invented_'+case,ids=tuple(case+'_'+str(i) for i in range(n)),
                    x=x,raw_x=raw,positions=np.column_stack((np.arange(n),np.zeros(n))),
                    y=np.asarray(y,dtype=float),mask=np.asarray(mask,dtype=bool))
    fields=[field('invented_A',[[0.,2.],[1.,4.],[3.,1.]],[[0,2],[1,np.nan],[3,0]],[[1,1],[1,0],[1,1]]),
            field('invented_B',[[10.,3.],[12.,5.],[13.,4.],[16.,8.]],[[2,0],[0,4],[6,2],[3,np.nan]],[[1,1],[1,1],[1,1],[1,0]])]
    h=field('invented_QUERY',[[4.,2.],[7.,5.],[9.,3.]],[[0,0],[0,0],[0,0]],np.ones((3,2),bool))
    h={k:v for k,v in h.items() if k not in ('y','mask')}
    h.pop('source')
    expected_mean=sum(f['raw_x'].mean(0) for f in fields)/2
    expected_scale=np.sqrt(np.maximum(sum((f['raw_x']**2).mean(0) for f in fields)/2-expected_mean**2,1e-10))
    normalized,mean,scale=M._normalize(fields)
    close(mean,expected_mean);close(scale,expected_scale)
    assert not np.allclose(mean,np.concatenate([f['raw_x'] for f in fields]).mean(0))
    for f,n in zip(fields,normalized):
        close(n['x'][:,:2],(f['raw_x']-mean)/scale)
        assert np.array_equal(n['x'][:,-2:],f['x'][:,-2:])
    checks.append('raw_x controls patient-balanced normalization and relativeXY unchanged')

    # lambda=0 full-space independent weighted ridge; baseline remains fixed.
    cfg=dict(mode='separate',neighbors=2,epsilon_relative=.3,gap_relative=1e-12,max_iterations=20000,solver_seconds=3.,fraction=0.)
    state,report=M.fit_once(fields,cfg)
    assert report['status']=='QUALIFIED',report
    scales=M._scales(normalized,cfg)
    parts=[M.bands({k:v for k,v in f.items() if k not in ('y','mask')},cfg,scales) for f in normalized]
    zs=[np.concatenate([p[j] for p in parts]) for j in range(2)]
    design=np.concatenate(zs,1)
    weights=np.concatenate([f['mask'].astype(float)/(len(fields)*int(f['mask'].sum())) for f in fields])
    y=np.concatenate([np.where(f['mask'],f['y'],0) for f in fields])
    baseline=(weights*y).sum(0)/weights.sum(0)
    close(state['arrays']['baseline'],baseline)
    eps=report['epsilon']; target=y-baseline
    exact=np.zeros((design.shape[1],y.shape[1]))
    for g in range(y.shape[1]):
        exact[:,g]=np.linalg.solve(design.T@(weights[:,g,None]*design)+eps*np.eye(design.shape[1]),design.T@(weights[:,g]*target[:,g]))
    actual=np.concatenate([state['arrays']['coef_0'],state['arrays']['coef_1']],0)
    def ridge_objective(v): return .5*float((weights*(design@v-target)**2).sum())+.5*eps*float((v*v).sum())
    excess=ridge_objective(actual)-ridge_objective(exact)
    assert excess>=-1e-11 and excess<=report['gap_bound']+1e-11,(excess,report)
    close(actual,exact,2e-5)
    full_query=dict(h);full_query['x']=np.column_stack(((h['raw_x']-mean)/scale,h['x'][:,-2:]))
    views=M.bands(full_query,state['meta'],state['meta']['scales'])
    expected=np.maximum(baseline+np.concatenate(views,1)@exact,0.)
    close(M.predict(state,h,{}),expected,2e-5)
    metrics['lambda_zero_fullspace']=dict(objective_excess=excess,gap_bound=report['gap_bound'],max_coef_error=float(np.max(np.abs(actual-exact))),baseline=baseline.tolist(),observed=int(np.concatenate([f['mask'] for f in fields]).sum()),measured_zeros=int(sum((f['y'][f['mask']]==0).sum() for f in fields)))
    checks.append('lambda-zero compressed solution vs independent full-space masked ridge optimum and saved predictor')
    # Mask poison invariance: huge unobserved values never enter the fit.
    changed=[]
    for f in fields:
        g=dict(f);g['y']=f['y'].copy();g['y'][~f['mask']]=987654321.;changed.append(g)
    other,other_report=M.fit_once(changed,cfg)
    for k in state['arrays']:close(other['arrays'][k],state['arrays'][k],1e-11)
    close(M.predict(other,h,{}),M.predict(state,h,{}),1e-11)
    checks.append('mask excludes unobserved numeric poison and measured zeros retained')

    # Public fit paths; spy the actual normalized state returned at each inner/final call.
    original=M.fit_once;fits=[]
    def spy(fs,config):
        ss,rr=original(fs,config)
        expected=sum(f['raw_x'].mean(0) for f in fs)/len(fs)
        second=sum((f['raw_x']**2).mean(0) for f in fs)/len(fs)
        close(ss['arrays']['normalizer_mean'],expected,1e-12)
        close(ss['arrays']['normalizer_scale'],np.sqrt(np.maximum(second-expected**2,1e-10)),1e-12)
        fits.append(dict(cases=[f['case'] for f in fs],mean=expected.tolist(),status=rr['status']))
        return ss,rr
    M.fit_once=spy
    mode_results={}
    for mode in ('separate','joint','ridge','kernel','low'):
        cfg=dict(mode=mode,neighbors=2,epsilon_relative=.3,gap_relative=1e-8,max_iterations=12000,solver_seconds=3.,fractions=[[.1,.2],[.3,.1]] if mode=='ridge' else [.1,.3])
        begin=len(fits)
        state,report=M.fit(fields,cfg)
        assert report['status']=='QUALIFIED',(mode,report)
        assert len(fits)-begin==5
        assert [r['cases'] for r in fits[begin:]]==[['invented_B'],['invented_A'],['invented_B'],['invented_A'],['invented_A','invented_B']]
        assert len(report['inner_selection'])==2
        risks=[r['risk'] for r in report['inner_selection']]
        assert report['selected_fraction']==report['inner_selection'][int(np.argmin(risks))]['fraction']
        pred=M.predict(state,h,{})
        assert pred.shape==(3,2) and np.isfinite(pred).all() and (pred>=0).all()
        for key in ('y','mask'):
            bad=dict(h);bad[key]=np.zeros((3,2))
            try:M.predict(state,bad,{})
            except ValueError:pass
            else:raise AssertionError('query accepted '+key)
        # Arbitrary poison of inherited x first block is irrelevant when raw_x exists.
        poisoned=[]
        for f in fields:
            f=dict(f);f['x']=f['x'].copy();f['x'][:,:2]=-54321.;poisoned.append(f)
        ss,rr=M.fit(poisoned,cfg)
        assert rr['status']=='QUALIFIED'
        hh=dict(h);hh['x']=h['x'].copy();hh['x'][:,:2]=123456.
        close(M.predict(ss,hh,{}),pred,1e-10)
        for f in fields:
            badh={k:v for k,v in f.items() if k not in ('y','mask')}
            try:M.predict(state,badh,{})
            except ValueError:pass
            else:raise AssertionError('saved query accepted training patient')
        md=directory/mode;md.mkdir()
        np.savez(md/'state.npz',**state['arrays']);dump(md/'meta.json',state['meta'])
        np.savez(md/'query.npz',ids=np.array(h['ids']),x=h['x'],raw_x=h['raw_x'],positions=h['positions'])
        proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_spectral_native_check_v043b','--fresh-query',str(md)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=8)
        (md/'fresh_query.log').write_bytes(proc.stdout)
        assert proc.returncode==0,(mode,proc.stdout.decode(errors='replace'))
        restored=np.load(md/'fresh_prediction.npy',allow_pickle=False)
        assert np.array_equal(restored,pred),(mode,'fresh serialization changed prediction')
        mode_results[mode]=dict(status=report['status'],selected_fraction=report['selected_fraction'],gap_bound=report['gap_bound'],fresh_reload_max_error=float(np.max(np.abs(restored-pred))))
    M.fit_once=original
    checks.extend(['all five public fit modes qualify on tiny two-patient native counts',
                   'actual inner1-to1/final2 normalization scopes independently checked',
                   'raw_x invariance to poisoned inherited x and query target/train-patient rejection',
                   'five fresh subprocess npz/json reloads equal saved predictor exactly; fit poisoned'])
    # A solver that exhausts its finite work must expose incomplete status.
    cfg=dict(mode='separate',solver_seconds=2.,max_iterations=1,gap_relative=1e-30)
    _,incomplete=M._solve([np.array([[1.,2.],[3.,-1.]])],np.array([[2.,1.],[0.,4.]]),np.array([[1.,.5],[.2,1.]]),cfg,.1,[.01])
    assert incomplete['status']=='OPTIMIZATION_INCOMPLETE'
    checks.append('finite solver budget reports OPTIMIZATION_INCOMPLETE')
    return dict(status='CONSTRUCTED_SOURCE_BEHAVIOR_PASS',scientific_evidence=False,real_arrays_read=False,
                checks=checks,metrics=metrics,public_modes=mode_results,normalizer_scope_calls=fits)


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--fresh-query');a=p.parse_args()
    if a.fresh_query:
        fresh_query(Path(a.fresh_query));return 0
    if a.worker:
        directory=Path(a.worker)
        try:result=perform(directory)
        except BaseException as exc:
            result=dict(status='CONSTRUCTED_SOURCE_BEHAVIOR_FAILED',scientific_evidence=False,error=repr(exc),traceback=traceback.format_exc())
        dump(directory/'worker_result.json',result)
        return 0 if result['status']=='CONSTRUCTED_SOURCE_BEHAVIOR_PASS' else 2
    directory=ROOT/'work'/'d407_spectral_native_constructed_v043b'/('check_'+uuid.uuid4().hex[:12]);directory.mkdir(parents=True)
    source=MODEL.read_bytes();(directory/'tested_model_source.py').write_bytes(source)
    start=time.monotonic();initial=hashlib.sha256(source).hexdigest()
    command=[sys.executable,'-B','-m','work.research_hub_20261016.d407_spectral_native_check_v043b','--worker',str(directory)]
    try:
        proc=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        (directory/'worker.log').write_bytes(proc.stdout)
        result=json.loads((directory/'worker_result.json').read_text())
        result['returncode']=proc.returncode
    except BaseException as exc:
        result=dict(status='CONSTRUCTED_SOURCE_BEHAVIOR_FAILED',scientific_evidence=False,error=repr(exc))
    result.update(source=dict(path=MODEL.relative_to(ROOT).as_posix(),sha256_before=initial,sha256_after=sha(MODEL),bytes=len(source)),
                  checker_sha256=sha(Path(__file__)),output=directory.relative_to(ROOT).as_posix(),seconds=time.monotonic()-start,hard_seconds=60)
    if result['source']['sha256_after']!=initial:
        result['status']='SOURCE_CHANGED_DURING_CHECK_NOT_ACCEPTED'
    dump(directory/'result.json',result)
    previous=json.loads(RECEIPT.read_text()) if RECEIPT.exists() else dict(attempts=[])
    previous['attempts'].append(result)
    previous.update(status=result['status'],scientific_evidence=False,latest_output=result['output'])
    dump(RECEIPT,previous)
    print(json.dumps(result,allow_nan=False))
    return 0 if result['status']=='CONSTRUCTED_SOURCE_BEHAVIOR_PASS' else 2


if __name__=='__main__':raise SystemExit(main())
