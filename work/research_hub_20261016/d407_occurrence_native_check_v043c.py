"""Invented source checks for occurrence-conditioned native RKHS, never real data."""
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
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
MODEL=HERE/'d407_occurrence_native_v043c.py';BASE=HERE/'d407_spectral_native_v043b.py'
RECEIPT=HERE/'d407_occurrence_native_check_v043c.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def close(a,b,tol=1e-10):
    import numpy as np
    assert np.allclose(a,b,rtol=tol,atol=tol),float(np.max(np.abs(np.asarray(a)-b)))

def independent_primal(k,w,target,eps,alpha):
    """Independent feature-space ridge optimum; no source dual calls."""
    import numpy as np
    eig,v=np.linalg.eigh(k)
    assert eig.min()>-1e-10
    phi=v*np.sqrt(np.maximum(eig,0.))
    hessian=phi.T@(w[:,None]*phi)+eps*np.eye(len(k))
    rhs=phi.T@(w*target)
    beta=np.linalg.solve(hessian,rhs)
    actual=phi.T@alpha
    delta=actual-beta
    excess=.5*float(delta@hessian@delta)
    optimum=.5*float((w*(phi@beta-target)**2).sum())+.5*eps*float(beta@beta)
    objective=.5*float((w*(phi@actual-target)**2).sum())+.5*eps*float(actual@actual)
    close(k@alpha,phi@beta,1e-9)
    return dict(excess=excess,objective=objective,optimum=optimum,prediction_error=float(np.max(np.abs(k@alpha-phi@beta))))

def fresh(directory):
    import numpy as np
    from work.research_hub_20261016 import d407_occurrence_native_v043c as M
    def nofit(*a,**kw):raise AssertionError('saved-only process attempted fit')
    M.fit=M.fit_once=M.B.fit=M.B.fit_once=nofit
    with np.load(directory/'state.npz',allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
    with np.load(directory/'query.npz',allow_pickle=False) as z:
        h=dict(case='invented_Q',ids=tuple(z['ids'].tolist()),x=z['x'],raw_x=z['raw_x'],positions=z['positions'])
    meta=json.loads((directory/'meta.json').read_text())
    np.save(directory/'fresh_prediction.npy',M.predict(dict(arrays=arrays,meta=meta),h,{}))

def perform(directory):
    import numpy as np
    from work.research_hub_20261016 import d407_occurrence_native_v043c as M
    checks=[];metrics={}
    # Nontrivial certificate behavior: source residual bound under a deliberately
    # inexact linear solve, compared with an independent primal eigenfeature optimum.
    k=np.array([[1.,.3,.1],[.3,1.,.2],[.1,.2,1.]])
    w=np.array([.2,0.,.8]);target=np.array([0.,999.,3.]);eps=.13
    alpha,gap=M._dual(k,w,target,eps)
    metrics['direct_dual']=dict(independent_primal(k,w,target,eps,alpha),gap_bound=gap)
    original_solve=np.linalg.solve
    def inexact(a,b):return original_solve(a,b)+np.array([.02,-.01,.03])
    M.np.linalg.solve=inexact
    try:approx,bound=M._dual(k,w,target,eps)
    finally:M.np.linalg.solve=original_solve
    eigen,v=np.linalg.eigh(k);phi=v*np.sqrt(np.maximum(eigen,0.))
    hessian=phi.T@(w[:,None]*phi)+eps*np.eye(3)
    beta=original_solve(hessian,phi.T@(w*target));delta=phi.T@approx-beta
    excess=.5*float(delta@hessian@delta)
    assert bound>0 and excess<=bound*(1+1e-10),(excess,bound)
    metrics['inexact_dual_certificate']=dict(primal_excess=excess,gap_bound=bound)
    checks.append('native dual/eigenfeature optimum and nontrivial source residual-gap upper bound')

    def field(case,raw,y,mask):
        raw=np.asarray(raw,dtype=float);n=len(raw)
        rel=np.column_stack((np.linspace(-1,1,n),np.zeros(n)))
        return dict(case=case,source='invented_'+case,ids=tuple(case+'_'+str(i) for i in range(n)),
                    raw_x=raw,x=np.column_stack((999.+17*raw,rel)),positions=np.column_stack((np.arange(n),np.zeros(n))),
                    y=np.asarray(y,float),mask=np.asarray(mask,bool))
    fields=[field('invented_A',[[0.,2.],[1.,4.],[3.,1.]],[[0,2,0],[1,np.nan,0],[3,0,0]],[[1,1,1],[1,0,1],[1,1,1]]),
            field('invented_B',[[10.,3.],[12.,5.],[13.,4.],[16.,8.]],[[2,0,0],[0,4,0],[6,2,0],[3,np.nan,0]],[[1,1,1],[1,1,1],[1,1,1],[1,0,1]])]
    query=field('invented_Q',[[4.,2.],[7.,5.],[9.,3.]],np.zeros((3,3)),np.ones((3,3),bool))
    query={k:v for k,v in query.items() if k not in ('y','mask','source')}
    cfg=dict(mode='native',neighbors=2,gate_floor=.01,gap_relative=1e-8,fraction=[.2,.3])
    state,report=M.fit_once(fields,cfg)
    assert report['status']=='QUALIFIED' and report['native_includes_all_observed_zeros'] is True
    assert report['no_positive_genes']==1
    normalized,mean,scale=M.B._normalize(fields)
    zs=[np.concatenate(M.B.bands({k:v for k,v in f.items() if k not in ('y','mask')},cfg,state['meta']['scales']),1) for f in normalized]
    z=np.concatenate(zs);kernel=M._kernel(z,z,state['meta']['bandwidth'])
    close(z,state['arrays']['kernel_train'])
    weights=np.concatenate([f['mask'].astype(float)/(len(fields)*int(f['mask'].sum())) for f in fields])
    y=np.concatenate([np.where(f['mask'],f['y'],0.) for f in fields]);event=(y>0).astype(float)
    pbar=(weights*event).sum(0)/weights.sum(0)
    close(pbar,state['arrays']['occurrence_baseline'])
    occurrence=[]
    for g in range(3):
        occurrence.append(independent_primal(kernel,weights[:,g],event[:,g]-pbar[g],report['occurrence_epsilon'],state['arrays']['occurrence_alpha'][:,g]))
    gate=.01+.98*np.clip(pbar+kernel@state['arrays']['occurrence_alpha'],0.,1.)
    close(gate,state['arrays']['training_gate'])
    assert gate.min()>=.01 and gate.max()<=.99
    native=[]
    for g in range(2):
        p=gate[:,g];kp=p[:,None]*kernel*p[None,:]
        eps=max(1e-12,cfg['fraction'][1]*float(weights.max())*float(np.linalg.norm(kp,2)))
        residual=y[:,g]-p*state['arrays']['rate_baseline'][g]
        result=independent_primal(kp,weights[:,g],residual,eps,state['arrays']['native_alpha'][:,g])
        native.append(result)
        assert np.array_equal(state['arrays']['native_alpha'][weights[:,g]==0,g],np.zeros(int((weights[:,g]==0).sum())))
    assert np.array_equal(state['arrays']['native_alpha'][:,2],np.zeros(len(y)))
    assert np.array_equal(M.predict(state,query,{})[:,2],np.zeros(len(query['ids'])))
    # Zero observations have positive weights in native solve; ordinary hurdle
    # has no such weights. Compare the two independent normal equations explicitly.
    assert int(((y==0)&(weights>0)).sum())==11
    metrics['conditional_native_primal']=dict(occurrence=occurrence,native=native,gap_native=report['gap_native'],gap_occurrence=report['gap_occurrence'],observed=int((weights>0).sum()),observed_zeros=int(((y==0)&(weights>0)).sum()),gate_min=float(gate.min()),gate_max=float(gate.max()),certificate_scope='Two conditional ridge solves, not joint gate/rate optimum; differences below roundoff reported, not inferred exact global science')
    checks.append('exact native Kp=P K P solve matches independent primal with all observed zeros/masks; no-positive gene remains zero')
    # All masked entries are ignored, including occurrence and positive baseline.
    poisoned=[]
    for f in fields:
        g=dict(f);g['y']=f['y'].copy();g['y'][~f['mask']]=987654321.;poisoned.append(g)
    other,rr=M.fit_once(poisoned,cfg)
    assert rr['status']=='QUALIFIED'
    for k in state['arrays']:close(state['arrays'][k],other['arrays'][k],1e-11)
    checks.append('masked numeric poison excluded; native zeros remain observations')

    original=M.fit_once;calls=[]
    def spy(fs,cc):
        ss,rr=original(fs,cc)
        mean=sum(f['raw_x'].mean(0) for f in fs)/len(fs)
        second=sum((f['raw_x']**2).mean(0) for f in fs)/len(fs)
        close(ss['arrays']['normalizer_mean'],mean,1e-12)
        close(ss['arrays']['normalizer_scale'],np.sqrt(np.maximum(second-mean*mean,1e-10)),1e-12)
        assert ss['meta']['training_cases']==[f['case'] for f in fs]
        calls.append(dict(cases=[f['case'] for f in fs],mean=mean.tolist(),status=rr['status']))
        return ss,rr
    M.fit_once=spy
    modes={}
    for mode in ('native','hurdle'):
        config=dict(mode=mode,neighbors=2,gap_relative=1e-8)
        before=len(calls);ss,rr=M.fit(fields,config)
        assert rr['status']=='QUALIFIED' and len(rr['inner_selection'])==9
        assert len(calls)-before==19
        expected=[['invented_B'],['invented_A']]*9+[['invented_A','invented_B']]
        assert [r['cases'] for r in calls[before:]]==expected
        assert ss['meta']['gate_floor']==.01
        pred=M.predict(ss,query,{})
        assert pred.shape==(3,3) and np.isfinite(pred).all() and (pred>=0).all() and np.array_equal(pred[:,2],np.zeros(3))
        for key in ('y','mask'):
            bad=dict(query);bad[key]=np.zeros((3,3))
            try:M.predict(ss,bad,{})
            except ValueError:pass
            else:raise AssertionError('query target accepted '+key)
        for f in fields:
            try:M.predict(ss,{k:v for k,v in f.items() if k not in ('y','mask')},{})
            except ValueError:pass
            else:raise AssertionError('training patient query accepted')
        bad=dict(query);bad.pop('raw_x')
        try:M.predict(ss,bad,{})
        except ValueError:pass
        else:raise AssertionError('query missing raw H accepted')
        changed=[]
        for f in fields:
            f=dict(f);f['x']=f['x'].copy();f['x'][:,:2]=-98765.;changed.append(f)
        poisoned_state,pr=M.fit(changed,config)
        assert pr['status']=='QUALIFIED'
        q=dict(query);q['x']=q['x'].copy();q['x'][:,:2]=123456.
        close(M.predict(poisoned_state,q,{}),pred,1e-11)
        # Gate is bounded at query under saved normalizer, not just in training.
        h=dict(query);h['x']=np.column_stack(((query['raw_x']-ss['arrays']['normalizer_mean'])/ss['arrays']['normalizer_scale'],query['x'][:,-2:]))
        qz=np.concatenate(M.B.bands(h,ss['meta'],ss['meta']['scales']),1)
        qk=M._kernel(qz,ss['arrays']['kernel_train'],ss['meta']['bandwidth'])
        qgate=.01+.98*np.clip(ss['arrays']['occurrence_baseline']+qk@ss['arrays']['occurrence_alpha'],0,1)
        assert qgate.min()>=.01 and qgate.max()<=.99
        if mode=='hurdle':
            expected=qgate*np.maximum(1.,ss['arrays']['rate_baseline']+qk@ss['arrays']['native_alpha'])
            expected[:,ss['arrays']['no_positive']]=0.
            close(pred,expected,1e-11)
            assert (pred[:,:2]>=qgate[:,:2]).all()
            # Force an under-one conditional mark to exercise the actual support clamp.
            tiny=dict(arrays=dict(ss['arrays']),meta=dict(ss['meta']))
            tiny['arrays']['rate_baseline']=np.zeros(3)
            tiny['arrays']['native_alpha']=np.zeros_like(ss['arrays']['native_alpha'])
            minimum=M.predict(tiny,query,{})
            close(minimum[:,:2],qgate[:,:2],1e-12)
            assert np.array_equal(minimum[:,2],np.zeros(3))
        md=directory/mode;md.mkdir()
        np.savez(md/'state.npz',**ss['arrays']);dump(md/'meta.json',ss['meta'])
        np.savez(md/'query.npz',ids=np.array(query['ids']),x=query['x'],raw_x=query['raw_x'],positions=query['positions'])
        proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_occurrence_native_check_v043c','--fresh',str(md)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=8)
        (md/'fresh.log').write_bytes(proc.stdout);assert proc.returncode==0,proc.stdout.decode(errors='replace')
        restored=np.load(md/'fresh_prediction.npy',allow_pickle=False)
        assert np.array_equal(restored,pred)
        modes[mode]=dict(status=rr['status'],grid_choices=len(rr['inner_selection']),selected_fraction=rr['selected_fraction'],maximum_gap_ratio=rr['maximum_gap_ratio'],fresh_reload_max_error=float(np.max(np.abs(restored-pred))),query_gate_min=float(qgate.min()),query_gate_max=float(qgate.max()))
    M.fit_once=original
    for invalid in [dict(mode='unsupported'),dict(mode='native',gate_floor=0.),dict(mode='native',gate_floor=.5),dict(mode='native',fractions=[]),dict(mode='native',fractions=[[-.1,.2]]),dict(mode='native',fractions=[[float('nan'),.2]]),dict(mode='native',fractions=[[float('inf'),.2]])]:
        try:M.fit(fields,invalid)
        except ValueError:pass
        else:raise AssertionError('invalid frozen config accepted '+repr(invalid))
    checks.extend(['public native/hurdle nine-choice inner full-patient-excluded pipelines qualify',
                   'actual inner1/final2 raw H normalizers and inherited-x poison invariance',
                   'query y/mask, training patient and missing raw H rejected',
                   'fixed positive gate floor .01 bounded in training/query; all-zero gene preserved',
                   'ordinary hurdle positive-mark >=1 support clamp exercised before gate product',
                   'unsupported mode, gate endpoints, empty/negative/nonfinite fraction grid rejected',
                   'two fresh processes saved npz/json queries bit-identical with both fitting modules poisoned'])
    return dict(status='CONSTRUCTED_SOURCE_BEHAVIOR_PASS',scientific_evidence=False,real_arrays_read=False,checks=checks,metrics=metrics,modes=modes,normalizer_calls=calls)

def main():
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--fresh');a=p.parse_args()
    if a.fresh:fresh(Path(a.fresh));return 0
    if a.worker:
        directory=Path(a.worker)
        try:result=perform(directory)
        except BaseException as exc:result=dict(status='CONSTRUCTED_SOURCE_BEHAVIOR_FAILED',scientific_evidence=False,error=repr(exc),traceback=traceback.format_exc())
        dump(directory/'worker_result.json',result);return 0 if result['status']=='CONSTRUCTED_SOURCE_BEHAVIOR_PASS' else 2
    directory=ROOT/'work'/'d407_occurrence_native_constructed_v043c'/('check_'+uuid.uuid4().hex[:12]);directory.mkdir(parents=True)
    protected=[MODEL,BASE,HERE/'d407_minimum_runner_v043b.py'];before={p.name:sha(p) for p in protected}
    (directory/'tested_model_source.py').write_bytes(MODEL.read_bytes())
    started=time.monotonic()
    try:
        proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_occurrence_native_check_v043c','--worker',str(directory)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        (directory/'worker.log').write_bytes(proc.stdout)
        result=json.loads((directory/'worker_result.json').read_text());result['returncode']=proc.returncode
    except BaseException as exc:result=dict(status='CONSTRUCTED_SOURCE_BEHAVIOR_FAILED',scientific_evidence=False,error=repr(exc))
    after={p.name:sha(p) for p in protected}
    result.update(source_sha256=before,source_sha256_after=after,source_bytes=MODEL.stat().st_size,checker_sha256=sha(Path(__file__)),hard_seconds=60,seconds=time.monotonic()-started,output=directory.relative_to(ROOT).as_posix())
    if before!=after:result['status']='SOURCE_CHANGED_DURING_CHECK_NOT_ACCEPTED'
    dump(directory/'result.json',result)
    previous=json.loads(RECEIPT.read_text()) if RECEIPT.exists() else dict(attempts=[])
    previous['attempts'].append(result);previous.update(status=result['status'],scientific_evidence=False,latest_output=result['output'])
    dump(RECEIPT,previous)
    print(json.dumps({k:v for k,v in result.items() if k!='normalizer_calls'},allow_nan=False))
    return 0 if result['status']=='CONSTRUCTED_SOURCE_BEHAVIOR_PASS' else 2
if __name__=='__main__':raise SystemExit(main())
