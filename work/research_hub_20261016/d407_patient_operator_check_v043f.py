"""Invented complete-bank gradient, ancestry and saved-query contracts."""
import os,sys,json,time,subprocess,traceback,uuid,copy
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_patient_operator_v043f as F
E=F.E;H=F.H

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def rec(p):return dict(path=p.relative_to(ROOT).as_posix(),sha256=H.sha(p))
def perform(directory):
    import numpy as np
    rng=np.random.default_rng(405);tokens=rng.normal(size=(9,2,5,8)).astype(np.float32);tokens[3:6]=tokens[3:6]*2+1.5;weights=rng.uniform(.1,1,size=(9,4));weights[0,0]=0;positions=rng.normal(size=(9,2))
    ids=[c+str(i) for c in ('A','B','Q') for i in range(3)];cases=[c for c in ('A','B','Q') for i in range(3)]
    for n,v in [('tokens',tokens),('weights',weights),('positions',positions)]:np.save(directory/(n+'.npy'),v)
    bp=directory/'bank.json';dump(bp,dict(status='H_ONLY_BANK_SEALED',ids=ids,cases=cases,**{n:dict(file=n+'.npy',sha256=H.sha(directory/(n+'.npy'))) for n in ('tokens','weights','positions')}));bank=H.Bank(str(bp));fields=[]
    for c in ('A','B'):
        rr=[i for i,v in enumerate(cases) if v==c];y=np.array([[0.,1.,0.],[2.,np.nan,0.],[3.,0.,0.]])+(np.array([0.,2.,0.]) if c=='B' else 0)
        fields.append(dict(case=c,ids=tuple(ids[i] for i in rr),rows=rr,bank=str(bp),y=y,mask=np.array([[1,1,1],[1,0,1],[1,1,1]],bool)))
    h=dict(case='Q',ids=tuple(ids[6:]),rows=[6,7,8],bank=str(bp));theta0=E.initialize(8);theta=theta0+rng.normal(scale=.02,size=len(theta0));norms=[E.scaler(bank,[fields[0]]),E.scaler(bank,[fields[1]]),None]
    # P2 candidate transfer must equal the registered E loss AND full gradient.
    fn,fg,_=F.objective(bank,theta,theta0,fields,norms,'transfer');en,eg,_=E.objective(bank,theta,theta0,fields,norms,'transfer');np.testing.assert_allclose(fn,en,atol=1e-12);np.testing.assert_allclose(fg,eg,atol=1e-12)
    value,gradient,diag=F.objective(bank,theta,theta0,fields,norms,'generic');errors=[]
    for _ in range(10):
        d=rng.normal(size=len(theta));d/=np.linalg.norm(d);eps=1e-5
        plus=F.objective(bank,theta+eps*d,theta0,fields,norms,'generic',False)[0];minus=F.objective(bank,theta-eps*d,theta0,fields,norms,'generic',False)[0];err=abs((plus-minus)/(2*eps)-float(gradient@d));errors.append(err);assert err<2e-7
    # Native lambda invariant under G2->G256 replication, including new1/P path.
    small=[dict(f,y=f['y'][:,:2],mask=f['mask'][:,:2]) for f in fields];wide=[dict(f,y=np.tile(f['y'],(1,128)),mask=np.tile(f['mask'],(1,128))) for f in small]
    sn,sg,_=F.objective(bank,theta,theta0,small,norms,'generic');wn,wg,wd=F.objective(bank,theta,theta0,wide,norms,'generic');np.testing.assert_allclose(sn,wn,atol=1e-11);np.testing.assert_allclose(sg,wg,atol=1e-10);assert wd['lambda_value']==.1/256
    frozen,fr=F.fit(fields,dict(mode='frozen',panel=['g1','g2','zero']));bankpred=F.predict(frozen,h,{})
    pooled,pr=E.fit(fields,dict(mode='frozen',panel=['g1','g2','zero']));pooledpred=E.predict(pooled,h,{})
    difference=float(np.max(np.abs(bankpred-pooledpred)));assert difference>1e-4 and not np.allclose(frozen['arrays']['means'][0],frozen['arrays']['means'][1])
    components=F.branch_predictions(frozen,h);np.testing.assert_array_equal(bankpred,components.mean(0));truth=np.array([[0.,1.,0.],[2.,3.,0.],[1.,0.,0.]]);mask=np.array([[1,1,1],[1,0,1],[1,1,1]],bool)
    meanrisk=float(((bankpred-truth)[mask]**2).mean());branchrisk=float(np.mean([((p-truth)[mask]**2).mean() for p in components]));disagreement=float(np.mean([((p-bankpred)[mask]**2).mean() for p in components]));np.testing.assert_allclose(meanrisk,branchrisk-disagreement,atol=1e-12)
    # Compile an invented registered E terminal record to exercise actual reuse code.
    parent_config=dict(mode='transfer',panel=['g1','g2','zero'],step_rule='lbfgs',lbfgs_memory=100,max_steps=100,solver_seconds=20)
    parent,parent_report=E.fit(fields,parent_config)
    assert parent_report['status']=='QUALIFIED',parent_report
    pd=directory/'parent_output'/'Q'/'C_fit';pd.mkdir(parents=True);np.savez(pd/'state_arrays.npz',**parent['arrays']);dump(pd/'state_meta.json',parent['meta']);dump(pd/'fit_result.json',dict(status='QUALIFIED_RETURNED_MODEL',report=parent_report,arrays=dict(file='state_arrays.npz',sha256=H.sha(pd/'state_arrays.npz')),meta_sha256=H.sha(pd/'state_meta.json')))
    pc=directory/'parent_card.json';sourcepin=dict(path=Path(E.__file__).relative_to(ROOT).as_posix(),sha256=H.sha(Path(E.__file__)))
    dump(pc,dict(status='ROOT_FROZEN_JOINT_NATIVE_V043E',seed=405,roi=36,panel=parent_config['panel'],source_pins=[sourcepin],folds=dict(Q=dict(train=['A','B'])),arms=[dict(id='C',config=parent_config)],output=(directory/'parent_output').relative_to(ROOT).as_posix()))
    refs=dict(card=rec(pc),fit_result=rec(pd/'fit_result.json'),state_arrays=rec(pd/'state_arrays.npz'),state_meta=rec(pd/'state_meta.json'),outer_case='Q',arm_id='C',source_sha256=H.sha(Path(E.__file__)))
    states={'frozen':frozen};modes={}
    for mode in ('reuse','generic','pooled'):
        config=dict(mode=mode,panel=parent_config['panel'],parent=refs,step_rule='lbfgs',lbfgs_memory=100,max_steps=100,solver_seconds=20)
        state,report=F.fit(fields,config);states[mode]=state
        assert report['status']=='QUALIFIED',(mode,report)
        if mode=='reuse':np.testing.assert_array_equal(state['arrays']['theta'],parent['arrays']['theta']);assert set(state['arrays'])=={'theta','means','scales','betas','baselines'}
        if mode=='pooled':np.testing.assert_array_equal(F.predict(state,h,{}),E.predict(parent,h,{}))
        modes[mode]=dict(status=report['status'],accepted_steps=report.get('accepted_steps'),source_heads=report.get('source_heads'),probe=report.get('probe'))
    # Negative reuse ancestry must fail before a new source head is compiled.
    rejected=[]
    for kind in ('panel','source','state_sha','fold','bank'):
        bad=copy.deepcopy(refs);cfg=dict(mode='reuse',panel=parent_config['panel'],parent=bad);fs=fields
        if kind=='panel':cfg['panel']=['wrong','g2','zero']
        elif kind=='source':bad['source_sha256']='0'*64
        elif kind=='state_sha':bad['state_arrays']['sha256']='0'*64
        elif kind=='fold':bad['outer_case']='UNKNOWN'
        else:fs=[dict(f,bank='wrong_bank') for f in fields]
        try:F.parent_state(fs,cfg)
        except (ValueError,KeyError):rejected.append(kind)
        else:raise AssertionError('parent ancestry accepted '+kind)
    for mode,state in states.items():
        pred=F.predict(state,h,{});assert np.isfinite(pred).all() and (pred>=0).all() and np.array_equal(pred[:,2],np.zeros(3))
        for key in ('y','mask'):
            bad=dict(h);bad[key]=np.zeros((3,3))
            try:F.predict(state,bad,{})
            except ValueError:pass
            else:raise AssertionError('query target accepted')
        md=directory/mode;md.mkdir();np.savez(md/'state.npz',**state['arrays']);dump(md/'meta.json',state['meta']);dump(md/'query.json',{k:(list(v) if isinstance(v,tuple) else v) for k,v in h.items()})
        p=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_patient_operator_check_v043f','--fresh',str(md)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10);(md/'fresh.log').write_bytes(p.stdout);assert p.returncode==0,p.stdout.decode(errors='replace');np.testing.assert_array_equal(np.load(md/'pred.npy',allow_pickle=False),pred)
    return dict(status='CONSTRUCTED_OPERATOR_BANK_PASS',scientific_evidence=False,real_arrays_read=False,source_sha256=H.sha(Path(F.__file__)),checks=['P2candidate E objective/fullgradient identity','genericensemble fullchain FD bothimplicitadjoints andclip1/P','G256units invariant','single-source normalizers differ; pooledvscompletebank fixture differs','riskaverage-minus-disagreement identity, no dominanceclaim','exact parentterminalreuse ancestry and five negativechecks','cold generic100step completepipeline','fourfreshsavedquery roundtrips nofit/solver/targets'],max_generic_directional_error=max(errors),pooled_bank_max_difference=difference,risk_identity=dict(bank=meanrisk,mean_branches=branchrisk,disagreement=disagreement),parent_negative_rejections=rejected,modes=modes)

def mean_check(directory):
    import numpy as np
    metadata=dict(status='H_ONLY_BANK_SEALED',ids=['a0','a1','b0','b1','b2','q0','q1'],cases=['A','A','B','B','B','Q','Q'])
    bp=directory/'mean_H_metadata.json';dump(bp,metadata)
    fields=[dict(case='A',ids=('a0','a1'),rows=[0,1],bank=str(bp),y=np.array([[0.,1.],[2.,np.nan]]),mask=np.array([[1,1],[1,0]],bool)),dict(case='B',ids=('b0','b1','b2'),rows=[2,3,4],bank=str(bp),y=np.array([[10.,0.],[np.nan,8.],[6.,3.]]),mask=np.array([[1,1],[0,1],[1,1]],bool))]
    expected=[]
    for g in range(2):
        num=0.;den=0.
        for f in fields:
            for i in range(len(f['y'])):
                if f['mask'][i,g]:num+=float(f['y'][i,g])/(2*int(f['mask'].sum()));den+=1/(2*int(f['mask'].sum()))
        expected.append(num/den)
    original=H.Bank
    H.Bank=lambda *a:(_ for _ in ()).throw(AssertionError('constant accessed token bank'))
    try:
        state,report=F.fit(fields,dict(mode='mean',panel=['g1','g2']))
        h=dict(case='Q',ids=('q0','q1'),rows=[5,6],bank=str(bp));pred=F.predict(state,h,{})
    finally:H.Bank=original
    np.testing.assert_allclose(state['arrays']['mean'],expected,atol=1e-12)
    per_gene_patient_mean=np.mean([f['y'][:,0][f['mask'][:,0]].mean() for f in fields]);assert abs(expected[0]-per_gene_patient_mean)>1e-3
    assert report['status']=='QUALIFIED' and report['constant_gradient_residual']<=1e-12 and report['observed']==8 and report['measured_zeros']==2
    # Exact weighted quadratic optimum: either signed perturbation increases risk.
    def risk(v):return sum(sum((float(f['y'][i,g])-v[g])**2/(2*int(f['mask'].sum())) for i in range(len(f['y'])) for g in range(2) if f['mask'][i,g]) for f in fields)
    optimum=risk(expected)
    for sign in (-1,1):assert risk(np.asarray(expected)+sign*.1)>optimum
    changed=[dict(f,y=np.where(f['mask'],f['y'],987654321.)) for f in fields];other,_=F.fit(changed,dict(mode='mean',panel=['g1','g2']));np.testing.assert_array_equal(other['arrays']['mean'],state['arrays']['mean'])
    np.savez(directory/'state.npz',**state['arrays']);dump(directory/'meta.json',state['meta']);dump(directory/'query.json',{k:(list(v) if isinstance(v,tuple) else v) for k,v in h.items()})
    proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_patient_operator_check_v043f','--fresh',str(directory)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10);(directory/'fresh.log').write_bytes(proc.stdout);assert proc.returncode==0,proc.stdout.decode(errors='replace');np.testing.assert_array_equal(np.load(directory/'pred.npy',allow_pickle=False),pred)
    return dict(status='EXACT_NATIVE_MEAN_CONSTRUCTED_PASS',scientific_evidence=False,real_arrays_read=False,mean=expected,gradient_residual=report['constant_gradient_residual'],observed=report['observed'],measured_zeros=report['measured_zeros'],query_token_payload_reads=0,saved_query_exact=True,source_sha256=H.sha(Path(F.__file__)),prior_numerical_evidence='work/d407_patient_operator_constructed_v043f/check_29e3b8f43585/receipt.json')


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--mean-only':
        p=ROOT/'work/d407_patient_operator_constructed_v043f'/('mean_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True);r=mean_check(p);dump(p/'receipt.json',r);print(json.dumps(dict(r,output=p.relative_to(ROOT).as_posix())));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np
        p=Path(sys.argv[2])
        def forbid(*a,**kw):raise RuntimeError('saved query fit/solve forbidden')
        F.fit=F.optimize=F.compile_bank=F.parent_state=E.fit=E.ridge=forbid
        with np.load(p/'state.npz',allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
        state=dict(arrays=arrays,meta=json.loads((p/'meta.json').read_text()));h=json.loads((p/'query.json').read_text());np.save(p/'pred.npy',F.predict(state,h,{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='CONSTRUCTED_OPERATOR_BANK_FAILED',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='CONSTRUCTED_OPERATOR_BANK_PASS' else 2
    p=ROOT/'work/d407_patient_operator_constructed_v043f'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True);start=time.monotonic();result=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_patient_operator_check_v043f','--worker',str(p)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60);(p/'worker.log').write_bytes(result.stdout);r=json.loads((p/'result.json').read_text());r.update(output=p.relative_to(ROOT).as_posix(),seconds=time.monotonic()-start,returncode=result.returncode);dump(p/'receipt.json',r);print(json.dumps(r));return result.returncode
if __name__=='__main__':raise SystemExit(main())
