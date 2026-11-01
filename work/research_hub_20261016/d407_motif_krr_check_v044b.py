"""Independent finite same-motif Gaussian RKHS check; invented inputs only."""
import os,sys,time,json,subprocess,traceback,uuid
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def reference(M,bank,fields,lam,rows):
    """Independent dual solve via eigensystem, not implementation Cholesky."""
    import numpy as np
    a,x=M._preprocess(bank,fields,'full_pooled');z=x[:,1:]
    squared=((z[:,None]-z[None])**2).sum(2)
    distances=np.sqrt(squared[np.triu_indices(len(z),1)])
    positive=distances[distances>0];sigma=max(float(np.median(positive)),1e-3) if len(positive) else 1.
    kernel=np.exp(-squared/(2*sigma*sigma));y,w=M.E.native(fields)
    b0=np.zeros(y.shape[1]);np.divide(np.sum(w*y,axis=0),np.sum(w,axis=0),out=b0,where=np.sum(w,axis=0)>0)
    alpha=np.zeros_like(y);maxres=0.;objective=0
    for g in range(y.shape[1]):
        sw=np.sqrt(w[:,g]);A=sw[:,None]*kernel*sw[None,:]+lam*np.eye(len(y));rhs=sw*(y[:,g]-b0[g])
        ev,V=np.linalg.eigh(A);u=V@((V.T@rhs)/ev);alpha[:,g]=sw*u
        maxres=max(maxres,float(np.linalg.norm(A@u-rhs)/max(1.,np.linalg.norm(rhs))))
        fitted=b0[g]+kernel@alpha[:,g]
        objective+=np.sum(w[:,g]*(y[:,g]-fitted)**2)+lam*float(alpha[:,g]@kernel@alpha[:,g])
    q=M.normalized_basis(bank,rows,a)[:,1:]
    kquery=np.exp(-((q[:,None]-z[None])**2).sum(2)/(2*sigma*sigma))
    return np.maximum(0,b0+kquery@alpha),dict(sigma=sigma,b0=b0,alpha=alpha,anchors=z,
        objective=objective,residual=maxres,preprocessing={k:M.array_sha(a[k]) for k in ('projection','token_mean','token_scale','centers','x_mean','x_scale','source_anchors')})

def perform(p):
    import numpy as np
    from work.research_hub_20261016 import d407_motif_interface_v044b as M
    from work.research_hub_20261016 import d407_motif_krr_reference_v044b as K
    from work.research_hub_20261016.d407_motif_interface_check_v044b import make_fixture,memory
    started=time.monotonic();mem=memory();sha=M.H.sha(Path(K.__file__));msha=M.H.sha(Path(M.__file__))
    assert msha=='a005565707208b15cc2d15ee8a3ab7ad8d9954695f3df4bf674226d1cffd1f18'
    bank,fields,query=make_fixture(M,p)
    original_pre=M._preprocess;original_native=M.E.native;original_fixed=K._fit_fixed;original_predict=K._predict_rows
    records=[]
    class RNATrap:
        def __array__(self,*a,**kw):raise AssertionError('H transform read RNA/mask')
    class TokenTrap:
        def __init__(self,array,allowed):self.array=array;self.allowed=set(allowed);self.shape=array.shape
        def __getitem__(self,index):
            assert isinstance(index,(int,np.integer)) and int(index) in self.allowed,'held H used to fit transform'
            return self.array[index]
    def preprocess(b,fs,mode):
        original=b.data['tokens'];b.data['tokens']=TokenTrap(original,[row for f in fs for row in f['rows']])
        try:return original_pre(b,[dict(f,y=RNATrap(),mask=RNATrap()) for f in fs],mode)
        finally:b.data['tokens']=original
    def fixed(b,fs,lam):
        previous=M.E.native;allowed={f['case'] for f in fs}
        def native(request):
            assert {f['case'] for f in request}<=allowed,'held RNA read during source fitting'
            return original_native(request)
        M.E.native=native
        try:a,report=original_fixed(b,fs,lam)
        finally:M.E.native=previous
        records.append(dict(cases=[f['case'] for f in fs],lam=lam,arrays=a,report=report.copy()))
        return a,report
    def predict_rows(*args):
        previous=M.E.native
        def fail(*a,**kw):raise AssertionError('query read RNA')
        M.E.native=fail
        try:return original_predict(*args)
        finally:M.E.native=previous
    M._preprocess=preprocess;K._fit_fixed=fixed;K._predict_rows=predict_rows
    try:state,r=K.fit(fields,dict(panel=['signal','constant','zero','unavailable']))
    finally:M._preprocess=original_pre;K._fit_fixed=original_fixed;K._predict_rows=original_predict;M.E.native=original_native
    assert len(records)==7 and [rec['cases'] for rec in records]==[['B'],['A']]*3+[['A','B']]
    assert r['source_fits']==7 and state['meta']['panel']==['signal','constant','zero','unavailable']
    assert state['arrays']['supported'].tolist()==[True,True,True,False]
    expected_risks=[];prediction_errors=[]
    for lam in (1e-4,1e-3,1e-2):
        losses=[]
        current=next(item for item in r['inner_selection'] if item['lambda_value']==lam)
        for held in range(2):
            train=[f for j,f in enumerate(fields) if j!=held];q=fields[held]
            pred,ref=reference(M,bank,train,lam,q['rows']);y,w=M.E.native([q])
            loss=float(np.sum(w*(pred-y)**2));losses.append(loss)
            actual_fold=next(item for item in current['folds'] if item['held_case']==q['case'])
            np.testing.assert_allclose(actual_fold['native_mse'],loss,atol=1e-10,rtol=0)
            np.testing.assert_allclose(actual_fold['kernel_bandwidth'],ref['sigma'],atol=1e-14,rtol=0)
            rec=next(item for item in records if item['cases']==[f['case'] for f in train] and item['lam']==lam)
            aa=rec['arrays'];np.testing.assert_allclose(aa['coefficients'],ref['alpha'],atol=1e-10,rtol=0)
            np.testing.assert_allclose(aa['kernel_anchors'],ref['anchors'],atol=1e-14,rtol=0)
            for name in ('projection','token_mean','token_scale','centers','x_mean','x_scale'):
                assert actual_fold['preprocessing_sha256'][name]==ref['preprocessing'][name]
            actual_inner=K._predict_rows(bank,q['rows'],aa);prediction_errors.append(float(np.max(np.abs(actual_inner-pred))))
        expected_risks.append(dict(lambda_value=lam,native_patient_mean_risk=float(np.mean(losses))))
        np.testing.assert_allclose(current['native_patient_mean_risk'],np.mean(losses),atol=1e-10,rtol=0)
    selected=min(expected_risks,key=lambda z:(z['native_patient_mean_risk'],-z['lambda_value']))['lambda_value']
    assert state['meta']['lambda_value']==selected
    pred,ref=reference(M,bank,fields,selected,query['rows']);actual=K.predict(state,query,{})
    np.testing.assert_allclose(actual,pred,atol=1e-9,rtol=0)
    a=state['arrays'];np.testing.assert_allclose(a['coefficients'],ref['alpha'],atol=1e-10,rtol=0)
    np.testing.assert_allclose(a['b0'],ref['b0'],atol=1e-14,rtol=0)
    np.testing.assert_allclose(r['objective'],ref['objective'],atol=1e-10,rtol=0)
    assert a['kernel_anchors'].shape==(5,34) and r['maximum_spd_residual']<=1e-10
    anchors=a['kernel_anchors'];sigma=float(a['kernel_bandwidth']);gram=K.kernel(anchors,anchors,sigma)
    np.testing.assert_array_equal(np.diag(gram),np.ones(len(gram)))
    np.testing.assert_allclose(gram,np.exp(-((anchors[:,None]-anchors[None])**2).sum(2)/(2*sigma*sigma)),atol=1e-15)
    # Independent unscaled coefficient normal equations, observed-only; NaN
    # unobserved targets deliberately remain NaN at this direct solver boundary.
    yraw=np.concatenate([f['y'] for f in fields]);_,w=M.E.native(fields)
    c,b0,supported,hr=K.solve_head(gram,yraw,w,selected);normal_errors=[]
    for g in range(yraw.shape[1]):
        ix=np.flatnonzero(w[:,g]>0)
        if not len(ix):assert not supported[g] and np.all(c[:,g]==0) and b0[g]==0;continue
        mean=float(np.sum(w[ix,g]*yraw[ix,g])/np.sum(w[ix,g]));np.testing.assert_allclose(b0[g],mean,atol=1e-14)
        A=gram[np.ix_(ix,ix)]+selected*np.diag(1/w[ix,g]);rhs=yraw[ix,g]-mean
        coefficient=np.linalg.solve(A,rhs);normal_errors.append(float(np.max(np.abs(coefficient-c[ix,g]))))
        np.testing.assert_allclose(c[ix,g],coefficient,atol=1e-10,rtol=0)
    np.testing.assert_allclose(c[:,1:],0,atol=1e-14);np.testing.assert_array_equal(b0[1:],np.array([5.,0.,0.]))
    # Degenerate all-identical H has a unit rank-one Gram; ridge still defines a
    # qualified function. Positive-distance bandwidth fallback and floor explicit.
    assert K.kernel_bandwidth(np.zeros((3,34)))==1.
    assert K.kernel_bandwidth(np.array([[0.],[1e-5]]))==1e-3
    cc,bb,ss,rr=K.solve_head(np.ones_like(gram),yraw,w,selected)
    assert rr['maximum_spd_residual']<=1e-10 and np.isfinite(cc).all()
    # Saved fresh process traps fitting and RNA. Query subset uses the same saved
    # kernel anchors, scale and bandwidth; no query-batch fitting.
    singleton=dict(query,ids=query['ids'][:1],rows=query['rows'][:1]);np.testing.assert_allclose(K.predict(state,singleton,{}),actual[:1],atol=1e-14)
    np.savez(p/'state.npz',**a);dump(p/'meta.json',state['meta']);dump(p/'query.json',query)
    proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_motif_krr_check_v044b','--fresh',str(p)],cwd=ROOT,capture_output=True,timeout=15)
    (p/'fresh.log').write_bytes(proc.stdout+proc.stderr);assert proc.returncode==0,(proc.stdout+proc.stderr).decode(errors='replace')
    np.testing.assert_array_equal(actual,np.load(p/'pred.npy',allow_pickle=False))
    assert M.H.sha(Path(K.__file__))==sha
    return dict(status='PASS',model_sha256=sha,motif_model_sha256=msha,checker_sha256=M.H.sha(Path(__file__)),
        scientific_evidence=False,real_arrays_read=False,seconds=time.monotonic()-started,memory_before=mem,memory_after=memory(),
        independent_reference=dict(source_LOO_risks=expected_risks,selected_lambda=selected,query_prediction_error=float(np.max(np.abs(actual-pred))),
                                   sigma=ref['sigma'],normal_residual=ref['residual'],objective=ref['objective'],
                                   source_LOO_prediction_max_error=max(prediction_errors),observed_only_unscaled_coefficient_max_error=max(normal_errors)),
        pipeline=dict(source_fits=7,all_H_transforms_train_only_trapped=True,preprocess_RNA_trapped=True,held_RNA_fit_trapped=True,
                      query_RNA_trapped=True,all_source_LOO_risks_and_preprocessing_independently_recomputed=True,
                      full_motif_kernel_dimension=34,unit_amplitude=True,patient_entry_mask_weights=True,
                      constant_zero_and_unavailable_retained=True,singular_Gram_and_bandwidth_fallback_pass=True,
                      fresh_saved_no_fit_no_RNA_exact=True,query_subset_equal=True),
        limitations=['Finite invented numerical construction only; no scientific benefit or real release',
                     'Frozen motif candidate a005 and its earlier checks reused unchanged; no full rerun'],
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,BLAS_threads=1,worker_timeout_seconds=180))

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np
        from work.research_hub_20261016 import d407_motif_krr_reference_v044b as K
        def fail(*a,**kw):raise RuntimeError('saved query tried fitting or RNA')
        K.fit=K._fit_fixed=K.solve_head=K.kernel_bandwidth=K.M.fit=K.M._preprocess=K.M._centers=K.M._token_scaler=K.E.native=fail
        p=Path(sys.argv[2])
        with np.load(p/'state.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
        np.save(p/'pred.npy',K.predict(dict(arrays=a,meta=json.loads((p/'meta.json').read_text())),json.loads((p/'query.json').read_text()),{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='PASS' else 2
    p=ROOT/'work/d407_motif_krr_constructed_v044b'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_motif_krr_check_v044b','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(run.stdout+run.stderr);r=json.loads((p/'result.json').read_text());r['returncode']=run.returncode
    except subprocess.TimeoutExpired:r=dict(status='FAIL',error='180-second worker cap',returncode=3,scientific_evidence=False)
    r['output']=p.relative_to(ROOT).as_posix();dump(p/'receipt.json',r)
    print(json.dumps(dict(status=r['status'],output=r['output'],error=r.get('error'))));return r['returncode']

if __name__=='__main__':raise SystemExit(main())
