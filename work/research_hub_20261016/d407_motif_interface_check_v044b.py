"""Independent named-joint motif prototype checks on invented arrays only."""
import os,sys,time,json,subprocess,traceback,uuid
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def memory():
    from work.research_hub_20261016.d406_count_context_qualification_v041 import stdlib_memory
    m=stdlib_memory();assert m['available_bytes']>=2*1024**3,m
    assert m['private_bytes']<=3*1024**3,m
    return m

def make_fixture(M,p):
    import numpy as np
    rng=np.random.default_rng(3405);tokens=rng.normal(size=(7,2,5,8)).astype(np.float32)
    tokens[2:5]+=1.3;tokens[5:]+=5
    weights=rng.uniform(.01,1,(7,4));weights[0,:2]=0
    positions=rng.normal(size=(7,2));ids=['A0','A1','B0','B1','B2','Q0','Q1'];cases=['A']*2+['B']*3+['Q']*2
    for n,a in [('tokens',tokens),('weights',weights),('positions',positions)]:np.save(p/(n+'.npy'),a)
    bp=p/'bank.json';dump(bp,dict(status='H_ONLY_BANK_SEALED',ids=ids,cases=cases,**{n:dict(file=n+'.npy',sha256=M.H.sha(p/(n+'.npy'))) for n in ('tokens','weights','positions')}))
    fields=[]
    for c,rows,signal in [('A',[0,1],[0,4]),('B',[2,3,4],[2,7,1])]:
        y=np.column_stack((signal,np.full(len(rows),5.),np.zeros((len(rows),2))))
        mask=np.ones(y.shape,bool);mask[:,-1]=False
        if c=='B':mask[1,0]=False;y[1,0]=np.nan
        fields.append(dict(case=c,ids=tuple(ids[i] for i in rows),rows=rows,bank=str(bp),y=y,mask=mask))
    bank=M.H.Bank(str(bp));query=dict(case='Q',ids=ids[5:],rows=[5,6],bank=str(bp))
    return bank,fields,query

def collision(M):
    import numpy as np
    from types import SimpleNamespace
    D=M.H;E=M.E;G=M.G
    tokens=np.zeros((2,2,197,768));left=np.tile(np.r_[np.ones(7),np.zeros(7)],14)
    tokens[:,0,1:,0]=left;tokens[0,0,1:,1]=left;tokens[1,0,1:,1]=1-left
    w=np.ones(196)/196
    da=D.features(tokens[0],w,'scattering');db=D.features(tokens[1],w,'scattering')
    np.testing.assert_allclose(da,db,atol=1e-14,rtol=0)
    bank=SimpleNamespace(data=dict(tokens=tokens,weights=np.ones((2,196))))
    fs=[dict(case='A',ids=['A'],rows=[0]),dict(case='B',ids=['B'],rows=[1])]
    a,x=M._preprocess(bank,fs,'full_pooled');raw=M.raw_basis(bank,[0,1],a)
    difference=float(np.max(np.abs(raw[0]-raw[1])));assert difference>1e-3
    assert len(a['centers'])==4 and raw.shape==(2,35)
    # Existing actual F/G adapter has a constructive joint-channel separator.
    parts=E.unpack(E.initialize(768),768)
    for v in parts:v[:]=0
    parts[0][0,:2]=1.;parts[1][0]=1.;theta=E.pack(parts)
    mean=np.zeros((2,768));scale=np.ones((2,768));mean[0,:2]=.5;scale[0,:2]=.5
    fa=E.adapter(theta,tokens[0],w,mean,scale,np.zeros(2));fb=E.adapter(theta,tokens[1],w,mean,scale,np.zeros(2))
    assert abs(fa[0]-fb[0])>.2
    design=np.column_stack((np.array([fa[0],fb[0]]),np.ones(2)))
    native=np.array([4.,2.]);linear=np.linalg.solve(design,native)
    inverse=np.log(np.expm1(native));count=np.linalg.solve(design,inverse)
    np.testing.assert_allclose(design@linear,native,atol=1e-14)
    np.testing.assert_allclose(G.softplus(design@count),native,atol=1e-14)
    return dict(actual_D_scattering_max=float(np.max(np.abs(da-db))),motif_raw_separation=difference,
        actual_FG_adapter_separation=float(abs(fa[0]-fb[0])),K=4,basis_dimension=35,
        scope='Stored token API only; uniform weights, no upstream PCA; not encoder/image reachability',
        F_and_G_can_represent_both_native_means=True,exclusive_capability_claim=False)

def dense_clustering(M,bank,fields):
    import numpy as np
    projection=np.random.default_rng(405).choice([-1.,1.],size=(8,32))/np.sqrt(8)
    z=[];mass=[]
    for f in sorted(fields,key=lambda f:f['case']):
        for sid,row in sorted(zip(f['ids'],f['rows'])):
            t=np.asarray(bank.data['tokens'][row],float)[:,1:]@projection
            w=np.asarray(bank.data['weights'][row],float);w=w/w.sum()
            z.extend(t);mass.extend([w/(len(fields)*len(f['rows'])*2),np.full(len(w),1/(len(fields)*len(f['rows'])*2*len(w)))])
    z=np.concatenate(z);mass=np.concatenate(mass);mean=mass@z;var=np.maximum(mass@(z*z)-mean*mean,0)
    active=(np.ptp(z[mass>0],axis=0)>0)&(var>0);scale=np.maximum(np.sqrt(var),1e-3)
    am,asc,aa=M._token_scaler(bank,fields,projection)
    np.testing.assert_allclose(am,mean,atol=1e-14);np.testing.assert_allclose(asc,scale,atol=1e-14);np.testing.assert_array_equal(aa,active)
    z=(z-mean)/scale*active;eligible=z[mass>0];centers=[eligible[0]]
    for _ in range(3):
        dist=((eligible[:,None]-np.array(centers)[None])**2).sum(2).min(1);index=dist.argmax()
        if dist[index]<=0:break
        centers.append(eligible[index])
    c=np.array(centers)
    for _ in range(20):
        labels=((z[:,None]-c[None])**2).sum(2).argmin(1)
        for k in range(len(c)):
            weights=mass*(labels==k)
            if weights.sum()>0:c[k]=weights@z/weights.sum()
    actual,h=M._centers(bank,fields,projection,am,asc,aa)
    np.testing.assert_allclose(actual,c,atol=1e-13,rtol=0)
    nearest=np.sqrt(((eligible[:,None]-c[None])**2).sum(2).min(1));positive=nearest[nearest>0]
    expected=max(float(np.median(positive)),1e-3) if len(positive) else 1.
    np.testing.assert_allclose(h,expected,atol=1e-13,rtol=0)
    return dict(independent_dense_equal_patient_site_role_mass=True,twenty_weighted_Lloyd_updates=True,
        center_max_error=float(np.max(np.abs(actual-c))),bandwidth_error=abs(h-expected))

def head_checks(M,bank,fields):
    import numpy as np
    a,x=M._preprocess(bank,fields,'full_routed');D,fallback=M.expanded_design(x,a,'full_routed')
    y,w=M.E.native(fields);lam=1e-3;P=2;B,b0,r=M.solve_head(D,fallback,y,w,lam,P,x.shape[1])
    expected_weights=np.concatenate([f['mask']/(P*f['mask'].sum()) for f in fields])
    np.testing.assert_array_equal(w,expected_weights)
    expected_b0=np.zeros(y.shape[1]);np.divide((w*y).sum(0),w.sum(0),out=expected_b0,where=w.sum(0)>0)
    np.testing.assert_allclose(b0,expected_b0,atol=1e-14)
    np.testing.assert_allclose(np.sum(w*(y-b0),axis=0),0,atol=1e-14)
    refs=[];loss=0
    for g in range(y.shape[1]):
        A=D.T@(w[:,g,None]*D)+(lam/P)*np.eye(D.shape[1]);rhs=D.T@(w[:,g]*(y[:,g]-b0[g]))
        refs.append(np.linalg.solve(A,rhs));loss+=np.sum(w[:,g]*(b0[g]+D@B[:,g]-y[:,g])**2)
        assert np.linalg.eigvalsh(A)[0]>=lam/P-1e-12
    reference=np.column_stack(refs);np.testing.assert_allclose(B,reference,atol=1e-10,rtol=0)
    np.testing.assert_allclose(r['objective'],loss+(lam/P)*np.sum(B*B),atol=1e-12)
    np.testing.assert_allclose(B[:,1:],0,atol=1e-14);np.testing.assert_array_equal(b0[1:],np.array([5.,0.,0.]))
    assert r['unsupported_genes']==[3] and r['maximum_spd_residual']<=1e-10
    # Holding Delta fixed, b0 is defined by the native mean convention, not
    # incorrectly claimed jointly optimal with unrestricted residual coefficients.
    return dict(patient_entry_weights_exact=True,b0_native_weighted_mean_exact=True,
        independent_normal_equation_max=float(np.max(np.abs(reference-B))),residual=r['maximum_spd_residual'],
        constant5_and_zero_delta_exact=True,unavailable_gene_retained=True,head_dimension=D.shape[1])

def controls_and_nested(M,bank,fields,query,p):
    import numpy as np
    reports={};real_pre=M._preprocess;real_native=M.E.native;real_fixed=M._fit_fixed;real_predict=M._predict_rows;records=[]
    class RNATrap:
        def __array__(self,*a,**kw):raise AssertionError('H transform read RNA or mask')
    class RowsTrap:
        def __init__(self,array,allowed):self.array=array;self.allowed=set(allowed);self.shape=array.shape
        def __getitem__(self,index):
            assert isinstance(index,(int,np.integer)) and int(index) in self.allowed,('held H fit read',index)
            return self.array[index]
    def train_pre(b,fs,mode):
        source=b.data['tokens'];allowed=[r for f in fs for r in f['rows']]
        b.data['tokens']=RowsTrap(source,allowed)
        noRNA=[dict(f,y=RNATrap(),mask=RNATrap()) for f in fs]
        try:a,x=real_pre(b,noRNA,mode)
        finally:b.data['tokens']=source
        assert len(a['source_anchors'])==len(allowed)
        records.append((mode,[f['case'] for f in fs],{k:M.array_sha(a[k]) for k in ('token_mean','token_scale','centers','x_mean','x_scale','source_anchors')}))
        return a,x
    def source_fixed(b,fs,mode,lam):
        allowed={f['case'] for f in fs};previous=M.E.native
        def source_native(requested):
            assert {f['case'] for f in requested}<=allowed,'inner fitting read held RNA'
            return real_native(requested)
        M.E.native=source_native
        try:return real_fixed(b,fs,mode,lam)
        finally:M.E.native=previous
    def noRNA_predict(*args):
        previous=M.E.native
        def fail(*a,**kw):raise AssertionError('query operation read RNA')
        M.E.native=fail
        try:return real_predict(*args)
        finally:M.E.native=previous
    M._preprocess=train_pre;M._fit_fixed=source_fixed;M._predict_rows=noRNA_predict
    try:
        for mode in M.MODES:
            start=len(records);cfg=dict(mode=mode,panel=['signal','constant','zero','unavailable'])
            state,r=M.fit(fields,cfg);a=state['arrays'];pred=M.predict(state,query,{})
            assert state['meta']['panel']==cfg['panel'] and a['Delta'].shape[1]==4
            assert a['supported'].tolist()==[True,True,True,False]
            assert r['source_fits']==7 and len(records)-start==7
            folds=[v[1] for v in records[start:]];assert folds==[['B'],['A']]*3+[['A','B']]
            for selected in r['inner_selection']:
                for fold in selected['folds']:
                    train=[f for f in fields if f['case'] in fold['training_cases']]
                    ia,ir=M._fit_fixed(bank,train,mode,selected['lambda_value'])
                    assert fold['preprocessing_sha256']=={k:M.array_sha(ia[k]) for k in fold['preprocessing_sha256']}
                    held=next(f for f in fields if f['case']==fold['held_case'])
                    ip=M._predict_rows(bank,held['rows'],ia,mode);iy,iw=real_native([held])
                    np.testing.assert_allclose(fold['native_mse'],np.sum(iw*(ip-iy)**2),atol=1e-13)
            chosen=min(r['inner_selection'],key=lambda z:(z['native_patient_mean_risk'],-z['lambda_value']))['lambda_value']
            assert chosen==r['lambda_value']
            K=len(a['centers']);d=1+2*K if mode.startswith('abundance_context') else 1+2*K+K*(K+1)//2+K*K
            expected=d if mode.endswith('_pooled') else 2*d
            assert r['basis_dimension']==d and r['head_dimension']==expected and expected<=70
            # Query support uses saved source scale and softmin; independent map.
            x=M.normalized_basis(bank,[row for f in fields for row in f['rows']]+query['rows'],a);gate=M.support_weights(x,a)
            supports=[]
            for s,(lo,hi) in enumerate(zip(a['source_offsets'][:-1],a['source_offsets'][1:])):
                dist=((x[:,None,1:]-a['source_anchors'][None,lo:hi,1:])**2).sum(2)
                supports.append(np.sqrt(np.exp(-dist/a['radii'][s]**2).mean(1)))
            raw=np.column_stack((np.full(len(x),1e-6),*supports));np.testing.assert_allclose(gate,raw/raw.sum(1)[:,None],atol=1e-13)
            # Scaling raw positive local masses leaves normalized H features
            # unchanged; context remains uniform independently of local mass.
            from types import SimpleNamespace
            scaled=SimpleNamespace(data=dict(bank.data))
            scaled.data['weights']=np.asarray(bank.data['weights'])*7.3
            np.testing.assert_allclose(M.raw_basis(scaled,query['rows'],a),M.raw_basis(bank,query['rows'],a),atol=1e-14)
            singleton=dict(query,ids=query['ids'][:1],rows=query['rows'][:1])
            np.testing.assert_allclose(M.predict(state,singleton,{}),pred[:1],atol=1e-13)
            q=p/mode;q.mkdir();np.savez(q/'state.npz',**a);dump(q/'meta.json',state['meta']);dump(q/'query.json',query)
            proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_motif_interface_check_v044b','--fresh',str(q)],cwd=ROOT,capture_output=True,timeout=15)
            (q/'fresh.log').write_bytes(proc.stdout+proc.stderr);assert proc.returncode==0,(proc.stdout+proc.stderr).decode(errors='replace')
            np.testing.assert_array_equal(pred,np.load(q/'pred.npy',allow_pickle=False))
            reports[mode]=dict(K=K,basis_dimension=d,head_dimension=expected,source_fits=7,lambda_value=chosen,
                maximum_spd_residual=r['maximum_spd_residual'],train_only_H_trapped=True,inner_RNA_risk_independently_recomputed=True,
                H_transform_RNA_trapped=True,inner_fit_held_RNA_trapped=True,query_RNA_trapped=True,
                all_fitted_transform_hashes_reproduced=True,train_and_query_support_formula_equal=True,
                normalized_local_mass_scaling_invariant=True,query_subset_equal=True,fresh_saved_query_exact=True)
    finally:M._preprocess=real_pre;M._fit_fixed=real_fixed;M._predict_rows=real_predict;M.E.native=real_native
    return reports

def variable_K(M):
    import numpy as np
    from types import SimpleNamespace
    bank=SimpleNamespace(data=dict(tokens=np.zeros((2,2,5,8)),weights=np.ones((2,4))))
    fs=[dict(case='A',ids=['A0'],rows=[0]),dict(case='B',ids=['B0'],rows=[1])]
    a,x=M._preprocess(bank,fs,'full_routed');D,f=M.expanded_design(x,a,'full_routed')
    assert len(a['centers'])==1 and x.shape==(2,5) and D.shape==(2,10)
    assert not a['token_active'].any() and (a['radii']==1).all() and float(a['bandwidth'])==1
    np.testing.assert_allclose(M.support_weights(x,a),np.tile(np.array([1e-6,1,1])/(2+1e-6),(2,1)),atol=1e-15)
    return dict(K=1,basis_dimension=5,head_dimension=10,constant_channel_zero=True,degenerate_radii_and_bandwidth_fallback1=True)

def interface_joint(M):
    import numpy as np
    from types import SimpleNamespace
    # Same two-motif abundance and same context, different adjacency; the full
    # basis must retain the interface while abundance/context removal collides.
    projection=np.zeros((8,32));projection[:2,:2]=np.eye(2)
    centers=np.zeros((4,32));centers[:,:2]=np.array([[0,0],[0,1],[1,0],[1,1]])
    tokens=np.zeros((2,2,5,8));tokens[0,0,1:,:2]=np.array([[0,0],[0,0],[1,1],[1,1]])
    tokens[1,0,1:,:2]=np.array([[0,0],[1,1],[1,1],[0,0]])
    bank=SimpleNamespace(data=dict(tokens=tokens,weights=np.ones((2,4))))
    a=dict(projection=projection,centers=centers,token_mean=np.zeros(32),token_scale=np.ones(32),
           token_active=np.ones(32,bool),bandwidth=np.asarray(.1))
    raw=M.raw_basis(bank,[0,1],a)
    np.testing.assert_allclose(raw[0,:9],raw[1,:9],atol=1e-14)
    np.testing.assert_allclose(raw[0,19:],raw[1,19:],atol=1e-14)
    difference=float(np.max(np.abs(raw[0,9:19]-raw[1,9:19])))
    assert difference>.1
    return dict(abundance_context_equal=True,local_context_product_equal=True,interface_separation=difference,
                convention='symmetric upper triangle without doubling; each undirected grid edge once')

def perform(p):
    from work.research_hub_20261016 import d407_motif_interface_v044b as M
    sha=M.H.sha(Path(M.__file__));mem=memory();start=time.monotonic()
    bank,fields,query=make_fixture(M,p)
    result=dict(collision=collision(M),clustering=dense_clustering(M,bank,fields),head=head_checks(M,bank,fields))
    memory();result['controls']=controls_and_nested(M,bank,fields,query,p);result['variable_K']=variable_K(M)
    result['interface_joint']=interface_joint(M)
    assert M.H.sha(Path(M.__file__))==sha
    return dict(status='PASS',model_sha256=sha,checker_sha256=M.H.sha(Path(__file__)),scientific_evidence=False,
        real_arrays_read=False,seconds=time.monotonic()-start,memory_before=mem,memory_after=memory(),checks=result,
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,BLAS_threads=1,worker_timeout_seconds=180),
        limitations=['Invented finite interface checks only; no real benefit or release',
                    'Collision applies to uniform-weight stored tokens; existing F/G can resolve it',
                    'Nested source-LOO with one source cannot validate two-source gating interactions',
                    'Joint-token nonlinear compact generic is not implemented; four modes are finite removals'])

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np
        from work.research_hub_20261016 import d407_motif_interface_v044b as M
        def fail(*a,**kw):raise RuntimeError('saved-only inference attempted fitting/RNA')
        M.fit=M._fit_fixed=M._preprocess=M._token_scaler=M._centers=M.solve_head=M.E.native=fail
        p=Path(sys.argv[2]);meta=json.loads((p/'meta.json').read_text())
        with np.load(p/'state.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
        np.save(p/'pred.npy',M.predict(dict(arrays=a,meta=meta),json.loads((p/'query.json').read_text()),{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='PASS' else 2
    p=ROOT/'work/d407_motif_interface_constructed_v044b'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_motif_interface_check_v044b','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(run.stdout+run.stderr);r=json.loads((p/'result.json').read_text());r.update(returncode=run.returncode)
    except subprocess.TimeoutExpired:r=dict(status='FAIL',error='180-second worker cap',returncode=3,scientific_evidence=False)
    r['output']=p.relative_to(ROOT).as_posix();dump(p/'receipt.json',r)
    print(json.dumps(dict(status=r['status'],output=r['output'],error=r.get('error'))));return r['returncode']

if __name__=='__main__':raise SystemExit(main())
