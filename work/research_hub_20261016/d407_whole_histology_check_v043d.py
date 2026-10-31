"""Invented whole-H graph/native/save-query contracts; no real input reads."""
import os,sys,json,subprocess,time,traceback,uuid
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from work.research_hub_20261016 import d407_whole_histology_v043d as M
HERE=Path(__file__).resolve().parent

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def check(directory):
    import numpy as np
    rng=np.random.default_rng(405);checks=[]
    from work.research_hub_20261016 import d407_whole_histology_v043d_run01 as OLD
    old_hash=M.sha(Path(OLD.__file__))
    assert old_hash=='265d1cb3f8b86e341c5ae8364b7ddeeebcda48b7fb3491455d1b7d06d045ba72'
    full=rng.normal(size=(2,197,768)).astype(np.float32);fullw=rng.uniform(.01,1,size=196)
    began=time.perf_counter();oldfeature=OLD.features(full,fullw,'scattering');old_seconds=time.perf_counter()-began
    began=time.perf_counter();newfeature=M.features(full,fullw,'scattering');new_seconds=time.perf_counter()-began
    maxdiff=float(np.max(np.abs(oldfeature-newfeature)));assert maxdiff<1e-10
    normalized=fullw/fullw.sum();ii,jj=M.edges(14);adj=np.zeros((196,196));adj[ii,jj]=np.sqrt(normalized[ii]*normalized[jj]);adj+=adj.T
    dense=np.eye(196)-(np.diag(adj.sum(1))-adj)/(2*adj.sum(1).max())
    np.testing.assert_allclose(M.diffusion(full[0,1:].astype(float),normalized),dense@full[0,1:].astype(float),atol=1e-12,rtol=1e-12)
    benchmark=dict(shape=[2,197,768],old_seconds=old_seconds,new_seconds=new_seconds,speedup=old_seconds/new_seconds,max_feature_difference=maxdiff,old_source_sha256=old_hash)
    checks.append('actual196x768 invented shape old-source/features and independent denseP equality; vectorized timing')
    w=np.array([.1,.2,.3,.4]);z=rng.normal(size=(4,3));i,j=M.edges(2);adj=np.zeros((4,4));adj[i,j]=np.sqrt(w[i]*w[j]);adj+=adj.T;lap=np.diag(adj.sum(1))-adj;p=np.eye(4)-lap/(2*adj.sum(1).max())
    assert np.linalg.eigvalsh(p).min()>-1e-12 and np.linalg.eigvalsh(p).max()<=1+1e-12
    np.testing.assert_allclose(M.diffusion(z,w),p@z,atol=1e-12)
    expected=[z-p@z,p@z-p@p@z,p@p@z-p@p@p@p@z]
    for a,b in zip(M.filters(z,w),expected):np.testing.assert_allclose(a,b,atol=1e-12)
    checker=np.array([[1.],[-1.],[-1.],[1.]])
    assert np.linalg.norm(M.filters(checker,np.full(4,.25))[0])>1
    assert max(np.max(np.abs(v)) for v in M.filters(np.ones((4,2)),w))<1e-12
    checks.append('sparse diffusion equals independent dense PSD contraction; filters/constants/checkerboard')
    tokens=rng.normal(size=(9,2,5,3)).astype(np.float32);weights=rng.uniform(.1,1,size=(9,4));positions=rng.normal(size=(9,2))
    for name,a in [('tokens',tokens),('weights',weights),('positions',positions)]:np.save(directory/(name+'.npy'),a)
    ids=[c+'_'+str(k) for c in ('A','B','Q') for k in range(3)];cases=[c for c in ('A','B','Q') for k in range(3)]
    manifest=dict(status='H_ONLY_BANK_SEALED',ids=ids,cases=cases,**{name:dict(file=name+'.npy',sha256=M.sha(directory/(name+'.npy'))) for name in ('tokens','weights','positions')})
    bp=directory/'bank.json';dump(bp,manifest)
    # Deterministic H descriptors survive Bank objects; learned mean/scale are
    # still recalculated separately on every actual inner/final fit below.
    from work.research_hub_20261016 import d407_whole_histology_v043d_run02 as PREVIOUS
    probe=M.Bank(str(bp))
    for gm in M.MODES:
        d=len(probe.feature(0,gm));mm=np.linspace(-.1,.1,d);ss=np.linspace(.8,1.2,d)
        oldgram=PREVIOUS.gram(probe,[0,2,4],[1,3,5],gm,mm,ss);newgram=M.gram(probe,[0,2,4],[1,3,5],gm,mm,ss)
        np.testing.assert_allclose(newgram,oldgram,atol=1e-10,rtol=1e-10)
        selfgram=M.gram(probe,[0,2,4],[0,2,4],gm,mm,ss)
        assert np.array_equal(np.diag(selfgram),np.zeros(3))
    checks.append('blocked BLAS Gram matches preserved run02 pairwise distances for all modes; diagonal exactzero')
    first=M.Bank(str(bp));fv=first.feature(0,'scattering');second=M.Bank(str(bp))
    assert second.feature(0,'scattering') is fv
    from work.research_hub_20261016 import d407_whole_histology_runner_v043d as W
    reuse=dict(manifest,variant='ORIGINAL14_FULL197_WEIGHTED_SCATTERING_V043D',cases=['A1']*3+['B1']*3+['D1']*3,counts_read=False,parameters_unchanged=True,original14_state_sha256='invented_original_image_only',context_weights='UNIFORM_196_IMAGE_GRID',local_weights='PROVIDER_NORMALIZED_196',grid='ROWMAJOR_14x14',CLS='SEPARATE_FIRST_TOKEN',provider_provenance=[dict(case_id=c,members=[]) for c in W.CASES])
    rp=directory/'reuse_bank.json';dump(rp,reuse)
    reusecard=dict(variant=reuse['variant'],ids={c:ids[j*3:j*3+3] for j,c in enumerate(W.CASES)},precomputed_H_bank=dict(path=rp.relative_to(ROOT).as_posix(),sha256=M.sha(rp),original14_state_sha256='invented_original_image_only'))
    outcome=W.verify_bank_reuse(reusecard,constructed=True);assert outcome['producer_reexecuted'] is False
    import copy
    for key in ('state','ids','sha'):
        bad=copy.deepcopy(reusecard)
        if key=='state':bad['precomputed_H_bank']['original14_state_sha256']='wrong'
        elif key=='ids':bad['ids']['A1']=list(reversed(bad['ids']['A1']))
        else:bad['precomputed_H_bank']['sha256']='0'*64
        try:W.verify_bank_reuse(bad,constructed=True)
        except ValueError:pass
        else:raise AssertionError('reuse identity failure accepted '+key)
    checks.append('H-only process descriptor cache reused; exact sealed bank/member/state/IDs validation and negative checks')
    fields=[]
    for c in ('A','B'):
        rr=[i for i,v in enumerate(cases) if v==c];y=np.array([[0.,1.,0.],[2.,np.nan,0.],[3.,0.,0.]])+ (np.array([1.,2.,0.]) if c=='B' else 0)
        fields.append(dict(case=c,ids=tuple(ids[i] for i in rr),rows=rr,bank=str(bp),y=y,mask=np.array([[1,1,1],[1,0,1],[1,1,1]],bool)))
    h=dict(case='Q',ids=tuple(ids[6:]),rows=[6,7,8],bank=str(bp))
    widths={};reports={};calls=[];original=M.fit_once
    def spy(fs,cfg):
        ss,rr=original(fs,cfg);bank=M.Bank(fs[0]['bank']);mean=sum(sum(bank.feature(i,cfg['mode']) for i in f['rows'])/len(f['rows']) for f in fs)/len(fs)
        np.testing.assert_allclose(ss['arrays']['mean'],mean,atol=1e-12);calls.append([f['case'] for f in fs]);return ss,rr
    M.fit_once=spy
    for mode in M.MODES:
        start=len(calls);state,report=M.fit(fields,dict(mode=mode,panel=['g1','g2','zero'],seed=405))
        assert report['status']=='QUALIFIED' and calls[start:]==[['B'],['A']]*3+[['A','B']]
        pred=M.predict(state,h,{})
        assert np.isfinite(pred).all() and (pred>=0).all() and np.array_equal(pred[:,2],np.zeros(3))
        bad=dict(h,y=np.zeros((3,3)))
        try:M.predict(state,bad,{})
        except ValueError:pass
        else:raise AssertionError('query targets accepted')
        try:M.predict(state,{k:v for k,v in fields[0].items() if k not in ('y','mask')},{})
        except ValueError:pass
        else:raise AssertionError('trainpatient accepted')
        # Independent full primal on Gaussian eigenfeatures with identical fixed baseline.
        bank=M.Bank(str(bp));rows=[0,1,2,3,4,5];dist=M.gram(bank,rows,rows,mode,state['arrays']['mean'],state['arrays']['scale']);k=np.exp(-dist/(2*state['meta']['bandwidth']));eig,v=np.linalg.eigh(k);phi=v*np.sqrt(np.maximum(eig,0))
        yy=np.concatenate([np.where(f['mask'],f['y'],0) for f in fields]);ww=np.concatenate([f['mask'].astype(float)/(2*f['mask'].sum()) for f in fields]);eps=report['epsilon']
        for g in range(3):
            beta=np.linalg.solve(phi.T@(ww[:,g,None]*phi)+eps*np.eye(6),phi.T@(ww[:,g]*(yy[:,g]-state['arrays']['baseline'][g])))
            np.testing.assert_allclose(k@state['arrays']['alpha'][:,g],phi@beta,atol=2e-10)
        md=directory/mode;md.mkdir();np.savez(md/'state.npz',**state['arrays']);dump(md/'meta.json',state['meta']);dump(md/'query.json',{k:(list(v) if isinstance(v,tuple) else v) for k,v in h.items()})
        proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_whole_histology_check_v043d','--fresh',str(md)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=10);(md/'fresh.log').write_bytes(proc.stdout);assert proc.returncode==0,proc.stdout.decode(errors='replace')
        assert np.array_equal(np.load(md/'pred.npy',allow_pickle=False),pred)
        widths[mode]=report['feature_width'];reports[mode]=dict(status=report['status'],maximum_gap_ratio=report['maximum_gap_ratio'],selected_fraction=report['selected_fraction'])
    assert widths['scattering']==18*3 and widths['removal']==12*3 and widths['moment']==6*3 and widths['flattened']==2*5*3
    checks.extend(['all five modes actual innerpatient scaling scope', 'native dual vs independent eigenfeature ridge including zeros/masks', 'H-only query rejects targets and fitting patients', 'all five saved fresh-query predictions bit-identical; no fitting symbols available'])
    return dict(status='CONSTRUCTED_ONLY_PASS',scientific_evidence=False,real_arrays_read=False,checks=checks,widths=widths,modes=reports,benchmark=benchmark,source_sha256=M.sha(Path(M.__file__)))

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np
        p=Path(sys.argv[2]);M.fit=M.fit_once=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('fit forbidden'))
        with np.load(p/'state.npz',allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
        meta=json.loads((p/'meta.json').read_text());h=json.loads((p/'query.json').read_text());np.save(p/'pred.npy',M.predict(dict(arrays=arrays,meta=meta),h,{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=check(p)
        except BaseException as e:r=dict(status='CONSTRUCTED_FAILED',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='CONSTRUCTED_ONLY_PASS' else 2
    p=ROOT/'work'/'d407_whole_histology_constructed_v043d'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    start=time.monotonic();proc=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_whole_histology_check_v043d','--worker',str(p)],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60);(p/'worker.log').write_bytes(proc.stdout)
    r=json.loads((p/'result.json').read_text());r.update(output=str(p.relative_to(ROOT)),seconds=time.monotonic()-start,returncode=proc.returncode);dump(p/'receipt.json',r);print(json.dumps(r));return proc.returncode
if __name__=='__main__':raise SystemExit(main())
