"""Independent equivalence of the source-equivalent batch count backend.
Reuses immutable native-law/430-digit/public-H proofs; one invented cold fit.
"""
import os,sys,time,json,traceback,subprocess,uuid,math
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def same_detail(F,O):
    import numpy as np
    error={}
    for key in ('logP','a_gradient','b_gradient','W_gradient','variance_gradient','outer_posterior','local_posterior','rates'):
        np.testing.assert_allclose(F[key],O[key],atol=2e-10,rtol=2e-10,err_msg=key)
        error[key]=float(np.max(np.abs(np.asarray(F[key])-np.asarray(O[key]))))
    assert F['states']==O['states'] and F['numerics']['precision']==O['numerics']['precision']
    return error

def primitive_equivalence(F,O):
    import numpy as np
    rng=np.random.default_rng(5406);a=rng.uniform(.1,1,(2,2,4));b=np.array([.4,.6]);W=np.array([.7,.9])
    y=np.array([[0.,3.],[2.,0.]]);mask=np.array([[1,1],[1,0]],bool);v=np.array([.09,.04,.07,.03,.06,.08])
    rows=[]
    for mode in ('joint','poisson','no_nuisance'):
        variance=v.copy()
        if mode=='poisson':variance[:]=0.
        if mode=='no_nuisance':variance[-1]=0.
        rows.append(dict(mode=mode,variance='initial',errors=same_detail(F.likelihood_details(a,b,W,variance,y,mask,mode),O.likelihood_details(a,b,W,variance,y,mask,mode))))
    # Active variance at exactly zero and tiny POSITIVE values retains its actual
    # scalar precision path and all nonzero activation derivatives.
    for index in range(6):
        for val in (0.,1e-8,1e-40,1e-300):
            variance=v.copy();variance[index]=val
            rows.append(dict(mode='joint',variance_index=index,value=val,errors=same_detail(F.likelihood_details(a,b,W,variance,y,mask),O.likelihood_details(a,b,W,variance,y,mask))))
    # Posterior probabilities must follow CURRENT inputs, not cached E-step
    # assignments. Include both patient nodes and all32 local states.
    for shift in (0.,.37):
        aa=a+shift;bb=b+.2*shift;ww=W-.1*shift;yy=y.copy();yy[1,0]+=int(10*shift)
        old=O.likelihood_details(aa,bb,ww,v,yy,mask);fast=F.likelihood_details(aa,bb,ww,v,yy,mask)
        same_detail(fast,old)
        assert fast['outer_posterior'].shape==(3,) and fast['local_posterior'].shape==(3,2,32)
    signs=np.array(list(__import__('itertools').product((-1.,1.),repeat=5)))
    factor=1+signs[:,:4]*np.sqrt(v[1:5]);base=b[None,None,:]+np.einsum('igk,zk->izg',a,factor)
    relative=1+signs[:,4,None]*np.sqrt(v[5])*W;clean=np.where(mask,y,0.)
    stats=F.pair_statistics(a,b,W,v[1:5],v[5],mask,clean,signs,factor,base,relative,'joint',math.inf)
    pair_error=0.
    for stat in stats:
        assert len(stat['minus'])==len(stat['plus'])==16
        assert sorted(np.r_[stat['minus'],stat['plus']].tolist())==list(range(32))
        for pair,(minus,plus) in enumerate(zip(stat['minus'],stat['plus'])):
            bit=stat['bit'];other=np.arange(5)!=bit
            assert signs[minus,bit]==-1 and signs[plus,bit]==1
            np.testing.assert_array_equal(signs[minus,other],signs[plus,other])
            if bit<4:
                fac=factor[minus].copy();fac[bit]=1.
                baseline=(b[None,:]+np.einsum('igk,k->ig',a,fac))*relative[minus][None,:]
                inc=a[:,:,bit]*relative[minus][None,:]
            else:baseline=base[:,minus,:];inc=baseline*W
            for scale in (1-np.sqrt(v[0]),1.,1+np.sqrt(v[0])):
                reference=O.paired_score(baseline,inc,y,mask,scale,stat['variance'])[0]
                T=stat['T0'][:,pair]-scale*stat['A'][:,pair];B=stat['B0'][:,pair]-scale*stat['A'][:,pair]
                actual=.5*(B*T*O.tanhc(np.sqrt(stat['variance'])*T)-stat['C0'][:,pair])
                error=float(np.max(np.abs(reference-actual)));pair_error=max(pair_error,error)
                np.testing.assert_allclose(actual,reference,atol=2e-10,rtol=2e-10)
    return dict(rows=rows,current_all3S_all32local_posteriors=True,immutable_Decimal_precision_route_preserved=True,
                all5bits_all16pairs_all3patient_nodes=True,precomputed_pair_score_max_error=pair_error)

def fit_and_query(F,O,bank,fields,query,p):
    import numpy as np
    state,report=F.fit(fields,dict(mode='joint',panel=['signal','zero']))
    assert state is not None,'single fast fit returned no coherent numerical state'
    assert report['accepted_steps']<=100 and report['probe']['all_trials_completed'] and len(report['probe']['steps'])==12
    assert report['value_only_probe_evaluations']==12
    assert report['complete_evaluations_attempted']==report['complete_evaluations_failed']+report['complete_evaluations_returned_qualified']
    for row in report['evaluation_receipts']:
        if row['status']=='QUALIFIED':assert row['gradient_computed']==(row['role']!='OBJECTIVE_J_PROBE')
    old_problem=O.prepare_problem(bank,fields,'joint');fast_problem=F.prepare_problem(bank,fields,'joint');unit=np.array(report['unit'])
    old=O.evaluate(old_problem,unit);fast=F.evaluate(fast_problem,unit)
    np.testing.assert_allclose(old['g'],fast['g'],atol=2e-9,rtol=2e-9)
    np.testing.assert_allclose(report['selected_J'],old['J'],atol=2e-10,rtol=2e-10)
    maximum=0.
    for k,record in enumerate(report['probe']['steps']):
        expected=np.clip(unit-2*2.**(-k)*fast['g_J'],0,1)
        np.testing.assert_allclose(record['u'],expected,atol=1e-14,rtol=0)
        a=O.evaluate(old_problem,expected);b=F.evaluate(fast_problem,expected);c=F.evaluate_value(fast_problem,expected)
        assert c['gradient_computed'] is False and not {'g','g_J','g_R'}&set(c)
        for key in ('F','J','R'):
            np.testing.assert_allclose([b[key],c[key]],[a[key],a[key]],atol=2e-9,rtol=2e-9)
            maximum=max(maximum,abs(c[key]-a[key]))
        np.testing.assert_allclose(b['g'],a['g'],atol=2e-9,rtol=2e-9)
        assert c['numerics']['maximum_Decimal_precision']==b['numerics']['maximum_Decimal_precision']
        np.testing.assert_allclose(record['J'],c['J'],atol=2e-10,rtol=2e-10)
    assert not report['probe']['training_update']
    expected_status='QUALIFIED' if report['learning_complete'] and report['probe']['maximum_relative_selection_decrease']<=1e-4 else 'OPTIMIZATION_INCOMPLETE'
    assert report['status']==expected_status
    assert F.predict_Hfield is O.predict_Hfield and F.formation is O.formation and F.prepare_problem is O.prepare_problem
    tokens=np.asarray(bank.data['tokens'][query['rows']]);weights=np.asarray(bank.data['weights'][query['rows']])
    field=F.make_Hfield(roi_id=query['case'],ids=query['ids'],complete_ids=query['ids'],tokens=tokens,weights=weights,encoding=state['meta']['encoding_contract'])
    predicted=F.predict_Hfield(state,field);np.testing.assert_array_equal(predicted,O.predict_Hfield(state,field))
    np.savez(p/'state.npz',**state['arrays']);dump(p/'meta.json',state['meta']);dump(p/'query.json',query);dump(p/'fit_report.json',report)
    np.save(p/'query_tokens.npy',tokens);np.save(p/'query_weights.npy',weights)
    run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_native_program_fast_check_v044d','--fresh',str(p)],cwd=ROOT,capture_output=True,timeout=30)
    (p/'fresh.log').write_bytes(run.stdout+run.stderr);assert run.returncode==0,(run.stdout+run.stderr).decode(errors='replace')
    np.testing.assert_array_equal(predicted,np.load(p/'fresh_prediction.npy',allow_pickle=False))
    return dict(status=report['status'],stop_reason=report['stop_reason'],accepted_steps=report['accepted_steps'],
        full_evaluations=report['complete_evaluations_attempted'],full_gradient_evaluations=report['full_gradient_evaluations'],
        value_only_probe_evaluations=12,probe_J_maximum_decline=report['probe']['maximum_relative_selection_decrease'],
        same12point_value_full_old_JR_max_error=maximum,all_probe_gradients_unmodified_when_computed=True,
        saved_same_parameter_mean_exact=True,fresh_typed_H_no_bank_RNA_fit_exact=True,seconds=report['seconds'])

def perform(p):
    import torch
    torch.set_num_threads(1)
    from work.research_hub_20261016 import d407_native_program_v044d_fast as F
    from work.research_hub_20261016 import d407_native_program_v044d as O
    from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
    sha=O.H.sha(Path(F.__file__));oldsha=O.H.sha(Path(O.__file__));helper=O.H.sha(Path(O.B.__file__))
    assert oldsha=='252efb3251bfe9299c938c8024f8c195d5ed51817fa73e9eafd0c43ca0a68597'
    assert helper=='a0417202ed54d85927a209baf9c2d3c94ce54f1b82b57d94b8ef2fb544d24461'
    start=time.monotonic();mem=memory();bank,fields,query=setup_fixture(O,p)
    checks=dict(primitive=primitive_equivalence(F,O),all_parameter_modes=integrated_equivalence(F,O,bank,fields));memory()
    checks['single_actual_cold_fit']=fit_and_query(F,O,bank,fields,query,p)
    assert O.H.sha(Path(F.__file__))==sha and O.H.sha(Path(O.__file__))==oldsha and O.H.sha(Path(O.B.__file__))==helper
    return dict(status='PASS',model_sha256=sha,old_model_sha256=oldsha,bounded_helper_sha256=helper,checker_sha256=O.H.sha(Path(__file__)),
        checks=checks,scientific_evidence=False,real_arrays_read=False,seconds=time.monotonic()-start,memory_before=mem,memory_after=memory(),
        reused_full_math_receipt='work/d407_native_program_constructed_v044d/check_6923dceb28d2/receipt.json',
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,CPU_float64=True,BLAS_threads=1,worker_timeout_seconds=180),
        limitations=['Source-equivalent batching only; no scientific gain inferred',
            'Prior independent430digit/full-law proofs reused; tiny timing is not full-scale speed assurance',
            'Qualification remains finite directional algorithm evidence, not global optimality'])

def setup_fixture(O,p):
    import numpy as np
    from work.research_hub_20261016.d407_scene_transfer_check_v044c import fixture
    bank,original,query=fixture(O.S,p);fields=[]
    for field in original:
        f=dict(field,y=field['y'][:,:2].copy(),mask=field['mask'][:,:2].copy());f['y'][:,1]=0.;fields.append(f)
    fields[0]['mask'][0]=False
    return bank,fields,query

def integrated_equivalence(F,O,bank,fields):
    import numpy as np
    reports={};rng=np.random.default_rng(601)
    for mode in O.MODES:
        old=O.prepare_problem(bank,fields,mode);fast=F.prepare_problem(bank,fields,mode)
        s=old['parameters'];ix=s['active'];u=(s['initial'][ix]-s['lower'][ix])/(s['upper'][ix]-s['lower'][ix])
        mode_errors=[]
        for unit in (u,np.clip(u+rng.normal(scale=.003,size=len(u)),0,1)):
            begin=time.perf_counter();a=O.evaluate(old,unit);old_seconds=time.perf_counter()-begin
            begin=time.perf_counter();b=F.evaluate(fast,unit);fast_seconds=time.perf_counter()-begin
            for key in ('F','J','R','g','g_J','g_R','theta'):
                np.testing.assert_allclose(b[key],a[key],atol=2e-9,rtol=2e-9,err_msg=mode+' '+key)
            mode_errors.append(dict(J=abs(a['J']-b['J']),R=abs(a['R']-b['R']),all_parameter_gradient_max=float(np.max(np.abs(a['g']-b['g']))),
                                   old_seconds=old_seconds,fast_seconds=fast_seconds))
        reports[mode]=dict(parameters=len(ix),points=mode_errors)
    return reports

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np,torch
        torch.set_num_threads(1)
        from work.research_hub_20261016 import d407_native_program_v044d_fast as F
        from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
        memory();O=F.P;p=Path(sys.argv[2]);meta=json.loads((p/'meta.json').read_text());query=json.loads((p/'query.json').read_text())
        with np.load(p/'state.npz',allow_pickle=False) as loaded:arrays={k:loaded[k] for k in loaded.files}
        field=F.make_Hfield(roi_id=query['case'],ids=query['ids'],complete_ids=query['ids'],tokens=np.load(p/'query_tokens.npy',allow_pickle=False),weights=np.load(p/'query_weights.npy',allow_pickle=False),encoding=meta['encoding_contract'])
        def fail(*a,**kw):raise RuntimeError('fast pure H mean attempted source bank/RNA/fit/posterior')
        F.fit=F.evaluate=F.evaluate_value=F.likelihood_details=F.CountMarginal=O.fit=O.evaluate=O.likelihood_details=O.patient_marginal=O.CountMarginal=O.H.rows=O.H.Bank=O.H.sha=O.E.native=O.S._scaler=fail
        np.save(p/'fresh_prediction.npy',F.predict_Hfield(dict(arrays=arrays,meta=meta),field));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='PASS' else 2
    p=ROOT/'work/d407_native_program_fast_constructed_v044d'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_native_program_fast_check_v044d','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(run.stdout+run.stderr);r=json.loads((p/'result.json').read_text());r['returncode']=run.returncode
    except subprocess.TimeoutExpired:r=dict(status='FAIL',error='180second worker cap',returncode=3,scientific_evidence=False)
    r['output']=p.relative_to(ROOT).as_posix();dump(p/'receipt.json',r);print(json.dumps(dict(status=r['status'],output=r['output'],error=r.get('error'))));return r['returncode']

if __name__=='__main__':raise SystemExit(main())
