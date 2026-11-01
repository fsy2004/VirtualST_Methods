"""Independent source-only closed mask-group RRR checker, not an execution lease.

All numerical work/imports are inside perform after exact parent pin admission.
Frozen V2.3 checker/source are unchanged. No real inputs or past scores are read.
"""
import copy
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
MODULE='work.research_hub_20261016.d407_rank_response_v045'
OLD_CHECK='work.research_hub_20261016.d407_kernel_response_check_v045'
CONTRACT_SHA='bd943b4673f88e93ce0e6d3b610e580d2f10a4c8b540381c0bd4fd14d5fee700'


def demand(value,message):
    if not value:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class UnitBudget:
    def check(self,qualification=False,allocate=0):
        demand(allocate>=0,'nonnegative allocation')


def fields_fixture(np,O):
    fields,z=O.fixtures(np)
    # Unlike the old checker, successful inner paths require each donor to
    # support every gene. The old unsupported pattern is separately challenged.
    fields=copy.deepcopy(fields)
    fields[0]['mask'][:,2]=True;fields[0]['y'][:,2]=np.arange(36)%5
    fields[0]['mask'][1,3]=False;fields[0]['y'][1,3]=np.nan
    return fields,z


def prepared_fixture(np,M,O,fields=None,z=None):
    if fields is None:
        fields,z=fields_fixture(np,O)
    bank=O.fake_bank(np,fields)
    # Deliberately mock only the expensive H transform; the real public fold
    # prepares its native masks, groups and weights. Disclosed as a small seam.
    with patch.object(M.TK,'preprocess',return_value=({},z,{'INVENTED_IDENTITY_BASIS':True})):
        prepared=M.prepare_fold(bank,fields,UnitBudget())
    return prepared,fields,z,bank


def qr_rank_oracle(np,prepared,genes,mode,lam,label):
    """Explicit nuisance projection + augmented-design QR, NOT Cholesky oracle."""
    take=prepared['mask'][:,genes[0]];x=prepared['z'][take];y=prepared['y'][take][:,genes]
    w=prepared['weights'][take];patient=prepared['patient'][take]
    nuisance=np.ones((len(x),1)) if mode=='pooled' else np.column_stack([patient==p for p in sorted(set(patient.tolist()))]).astype(float)
    root=np.sqrt(w);weighted_n=root[:,None]*nuisance
    qn=np.linalg.qr(weighted_n,mode='reduced')[0]
    xx=root[:,None]*x;yy=root[:,None]*y
    xx=xx-qn@(qn.T@xx);yy=yy-qn@(qn.T@yy)
    d=x.shape[1];design=np.vstack((xx,math.sqrt(lam/256)*np.eye(d)))
    target=np.vstack((yy,np.zeros((d,len(genes)))))
    if d:
        q,r=np.linalg.qr(design,mode='reduced');response=q.T@target
        u,s,vt=np.linalg.svd(response,full_matrices=False)
        bound=len(s) if label=='FULL' else min(int(label),len(s))
        B=np.linalg.solve(r,(u[:,:bound]*s[:bound])@vt[:bound])
        optimum=float((target*target).sum()-s[:bound]@s[:bound])
    else:
        B=np.empty((0,len(genes)));s=np.empty(0);bound=0;optimum=float((target*target).sum())
    error=design@B-target
    return dict(B=B,J=float((error*error).sum()),certificate=optimum,s=s,
        A=design.T@design,T=design.T@target,J0=float((target*target).sum()))


def native_value(np,prepared,B,mode,lam,O):
    # Reconstruct source fields solely from this invented prepared payload,
    # then use the frozen independent explicit nuisance oracle (no solver calls).
    fields=[]
    for p in range(prepared['patients']):
        take=np.flatnonzero(prepared['patient']==p)
        fields.append(dict(rows=take.tolist(),y=prepared['y'][take],mask=prepared['mask'][take]))
    out=[]
    for g in range(256):
        v=O.nuisance_oracle(np,prepared['z'],fields,g,mode=='pooled',B[:,g])
        # Original oracle uses .01/256; replace this explicit known ridge term.
        v['F']+=(lam-.01)/256*float(B[:,g]@B[:,g])
        v['gradient']+=2*(lam-.01)/256*B[:,g]
        out.append(v)
    return math.fsum(v['F'] for v in out),np.column_stack([v['gradient'] for v in out]),np.array([v['alpha'] for v in out])


def grouping_and_rank_checks(np,M,O):
    prepared,fields,z,bank=prepared_fixture(np,M,O)
    expected={}
    for g in range(256):
        expected.setdefault(prepared['mask'][:,g].tobytes(),[]).append(g)
    demand([a.tolist() for a in prepared['groups']]==list(expected.values()),'exact ordered masks group genes without dropping zeros')
    demand(prepared['denominators']==[int(f['mask'].sum()) for f in fields],'Np ALL panel observed entries')
    for p,f in enumerate(fields):
        demand(np.all(prepared['weights'][p*36:(p+1)*36]==1/(2*f['mask'].sum())),'unrenormalized native entry weights')
    for mode in ('FE','pooled'):
        systems=M.build_group_system(prepared,mode,.01,UnitBudget())
        path,decomps=M.closed_rank_path(systems,UnitBudget())
        demand([e['label'] for e in path]==[0,1,2,4,8,12,16,24,'FULL'],'all nine nominal labels retained')
        for label in (0,1,'FULL'):
            operator=next(e['operator'] for e in path if e['label']==label)
            certificate=0.
            for system in systems:
                genes=system['genes'];truth=qr_rank_oracle(np,prepared,genes,mode,.01,label)
                demand(np.allclose(system['A'],truth['A'],rtol=1e-11,atol=1e-12),'native nuisance QR versus A')
                demand(np.allclose(system['T'],truth['T'],rtol=1e-10,atol=1e-12),'native nuisance QR versus T')
                demand(math.isclose(system['J0'],truth['J0'],rel_tol=1e-11,abs_tol=1e-11),'profiled native constant')
                demand(np.allclose(operator['B'][:,genes],truth['B'],rtol=1e-7,atol=1e-8),'closed weighted rank solution versus independent augmented QR')
                certificate+=truth['certificate']
            J,D,alpha=native_value(np,prepared,operator['B'],mode,.01,O)
            demand(math.isclose(J,certificate,rel_tol=1e-10,abs_tol=1e-10),'global constrained optimum summed certificate')
            demand(np.allclose(alpha,operator['alpha'],rtol=1e-10,atol=1e-10),'declared FE equal-donor/pooled endpoint anchor')
            got=M.qualify_operator(operator,systems,UnitBudget())
            demand(math.isclose(got['J'],J,rel_tol=1e-10,abs_tol=1e-10),'qualification direct native objective')
        for entry in path:
            if entry['duplicate_of'] is not None:
                previous=next(e for e in path if e['label']==entry['duplicate_of'])
                demand(entry['operator'] is previous['operator'],'structural duplicates reuse exact operator, no numerical near-duplicate merge')
        ridge=M.closed_ridge_path(prepared,mode,UnitBudget())
        demand([e['label'] for e in ridge]==[.0001,.0003,.001,.003,.01,.03,.1,.3,1.],'nine fixed ridge labels')
        for entry in (ridge[0],ridge[4],ridge[-1]):
            lam=entry['label'];op=entry['operator']
            J,D,alpha=native_value(np,prepared,op['B'],mode,lam,O)
            demand(np.linalg.norm(D)<1e-8,'ordinary full-B gradient, not factor-only certificate')
            for system in entry['systems']:
                g=system['genes'];truth=qr_rank_oracle(np,prepared,g,mode,lam,'FULL')
                demand(np.allclose(op['B'][:,g],truth['B'],rtol=1e-8,atol=1e-8),'ridge paths versus independent augmented LS')
    return ['exact_mask_groups_including_observed_zero','native_ALLentry_denominators',
        'weighted_augmented_QR_independent_rank_oracle','group_and_global_completed_square_certificate',
        'native_FE_pooled_anchors','nine_rank_and_nine_ridge_labels','structural_exact_duplicate_reuse']


def analytic_system(np):
    # Chosen Cholesky is nonsymmetric: inverse-vs-inverse-transpose errors fail.
    L=np.array([[2.,0.],[1.,1.]]);A=L@L.T;T=L@np.diag([3.,1.])
    # Realize A/T/J0 by an augmented design, with positive fixed ridge.
    penalty=.01/256;X=np.linalg.cholesky(A-penalty*np.eye(2)).T
    Y=np.linalg.solve(X.T,T);J0=float((Y*Y).sum())
    return dict(genes=np.array([0,1]),mask=np.ones(2,bool),X=X,Y=Y,d=np.ones(2),
        A=A,T=T,J0=J0,means=[(np.zeros(2),np.zeros(2))],penalty=penalty,lambda_value=.01)


def analytic_and_false_stationary_checks(np,M):
    system=analytic_system(np);dc=M.decompose_group(system,UnitBudget())
    demand(np.allclose(dc['M'],np.diag([3.,1.]),atol=1e-12),'M=L^-1 T orientation')
    rankone=M.operator_from_decompositions([system],[dc],1)
    want=np.array([[1.5,0.],[0.,0.]])
    demand(np.allclose(rankone['B'][:,:2],want,atol=1e-12),'B=L^-T M_r not L^-1 M_r')
    D=2*(system['A']@want-system['T']);group=rankone['groups'][0]
    demand(np.linalg.norm(D)>1. and np.linalg.norm(D@group['Q'])<1e-12 and np.linalg.norm(D.T@group['F'])<1e-12,'rank optimum has nonzero fullB gradient but both factor gradients zero')
    got=M.qualify_operator(rankone,[system],UnitBudget())
    demand(math.isclose(got['J'],system['J0']-9.,rel_tol=1e-11,abs_tol=1e-11),'analytic global rank1 optimum')
    # A forged zero factor is a stationary saddle of factorization, not optimum.
    false=copy.deepcopy(rankone);false['B'][:]=0.;false['groups'][0]['F'][:]=0.;false['groups'][0]['Q'][:]=0.
    try:
        M.qualify_operator(false,[system],UnitBudget())
    except M.K.Incomplete:
        pass
    else:
        raise AssertionError('zero-factor false stationarity must fail global optimum certificate')
    # Tiny genuine positive singular value is preserved, not allclose-deduped.
    tiny=dict(system,A=np.eye(2),T=np.diag([3.,1e-18]))
    td=M.decompose_group(tiny,UnitBudget())
    one=M.operator_from_decompositions([tiny],[td],1)
    two=M.operator_from_decompositions([tiny],[td],2)
    demand(two['groups'][0]['active_rank']==2 and two['B'][1,1]>0.,'tiny positive singular mode retained')
    demand(one['signature']!=two['signature'],'allclose operators are not structural duplicates')
    empty=dict(system,A=np.empty((0,0)),T=np.empty((0,2)),X=np.empty((2,0)),Y=np.array([[1.,2.],[3.,4.]]),J0=30.,means=[(np.empty(0),np.zeros(2))])
    ep,ed=M.closed_rank_path([empty],UnitBudget())
    demand(all(e['operator']['B'].shape==(0,256) for e in ep),'rho0 legal empty operator')
    return ['nonsymmetric_Cholesky_orientation_analytic','nonzero_full_gradient_at_rank_optimum',
        'zero_factor_false_stationary_rejected','true_tiny_positive_not_allclose_zero','rho0_empty_rank_path']


def joint_probe_checks(np,M,O):
    prepared,fields,z,bank=prepared_fixture(np,M,O)
    systems=M.build_group_system(prepared,'FE',.01,UnitBudget())
    path,_=M.closed_rank_path(systems,UnitBudget());op=next(e['operator'] for e in path if e['label']==1)
    actual=[];original=M._evaluate
    def observe(systems,B):
        answer=original(systems,B)
        if B.shape==(3,256):
            actual.append((B.copy(),answer[0],answer[1].copy()))
        return answer
    with patch.object(M,'_evaluate',side_effect=observe):
        receipt=M.qualify_operator(op,systems,UnitBudget())
    J,D,alpha=native_value(np,prepared,op['B'],'FE',.01,O)
    demand(np.allclose(actual[0][2],D,rtol=1e-8,atol=1e-11),'joint factor direction begins with independently checked native gradient')
    # Use captured identical float64 D after separately checking the derivative,
    # allowing exact bitwise assertions on the ACTUAL probe entry matrices.
    D=actual[0][2];theta2=0.;g2=0.;directions=[]
    for group in op['groups']:
        F,Q=group['F'],group['Q'];dg=D[:,group['genes']]
        dF=dg@Q;dQ=dg.T@F;directions.append((dF,dQ))
        theta2+=float((F*F).sum()+(Q*Q).sum());g2+=float((dF*dF).sum()+(dQ*dQ).sum())
    ratio=math.sqrt(g2)/max(1.,math.sqrt(theta2))
    demand(math.isclose(receipt['relative_gradient_norm'],ratio,rel_tol=1e-12,abs_tol=1e-15),'joint ALLGROUP factor gradient normalization')
    demand(len(receipt['probes'])==12 and len(actual[-12:])==12,'all12 full objective probes')
    for k,(p,(got,_,_)) in enumerate(zip(receipt['probes'],actual[-12:])):
        step=256*2.**(-k);candidate=np.zeros_like(op['B'])
        for group,(dF,dQ) in zip(op['groups'],directions):
            candidate[:,group['genes']]=(group['F']-step*dF)@(group['Q']-step*dQ).T
            demand(np.linalg.matrix_rank(candidate[:,group['genes']],tol=1e-8)<=group['bound'],'factor probe stays group-rank feasible')
        demand(np.array_equal(candidate,got),'ACTUAL all-group simultaneous unnormalized canonical-factor probe')
        truth=native_value(np,prepared,candidate,'FE',.01,O)[0]
        demand(p['step']==step and math.isclose(p['J'],truth,rel_tol=1e-10,abs_tol=1e-10),'probe complete native ridge objective independently reevaluated')
    # Keeping the correct B does not permit falsely reporting zero canonical
    # factors and hence vacuous gradients/probes.
    forged=copy.deepcopy(op)
    for group in forged['groups']:
        group['F'][:]=0.;group['Q'][:]=0.
    try:
        M.qualify_operator(forged,systems,UnitBudget())
    except M.K.Incomplete:
        pass
    else:
        raise AssertionError('qualification factors must reconstruct SAME authoritative B')
    # Reciprocal scaling preserves B but changes probe geometry, so reject it.
    forged=copy.deepcopy(op)
    for group in forged['groups']:
        group['F']*=2.;group['Q']/=2.
    try:
        M.qualify_operator(forged,systems,UnitBudget())
    except M.K.Incomplete:
        pass
    else:
        raise AssertionError('noncanonical reciprocal factor rescaling must fail')
    return ['joint_ALLGROUP_factor_gradient_and_12_actual_probes','independent_native_probe_objectives',
        'same_B_zero_factor_forgery_rejected','reciprocal_factor_rescaling_rejected']


def inner_equivalence_and_support_checks(np,M,O):
    fields,z=fields_fixture(np,O);groupings=[]
    for p in range(2):
        field=fields[p];localz=z[field['rows']];remapped=dict(field,rows=list(range(36)))
        bank=O.fake_bank(np,[remapped])
        with patch.object(M.TK,'preprocess',return_value=({},localz,{})):
            prep=M.prepare_fold(bank,[remapped],UnitBudget())
        groupings.append([g.tolist() for g in prep['groups']])
        fe=M.build_group_system(prep,'FE',.01,UnitBudget());pooled=M.build_group_system(prep,'pooled',.01,UnitBudget())
        for a,b in zip(fe,pooled):
            for name in ('A','T','X','Y','d'):
                demand(np.array_equal(a[name],b[name]),'one-source FE/pooled identical arithmetic '+name)
        cp,_=M.closed_rank_path(fe,UnitBudget());pp,_=M.closed_rank_path(pooled,UnitBudget())
        for a,b in zip(cp,pp):
            demand(np.array_equal(a['operator']['B'],b['operator']['B']) and np.array_equal(a['operator']['alpha'],b['operator']['alpha']),'one-source C/P identical operators')
    demand(groupings[0]!=groupings[1],'mask groups may change between inner donors')
    unsupported=copy.deepcopy(fields[0]);unsupported['mask'][:,7]=False;unsupported['y'][:,7]=np.nan
    with patch.object(M.TK,'preprocess',return_value=({},z[:36],{})):
        try:
            M.prepare_fold(O.fake_bank(np,[unsupported]),[unsupported],UnitBudget())
        except M.K.Incomplete as error:
            demand('UNSUPPORTED' in str(error),'unsupported gene explicit whole-panel reason')
        else:
            raise AssertionError('unsupported inner gene must reject whole selector')
    return ['one_source_FE_pooled_exact_equivalence','training_only_mask_group_changes','unsupported_inner_gene_whole_panel_reject']


def selector_and_native_risk_checks(np,M,O):
    def records(labels,values):
        return [[dict(label=label,risk=value) for label,value in zip(labels,values)] for _ in range(2)]
    label,receipt=M.select_label(records(M.RANK_LABELS,[1.]*9),'rank')
    demand(label==0,'rank risk ties prefer smallest nominal rank')
    label,receipt=M.select_label(records(M.RIDGE_LABELS,[1.]*9),'ridge')
    demand(label==1.,'ridge risk ties prefer LARGEST lambda')
    values=[2.]*9;values[3]=1.;values[4]=1.+5e-13
    label,_=M.select_label(records(M.RIDGE_LABELS,values),'ridge')
    demand(label==.01,'prospective near-tie tolerance selects more regularized label')
    prepared,fields,z,bank=prepared_fixture(np,M,O)
    systems=M.build_group_system(prepared,'FE',.01,UnitBudget());path,_=M.closed_rank_path(systems,UnitBudget())
    for entry in path:
        entry['qualification']=M.qualify_operator(entry['operator'],systems,UnitBudget())
    held=SimpleNamespace(roi_id='INVENTED_HELD_NOT_A_SOURCE')
    y=fields[0]['y'];mask=fields[0]['mask'];query_z=z[:36]+.01
    with patch.object(M.TK,'cross_features',return_value=(query_z,{'MOCKED_QUERY_FEATURES':True})):
        risks=M.validate_path(prepared,path,held,y,mask,UnitBudget())
    for entry,receipt in zip(path,risks):
        op=entry['operator'];prediction=np.maximum(0.,query_z@op['B']+op['alpha'])
        expected=math.fsum(float(v*v) for v in prediction[mask]-y[mask])/int(mask.sum())
        demand(receipt['denominator']==int(mask.sum()) and math.isclose(receipt['risk'],expected,rel_tol=1e-12,abs_tol=1e-12),'held risk is observed SSE/Nheld with NO extra divide256')
        demand(receipt['prediction_sha256']==M.array_sha(prediction),'native validation prediction identity')
    return ['rank_tie_smaller_ridge_tie_larger','held_SSE_over_ALLobserved_entries_no_extra256','source_validation_hashes_exact']


def h_geometry_checks(np,M,O):
    # Exact tiled primitive is checked against a tiny independent Gaussian oracle.
    checks=O.kernel_checks(np,M.TK)
    fields,_=fields_fixture(np,O);bank=O.fake_bank(np,fields);train=[fields[0]]
    expected=O.expected_moments(np,bank,train)
    # The expensive complete K is isolated; real H statistics/cache construction
    # and eigen-span are exercised, without a full actual-kernel benchmark.
    with patch.object(M.TK,'spot_kernel',return_value=1.):
        arrays,z,diag=M.TK.preprocess(bank,train,UnitBudget())
    for key,want in zip(('role_mean','role_scale','bandwidth_squared'),expected):
        demand(np.allclose(arrays[key],want,rtol=1e-10,atol=1e-10),'one-source training-only streamed moment '+key)
    demand(arrays['source_local'].shape[0]==36 and z.shape[0]==36,'inner kernel uses ONLY one source donor')
    return checks+['fold_local_scalar_RMS_bandwidth_no_held_rows','inner_dynamic36_source_cache','source_kernel_timing_NOT_established']


def constant_geometry(np,n):
    """Analytic constant-bag kernel representation; complete lawful cache shapes."""
    return dict(role_mean=np.zeros((2,768)),role_scale=np.ones(2),bandwidth_squared=np.full(2,1e-8),
        source_local=np.zeros((n,196,768)),source_context=np.zeros((n,768)),
        source_weights=np.full((n,196),1/196),source_norms=np.zeros((n,196)),
        kernel_eigenvalues=np.r_[np.zeros(n-1),float(n)],kernel_Q=np.full((n,1),1/math.sqrt(n)),kernel_lambda=np.array([float(n)]))


class LateBudget:
    def __init__(self):
        self.armed=False
    def check(self,*args,**kwargs):
        if self.armed:
            raise RuntimeError('INVENTED_OUTER_PUBLICATION_DEADLINE')
    def summary(self):
        return dict(seconds=0.,peak_private_bytes=0,minimum_OS_available_bytes=None)


def counted_public_and_bundle_checks(np,M,O,out):
    """Real nested controller/native solves/save/load; analytic H seams mocked.

    This NEVER claims a full-kernel nested-fit resource check. Public bundle and
    new-H boundary are real; one constant-bag kernel has an exact analytic oracle.
    """
    fields,_=fields_fixture(np,O);bank=O.fake_bank(np,fields);preparations=[];held_cases=[]
    actual_sha=M.K.H.sha
    def safe_sha(path):
        return 'INVENTED_BANK_SHA' if str(path)=='INVENTED_MEMORY_ONLY' else actual_sha(path)
    def analytic_preprocess(bank,train,budget):
        preparations.append(tuple(f['case'] for f in train));n=sum(len(f['rows']) for f in train)
        return constant_geometry(np,n),np.ones((n,1)),{'ANALYTIC_CONSTANT_GEOMETRY_MOCK':True}
    def analytic_cross(arrays,field,budget,qualification=False):
        held_cases.append(field.roi_id);return np.ones((36,1)),{'ANALYTIC_CONSTANT_FEATURES_MOCK':True}
    def field_stub(bank,field,budget=None):
        return SimpleNamespace(roi_id=field['case'])
    panel=['INVENTED_GENE_%03d'%g for g in range(256)];states={};reports={}
    with patch.object(M.K.H,'rows',return_value=(bank,[])),patch.object(M.K.H,'sha',side_effect=safe_sha),\
         patch.object(M.TK,'preprocess',side_effect=analytic_preprocess),patch.object(M.TK,'cross_features',side_effect=analytic_cross),\
         patch.object(M,'_field',side_effect=field_stub):
        for mode in ('C','G','P','C0'):
            before=len(preparations);dest=out/(mode+'_invented_bundle.npz')
            state,report=M.fit(fields,dict(mode=mode,panel=panel,state_path=str(dest)))
            demand(state is not None and report['status']=='QUALIFIED','counted nested public pipeline '+mode)
            sequence=preparations[before:]
            demand(sequence==[(fields[0]['case'],),(fields[1]['case'],),tuple(f['case'] for f in fields)],'two fold-local cold preparations then fresh final preparation')
            demand(len(report['folds'])==2 and all(len(f['risks'])==9 for f in report['folds']),'all18 nominal native validations preserved')
            demand(report['accepted_publications']==len(report['operator_ledger'])<= (20 if mode=='C' else 19),'global20/19 ledger, never per-group hidden commits')
            demand(report['numerical_trials']==0 and report['maximum_trials_between_commits']==0,'closed construction has no optimizer proposal trials')
            states[mode]=state;reports[mode]=report
    for a,b in (('C','P'),('G','C0')):
        demand(reports[a]['selection']['selected_label']==reports[b]['selection']['selected_label'],'one-source equivalent selector labels')
        for fa,fb in zip(reports[a]['folds'],reports[b]['folds']):
            demand([r['risk'] for r in fa['risks']]==[r['risk'] for r in fb['risks']],'one-source equivalent risk curves')
    C=states['C'];a=C['arrays'];meta=C['meta'];publication=reports['C']['publication']
    for mode in ('G','P','C0'):
        del states[mode]
    demand(np.array_equal(a['C_B'],a['G0_B']) and np.array_equal(a['C_alpha'],a['G0_alpha']),'structural FULL duplicate C/G0 exact B and anchor')
    demand(meta['models']['G0']['qualification']['gradient_coordinate']=='B' and max(meta['models']['G0']['qualification']['normal_residuals'])<=1e-10,'G0 owns ordinary B/SPD and12probe qualification')
    loaded=M.load_state(out/'C_invented_bundle.npz')
    for key,value in a.items():
        demand(np.array_equal(value,loaded['arrays'][key]),'public bundle exact array roundtrip '+key)
    for model,pointer in publication['models'].items():
        own=M.load_state(pointer)
        demand(own['model_id']==model,'independent C/G0 own publication pointer')
    existing=out/'unknown_existing.npz';existing.write_bytes(b'PRESERVE_INVENTED_UNKNOWN')
    try:
        M.save_state(loaded,existing)
    except M.K.Incomplete:
        pass
    else:
        raise AssertionError('exclusive unknown bundle destination must fail')
    demand(existing.read_bytes()==b'PRESERVE_INVENTED_UNKNOWN','unknown bytes retained')
    tokens=np.zeros((36,2,197,768));tokens[:,:,1:]=.000001
    weights=np.full((36,196),1/196);ids=tuple('NEW_%02d'%i for i in range(36))
    field=M.make_Hfield(roi_id='NEW_INVENTED_ROI',ids=ids,complete_ids=ids,tokens=tokens,weights=weights,encoding=meta['encoding_contract'])
    # Constant bags have exactly the following independent Gaussian kernel.
    # Only this primitive is replaced; real new-H scaling, cross-features,
    # bundle reload, products, clipping and two publications remain exercised.
    def constant_pair(x,xn,w,c,y,yn,v,d,band,budget,diagnostic,qualification=False):
        return math.exp(-float(((x[0]-y[0])**2).sum())/(2*band[0])-float(((c-d)**2).sum())/(2*band[1]))
    forbidden=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('new H query accessed training/RNA/refit'))
    outputs={m:out/(m+'_newH.npy') for m in ('C','G0')};start=time.monotonic()
    real_load=M.load_state;real_cross=M.TK.cross_features
    with patch.object(M.K.H,'rows',side_effect=forbidden),patch.object(M,'fit',side_effect=forbidden),\
         patch.object(M.TK,'spot_kernel',side_effect=constant_pair),patch.object(M,'load_state',wraps=real_load) as loader,\
         patch.object(M.TK,'cross_features',wraps=real_cross) as cross:
        query=M.saved_query(out/'C_invented_bundle.npz',field,output_paths=outputs)
        demand(loader.call_count==1 and cross.call_count==1,'C/G0 shared cache decoded ONCE, source-query kernel computed ONCE')
    demand(time.monotonic()-start<=30.,'analytic-kernel public bundle reload/newH/publication within30s')
    demand(query['predictions']['C'] is query['predictions']['G0'] and query['hashes']['C']==query['hashes']['G0'],'FULL duplicate exact shared prediction identity')
    for model,value in query['predictions'].items():
        demand(value.shape==(36,256) and np.array_equal(value,np.load(outputs[model],allow_pickle=False)),'own published saved-query array')
    return dict(state=loaded,query=query,field=field,fields=fields,bank=bank,panel=panel,
        preprocess=analytic_preprocess,cross=analytic_cross,field_stub=field_stub,safe_sha=safe_sha,
        checks=['counted_mock_geometry_complete_nested_C_G_P_C0','fold_local_provenance_and_all18_risks',
            'global20_C_19others_publication_ledger','one_source_equivalence_curves_labels',
            'public_shared_bundle_save_reload_independent_model_pointers','FULL_C_G0_exact_B_anchor_prediction_hash',
            'G0_ordinary_B_SPD_12ownprobes','newH_only_public_bundle_query_with_analytic_exact_constant_kernel',
            'C_G0_single_shared_decode_single_cross_kernel',
            'unknown_exclusive_destination_preserved'])


def outer_publication_failure_checks(np,M,O,out,context):
    loaded=context['state'];field=context['field'];fields=context['fields'];bank=context['bank']
    base={k:v for k,v in loaded['arrays'].items() if not (k.startswith('C_') or k.startswith('G0_'))}
    with patch.object(M.TK,'preprocess',return_value=(base,np.ones((72,1)),{})):
        prepared=M.prepare_fold(bank,fields,UnitBudget())
    late=LateBudget();original_save=M.save_state
    def save_then_expire(state,path,budget=None):
        evidence=original_save(state,path,budget);late.armed=True;return evidence
    destination=out/'outer_fit_failed.npz'
    with patch.object(M,'Budget',return_value=late),patch.object(M.K.H,'rows',return_value=(bank,[])),\
         patch.object(M.K.H,'sha',side_effect=context['safe_sha']),patch.object(M.TK,'preprocess',side_effect=context['preprocess']),\
         patch.object(M.TK,'cross_features',side_effect=context['cross']),patch.object(M,'_field',side_effect=context['field_stub']),\
         patch.object(M,'final_fit',return_value=(prepared,{},{})),patch.object(M,'pack_state',return_value=loaded),\
         patch.object(M,'save_state',side_effect=save_then_expire):
        failed,report=M.fit(fields,dict(mode='C',panel=context['panel'],state_path=str(destination)))
    demand(failed is None and report['status']=='INCOMPLETE' and destination.exists(),'OUTER fit expiry returns no predictor, retains shared archive')
    for pointer in report['publication']['models'].values():
        demand(json.loads(Path(pointer).read_text(encoding='utf-8'))['status']=='INCOMPLETE','OUTER fit invalidates BOTH own model receipts')
    try:
        M.load_state(destination)
    except M.K.Incomplete:
        pass
    else:
        raise AssertionError('failed bundle must not reload through any model identity')
    querylate=LateBudget();original_publish=M.K.publish_prediction;published=[]
    def publish_then_expire(value,path,budget):
        evidence=original_publish(value,path,budget);published.append(evidence)
        if len(published)==2:
            querylate.armed=True
        return evidence
    outputs={m:out/(m+'_outer_query_failed.npy') for m in ('C','G0')}
    with patch.object(M.TK,'cross_features',return_value=(np.ones((36,1)),{'MOCK_ADMIN_FAILURE':True})),\
         patch.object(M.K,'publish_prediction',side_effect=publish_then_expire):
        try:
            M.query_bundle(loaded,field,output_paths=outputs,_budget=querylate)
        except RuntimeError as error:
            demand('INVENTED_OUTER' in str(error),'exact outer query deadline injection')
        else:
            raise AssertionError('OUTER query expiry must not return predictions')
    demand(len(published)==2 and all(p.exists() for p in outputs.values()),'both failed prediction bytes preserved after publish returns')
    for receipt in published:
        demand(json.loads(Path(receipt['receipt']).read_text(encoding='utf-8'))['status']=='INCOMPLETE','OUTER query invalidates BOTH prediction seals')
    return ['outer_fit_successful_save_then_deadline_revokes_both_models',
        'outer_query_two_successful_publications_then_deadline_revokes_both_seals','failed_bytes_preserved_unloadable']


def perform(outputdir,source_pins):
    """Direct root-supervised worker180; root admits pins, lease and ignored dir."""
    required={'work/research_hub_20261016/d407_rank_response_check_v045.py',
        'work/research_hub_20261016/d407_rank_response_v045.py','work/research_hub_20261016/d407_rank_kernel_v045.py',
        'work/research_hub_20261016/d407_kernel_response_check_v045.py','work/research_hub_20261016/d407_kernel_response_v045.py',
        'work/research_hub_20261016/d407_kernel_sharing_calibration_v045.md',
        'work/research_hub_20261016/d407_encoded_Hfield_v045.py','work/research_hub_20261016/d407_whole_histology_v043d.py'}
    demand(required<=set(source_pins),'complete exact closure pins required')
    for relative,expected in source_pins.items():
        path=(ROOT/relative).resolve()
        demand(path.is_relative_to(ROOT) and sha(path)==expected,'source pin '+relative)
    demand(sha(ROOT/'work/research_hub_20261016/d407_kernel_sharing_calibration_v045.md')==CONTRACT_SHA,'final frozen mathematical contract')
    out=Path(outputdir).resolve();demand(out.is_relative_to(ROOT/'work') and not out.exists(),'exclusive ignored private runtime dir under work')
    out.mkdir(parents=True);start=time.monotonic()
    receipt=dict(status='RUNNING',scope='INVENTED_ONLY_NO_SCIENTIFIC_GAIN',numeric_evidence='NONE_UNTIL_COMPLETION',
        real_data_reads=0,source_pins=source_pins,checks=[],limitations=[
            'Full nested real exact-kernel resource feasibility is NOT checked; expensive H seams use disclosed analytic mocks',
            'Actual complete kernel query30 remains separately unproven; source primitive uses direct tiny exact Gaussian oracle',
            'Root owns hard180s process supervision and OS2GiB/private3GiB checks'])
    try:
        import numpy as np
        from threadpoolctl import threadpool_limits
        demand('torch' not in sys.modules,'fresh worker has no Torch')
        O=importlib.import_module(OLD_CHECK);M=importlib.import_module(MODULE)
        demand('torch' not in sys.modules,'rank closure imports no Torch')
        with threadpool_limits(limits=1):
            receipt['checks']+=grouping_and_rank_checks(np,M,O)
            receipt['checks']+=analytic_and_false_stationary_checks(np,M)
            receipt['checks']+=joint_probe_checks(np,M,O)
            receipt['checks']+=inner_equivalence_and_support_checks(np,M,O)
            receipt['checks']+=selector_and_native_risk_checks(np,M,O)
            receipt['checks']+=h_geometry_checks(np,M,O)
            context=counted_public_and_bundle_checks(np,M,O,out);receipt['checks']+=context.pop('checks')
            receipt['checks']+=outer_publication_failure_checks(np,M,O,out,context)
        demand(time.monotonic()-start<=180.,'worker180 total')
        for relative,expected in source_pins.items():
            demand(sha(ROOT/relative)==expected,'source immutable during worker '+relative)
        receipt.update(status='PASS',numeric_evidence='TARGETED_INVENTED_COMPONENTS_AND_DISCLOSED_MOCK_GEOMETRY_PIPELINE_ONLY')
    except BaseException as error:
        receipt.update(status='FAIL',error=type(error).__name__+': '+str(error))
    receipt['seconds']=time.monotonic()-start
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding='utf-8')
    return receipt
