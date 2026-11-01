"""Independent invented-only T10 checker. NEVER executes numerical work on import.

Root must bind source/identity and supervise perform(outputdir) directly. No nested
worker, real bank, target, prior fit, score, or foundation-weight access is needed.
Independent oracle profiles explicit nuisance columns by augmented least squares,
not by copying the implementation's centered dual solver.
"""
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MODULE = 'work.research_hub_20261016.d407_distribution_response_v045'
CONTRACT_SHA = 'efc3a95a8649f0dbd1e089af4f05a00e551adb38999bbb015aa48f317e7cbac1'
IMPLEMENTATION_SHA = 'da7265dfca15bcc1047d7b900f96d7a34342dd64288473f7a6c0bee0f8ecd24b'
ORACLE_STATE = 'work/d407_distribution_constructed_v045/check_1f23736c6775/invented_saved_state.npz'
ORACLE_STATE_SHA = '68ffa7dca72c2b406dec359a41db59b4dad2715cf9b5fc084595f04b8658dbad'
ORACLE_RECEIPT = 'work/d407_distribution_constructed_v045/check_1f23736c6775/receipt.json'
ORACLE_RECEIPT_SHA = 'cbec7bb1fedd30c0b735c5d41f444a7c115eaf6209d5b10278961f674361e769'


def demand(value, message):
    if not value:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class UnitBudget:
    """Small array algebra only; full public fit retains actual OS/time checks."""
    def check(self, qualification=False, allocate=0):
        demand(allocate >= 0, 'negative allocation')


def fixtures(np):
    fields = []
    for p in range(2):
        row = np.arange(36)[:,None]; gene = np.arange(256)[None,:]
        y = ((row * (gene % 3 + 1) + gene + p*3) % 13).astype(float)
        mask = np.ones((36,256),bool)
        mask[:24,0] = False
        mask[::3,1] = False
        if p == 0:
            mask[:,2] = False
        y[~mask] = np.nan
        fields.append(dict(case='invented_donor_'+str(p),ids=tuple('p%d_%02d'%(p,i) for i in range(36)),
                           rows=list(range(p*36,(p+1)*36)),y=y,mask=mask,bank='INVENTED_MEMORY_ONLY'))
    # Tiny algebra features, not the implementation's tissue feature algorithm.
    r = np.arange(72,dtype=float)
    z = np.column_stack((np.sin(r*.37),np.cos(r*.19),r/72))
    return fields,z


def nuisance_oracle(np,z,fields,g,pooled=False,beta=None):
    """Explicit nuisance columns + augmented least squares; no centered dual."""
    xx=[]; yy=[]; ww=[]; groups=[]
    for p,f in enumerate(fields):
        take=np.flatnonzero(f['mask'][:,g]); xx.append(z[f['rows']][take]);yy.append(f['y'][take,g])
        ww.extend([1/(2*int(f['mask'].sum()))]*len(take));groups.extend([p]*len(take))
    x=np.concatenate(xx);y=np.concatenate(yy);w=np.asarray(ww);groups=np.asarray(groups)
    present=sorted(set(groups.tolist()));nuisance=np.ones((len(y),1)) if pooled else np.column_stack([groups==p for p in present]).astype(float)
    root=np.sqrt(w);penalty=.01/256
    if beta is None:
        design=np.column_stack((x,nuisance));reg=np.zeros((x.shape[1],design.shape[1]));reg[:,:x.shape[1]]=np.eye(x.shape[1])*math.sqrt(penalty)
        solution=np.linalg.lstsq(np.vstack((root[:,None]*design,reg)),np.r_[root*y,np.zeros(x.shape[1])],rcond=None)[0]
        beta=solution[:x.shape[1]];offset=solution[x.shape[1]:]
    else:
        offset=np.linalg.lstsq(root[:,None]*nuisance,root*(y-x@beta),rcond=None)[0]
    error=x@beta+nuisance@offset-y
    return dict(beta=beta,alpha=float(offset.mean()),J=float(w@(error**2)+penalty*(beta@beta)),
                gradient=2*x.T@(w*error)+2*penalty*beta)


def algebra_checks(np,M):
    fields,z=fixtures(np);budget=UnitBudget();rng=np.random.default_rng(91)
    coefficients=rng.normal(size=(3,256))*.1
    for mode in ('paired_fe','paired_pooled'):
        problem=M.prepare_problem(z,fields,mode)
        demand(problem['penalty']==.01/256,'lambda effective panel units')
        got=M.evaluate(problem,coefficients,budget)
        truth=[nuisance_oracle(np,z,fields,g,mode=='paired_pooled',coefficients[:,g]) for g in range(256)]
        demand(np.allclose(got['J'],math.fsum(t['J'] for t in truth),rtol=1e-12,atol=1e-12),'ALL-entry objective versus explicit nuisance LS')
        demand(np.allclose(got['alpha'],[t['alpha'] for t in truth],rtol=1e-11,atol=1e-11),'per-gene masked intercept')
        demand(np.allclose(got['gradient'],np.column_stack([t['gradient'] for t in truth]),rtol=1e-10,atol=1e-11),'independent full gradient')
        for g in (0,1,2,255):
            x,t,d,_=M.gene_design(problem,g);a=np.sqrt(d)[:,None]*x;v=np.sqrt(d)*t
            dual=a.T@np.linalg.solve(a@a.T+(.01/256)*np.eye(len(t)),v)
            oracle=nuisance_oracle(np,z,fields,g,mode=='paired_pooled')
            demand(np.allclose(dual,oracle['beta'],rtol=1e-8,atol=1e-8),'dual versus independent augmented primal LS')
        for index in ((0,0),(1,2),(2,255)):
            h=1e-5;plus=coefficients.copy();minus=coefficients.copy();plus[index]+=h;minus[index]-=h
            fd=(M.evaluate(problem,plus,budget,gradient=False)['J']-M.evaluate(problem,minus,budget,gradient=False)['J'])/(2*h)
            demand(math.isclose(fd,got['gradient'][index],rel_tol=2e-6,abs_tol=2e-8),'central finite difference')
        # Exact same map and exact FE objective is an equivalence check, never a fake generic.
        if mode=='paired_fe':
            again=M.evaluate(M.prepare_problem(z.copy(),fields,mode),coefficients.copy(),budget)
            demand(again['J']==got['J'] and np.array_equal(again['gradient'],got['gradient']),'identical FE equivalence')
    # Analytic counterexample, two observed entries versus98: ranking reverses.
    demand((100+0)/2 > (0+4)/2 and 2*100/100 < 98*4/100,'mask gene-mean/ALL-entry witness')
    # Observe zeros, ignore NaN outside masks, preserve original all-entry counts.
    problem=M.prepare_problem(z,fields,'paired_fe')
    for p,f in enumerate(fields):
        demand(np.all(problem['weights'][p*36:(p+1)*36]==1/(2*f['mask'].sum())),'patient denominator must include all genes')
    shifted=[dict(f,y=f['y']+17*(p+1)) for p,f in enumerate(fields)]
    base=M.evaluate(problem,coefficients,budget);offset=M.evaluate(M.prepare_problem(z,shifted,'paired_fe'),coefficients,budget)
    demand(math.isclose(base['J'],offset['J'],rel_tol=1e-11,abs_tol=1e-11) and np.allclose(base['gradient'],offset['gradient'],rtol=1e-10,atol=1e-11),'FE invariant to arbitrary donor gene offsets')
    for g in (0,2,255):
        support=[p for p,f in enumerate(fields) if f['mask'][:,g].any()]
        demand(math.isclose(offset['alpha'][g]-base['alpha'][g],sum(17*(p+1) for p in support)/len(support),abs_tol=1e-10),'equal supported-donor anchor')
    missing=[dict(f,mask=f['mask'].copy()) for f in fields]
    for f in missing:
        f['mask'][:,9]=False
    try:
        M.gene_design(M.prepare_problem(z,missing,'paired_fe'),9)
    except ValueError:
        pass
    else:
        raise AssertionError('unsupported panel gene must fail, never imputed zero')
    return ['ALLentry_weights','gene_mask_FE_and_pooled_intercepts','lambda_over_G','primal_dual','J_gradient_finite_difference','same_map_FE_equivalence','native_zeros_masked_NaNs','donor_offset_invariance_equal_support_anchor','unsupported_gene_fails']


def feature_checks(np,M):
    rng=np.random.default_rng(18);embedding=rng.normal(size=(5,2,32))
    c=M.features(embedding,'paired_fe');g=M.features(embedding,'gpoly_fe');zero=M.features(embedding,'additive_fe')
    demand(c.shape==(5,1088) and g.shape==(5,2144),'C/Gpoly dimensions')
    demand(np.array_equal(c,g[:,:1088]) and np.array_equal(zero,c[:,:64]),'literal containment/removal exact scales')
    for p in range(5):
        a,b=embedding[p];expected=np.r_[a/math.sqrt(32),b/math.sqrt(32),np.outer(a,b).ravel()/32]
        extra=[]
        for role in (a,b):
            extra.extend(role**2/32);extra.extend([math.sqrt(2)*role[j]*role[k]/32 for j in range(32) for k in range(j+1,32)])
        demand(np.allclose(c[p],expected,rtol=0,atol=0) and np.allclose(g[p,1088:],extra,rtol=0,atol=0),'Gpoly diagonal-first then lexoffdiag order')
    # a*b is a different operation from additive: explicit four-corner witness.
    a=np.array([-1,-1,1,1.]);b=np.array([-1,1,-1,1.]);y=1+a*b
    design=np.column_stack((np.ones(4),a,b));res=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    demand(np.linalg.norm(res)>1,'additive cannot represent cross interaction')
    return ['feature_dimensions_scales_order','Gpoly_literal_C_containment','additive_removal_non_equivalence']


def fake_bank(np,fields):
    # H-native shape, generated here from formulas; no encoder/data files opened.
    # Allocate ONLY the final full float32 tensor. Float64 work is one role/row.
    # Keep the original left-associated floating-point expression before cast.
    tokens=np.empty((72,2,197,768),dtype=np.float32)
    token_term=.07*np.arange(197)[:,None]
    channel_term=.17*(np.arange(768)%11)[None,:]
    for row in range(72):
        for role in range(2):
            prefix=.11*row+.3*role
            tokens[row,role]=np.sin((prefix+token_term)+channel_term).astype(np.float32)
        # Independent old-broadcast oracle, bounded to ONE row. Exact equality
        # confirms that allocation repair has not changed any fixture value.
        r=np.arange(72)[row:row+1,None,None,None]
        roles=np.arange(2)[None,:,None,None]
        tok=np.arange(197)[None,None,:,None];channel=np.arange(768)[None,None,None,:]
        original_row=np.sin(.11*r+.3*roles+.07*tok+.17*(channel%11)).astype(np.float32)
        demand(np.array_equal(tokens[row],original_row[0]),'streamed fixture bitwise equals original formula before CLS sentinel')
    tokens[:,:,0,:]=12345.  # sentinel CLS excluded from every statistic/feature
    weights=np.tile(np.arange(1,197,dtype=np.float32),(72,1))
    return SimpleNamespace(path='INVENTED_MEMORY_ONLY',data=dict(tokens=tokens,weights=weights),
                           meta=dict(cases=[f['case'] for f in fields for _ in f['ids']],ids=[s for f in fields for s in f['ids']]))


def transform_checks(np,M,bank,fields):
    arrays,emb=M.fit_transform(bank,fields,UnitBudget())
    # Independent measure moments, streamed in two passes; never cast/copy an
    # entire role tensor or materialize its full centered-square tensor.
    for role in range(2):
        mu=np.zeros(768,dtype=np.float64)
        for row in range(72):
            mass=bank.data['weights'][row].astype(float)
            mass=mass/mass.sum() if role==0 else np.full(196,1/196)
            x=bank.data['tokens'][row,role,1:,:].astype(float)
            mu+=np.sum(x*mass[:,None],axis=0)/72
        var=np.zeros(768,dtype=np.float64)
        for row in range(72):
            mass=bank.data['weights'][row].astype(float)
            mass=mass/mass.sum() if role==0 else np.full(196,1/196)
            x=bank.data['tokens'][row,role,1:,:].astype(float)
            var+=np.sum((x-mu)**2*mass[:,None],axis=0)/72
        demand(np.allclose(arrays['token_mean'][role],mu,rtol=1e-11,atol=1e-11),'PATCH-only weighted role mean')
        demand(np.allclose(arrays['token_scale'][role]**2,var,rtol=1e-10,atol=1e-11),'PATCH-only role variance')
    rng=np.random.Generator(np.random.PCG64(405))
    for role in range(2):
        demand(np.array_equal(arrays['omega'][role],rng.standard_normal((32,768))/math.sqrt(768)),'portable saved omega draw order')
        demand(np.array_equal(arrays['phase'][role],rng.uniform(0,2*math.pi,32)),'portable saved phase draw order')
    changed=SimpleNamespace(data=dict(tokens=bank.data['tokens'][:2].copy(),weights=bank.data['weights'][:2].copy()))
    baseline=M._embedding(changed,0,arrays)
    changed.data['tokens'][:,0,1:]=changed.data['tokens'][:,0,1:][:,::-1]
    changed.data['weights']=changed.data['weights'][:,::-1].copy()
    order=np.roll(np.arange(196),17);changed.data['tokens'][:,1,1:]=changed.data['tokens'][:,1,1:][:,order]
    changed.data['tokens'][:,:,0]=1e20
    demand(np.allclose(M._embedding(changed,0,arrays),baseline,rtol=1e-10,atol=1e-11),'independent token permutations and ignored CLS')
    invalid=SimpleNamespace(data=dict(tokens=bank.data['tokens'][:1],weights=np.zeros((1,196))))
    try:
        M._embedding(invalid,0,arrays)
    except ValueError:
        pass
    else:
        raise AssertionError('zero weight sum must fail')
    return ['two_roles_196PATCH_768channels','source_H_only_moments','portable_saved_RFF','independent_permutation_no_alignment','CLS_excluded','zero_weight_rejected']


def public_checks(np,M,bank,fields,out):
    config=dict(panel=['invented_gene_%03d'%g for g in range(256)],mode='paired_fe',seed=405,solver_seconds=240.)
    rows=lambda fs:(bank,[r for f in fs for r in f['rows']])
    with patch.object(M.H,'rows',side_effect=rows),patch.object(M.H,'sha',return_value='INVENTED_HASH_NO_FILE_OPEN'):
        actual_proposals=[];original_evaluate=M.evaluate
        def tracked(problem,coefficients,budget,qualification=False,gradient=True):
            if qualification and not gradient:
                actual_proposals.append(coefficients.copy())
            return original_evaluate(problem,coefficients,budget,qualification,gradient)
        with patch.object(M,'evaluate',side_effect=tracked):
            state,report=M.fit(fields,config)
        demand(state is not None and report['status']=='QUALIFIED','public fit must qualify invented complete transaction')
        demand(report['completed_gene_solves']==256 and report['accepted_steps'] in (0,1),'one atomic all-gene transaction')
        # Sole allowed prior output: this exact invented-fixture oracle. Never
        # import its old model or inspect any other outputs. Paths/timing/resource
        # telemetry are administrative and are NOT reconstructed or compared.
        demand(sha(ROOT/ORACLE_STATE)==ORACLE_STATE_SHA and sha(ROOT/ORACLE_RECEIPT)==ORACLE_RECEIPT_SHA,'original invented oracle exact pins')
        prior_receipt=json.loads((ROOT/ORACLE_RECEIPT).read_text(encoding='utf8'))
        demand(prior_receipt['status']=='PASS','original invented oracle completed PASS')
        prior=M.load_state(ROOT/ORACLE_STATE)
        demand(set(prior['arrays'])==set(state['arrays']),'old/new saved numerical array inventory')
        for name,old_array in prior['arrays'].items():
            demand(np.array_equal(old_array,state['arrays'][name]),'efficiency-only revision must preserve exact numerical array '+name)
        old_fit=prior['meta']['fitting']
        for name in ('initial_J','J','R','accepted_steps','completed_gene_solves','numerical_trials','relative_normal_residuals',
                     'full_gradient_norm','full_gradient_infinity','source_native_panel_scale','probe_step_panel_size',
                     'probe_direction_norm','probes','maximum_positive_relative_J_drop','finite_trace'):
            demand(report[name]==old_fit[name],'old/new exact numerical qualification field '+name)
        z=M.features((np.stack([M._embedding(bank,r,state['arrays']) for r in range(72)])-state['arrays']['embedding_mean'])/state['arrays']['embedding_scale'],'paired_fe')
        problem=M.prepare_problem(z,fields,'paired_fe');got=M.evaluate(problem,state['arrays']['B'],UnitBudget())
        gradient=got['gradient'];probes=report.get('probes',report.get('probe',{}).get('steps',[]))
        demand(len(probes)==12 and len(actual_proposals)==12,'exactly12 retained probes')
        for k,receipt in enumerate(probes):
            step=256*2.**(-k);candidate=state['arrays']['B']-step*gradient
            demand(np.array_equal(actual_proposals[k],candidate),'actual probe B uses full gradient without normalization, clipping or adoption')
            value=M.evaluate(problem,candidate,UnitBudget(),gradient=False)
            demand(receipt['step']==step and math.isclose(receipt['J'],value['J'],rel_tol=1e-12,abs_tol=1e-12),'unnormalized unbounded panel*gJ probe')
            demand(math.isclose(receipt['R'],value['R'],rel_tol=1e-12,abs_tol=1e-12),'all12 native R retained')
        demand(math.isclose(report['maximum_positive_relative_J_drop'],max(0.,max(p['drop'] for p in probes))/max(1.,abs(got['J'])),rel_tol=1e-12,abs_tol=1e-12),'relative J drop threshold units')
        demand(max(got['residual'])<=1e-10,'full normal equation infinity residual')
        saved=out/'invented_saved_state.npz';M.save_state(state,saved);loaded=M.load_state(saved)
        occupied=out/'unknown_existing_destination.npz';occupied.write_bytes(b'INVENTED_UNKNOWN_PRESERVE')
        try:
            M.save_state(state,occupied)
        except (ValueError,FileExistsError):
            pass
        else:
            raise AssertionError('existing destination must not be overwritten')
        demand(occupied.read_bytes()==b'INVENTED_UNKNOWN_PRESERVE','unknown existing destination bytes preserved')
        # Fresh H payload has new values and identity. Public query must not open any bank/RNA.
        tokens=bank.data['tokens'][:3].copy();tokens[:,:,1:]+=np.float32(.025)
        weights=bank.data['weights'][:3].copy();ids=('new_0','new_1','new_2')
        field=M.make_Hfield(roi_id='NEW_INVENTED_QUERY',ids=ids,complete_ids=ids,tokens=tokens,weights=weights,encoding=state['meta']['encoding_contract'])
        forbidden=lambda *a,**kw:(_ for _ in ()).throw(AssertionError('query touched training/bank/RNA'))
        with patch.object(M,'fit',side_effect=forbidden),patch.object(M.H,'rows',side_effect=forbidden),patch.object(M.H,'sha',side_effect=forbidden):
            prediction=M.predict_Hfield(loaded,field)
            demand(np.array_equal(M.predict_Hfield(loaded,field,('new_2','new_0')),prediction[[2,0]]),'query requested order invariant')
            for j,sid in enumerate(ids):
                single=M.make_Hfield(roi_id='SINGLE_'+sid,ids=(sid,),complete_ids=(sid,),tokens=tokens[j:j+1],weights=weights[j:j+1],encoding=field.encoding)
                demand(np.allclose(M.predict_Hfield(loaded,single)[0],prediction[j],rtol=1e-11,atol=1e-11),'new H independent batching')
        # Failure injection at first and late gene: no partial model/qualified transaction.
        for fail_at in (1,5):
            original=np.linalg.cholesky;calls=[0]
            def broken(*args,**kwargs):
                calls[0]+=1
                if calls[0]==fail_at:
                    raise np.linalg.LinAlgError('INVENTED_FAILED_CHOLESKY')
                return original(*args,**kwargs)
            with patch.object(np.linalg,'cholesky',side_effect=broken):
                failed,receipt=M.fit(fields,config)
            demand(failed is None and receipt['status']!='QUALIFIED' and receipt['accepted_steps']==0,'failed solve cannot commit')
        with patch.object(M.Budget,'check',side_effect=M.Incomplete('INVENTED_EXPIRED')):
            failed,receipt=M.fit(fields,config)
        demand(failed is None and receipt['status']!='QUALIFIED','deadline cannot qualify')
        with patch.object(M.psutil,'virtual_memory',return_value=SimpleNamespace(available=1024**3)):
            failed,receipt=M.fit(fields,config)
        demand(failed is None and receipt['status']!='QUALIFIED' and '2GiB' in receipt['reason'],'OS reserve failure cannot qualify')
        # Exact all-zero observed native response is already stationary, so zero accepted steps.
        stationary=[dict(f,y=np.zeros_like(f['y'])) for f in fields]
        stationary_state,stationary_report=M.fit(stationary,config)
        demand(stationary_state is not None and stationary_report['status']=='QUALIFIED' and stationary_report['accepted_steps']==0,'stationary initialization is0 accepted, not1')
        demand(np.count_nonzero(stationary_state['arrays']['B'])==0 and np.count_nonzero(stationary_state['arrays']['alpha'])==0,'observed all-zero response retained')
        # Inject failure precisely at the publication boundary using the already
        # completed invented model; no extra numerical fit for an IO-only test.
        original_save=M.save_state;failed_destination=out/'invented_postpublish_failure.npz'
        class LateBudget:
            def __init__(self):
                self.calls=0
            def check(self,*args,**kwargs):
                self.calls+=1
                if self.calls>=3:
                    raise M.Incomplete('INVENTED_POSTPUBLICATION_DEADLINE')
        def returning_state(fs,cfg,budget,receipt):
            receipt.update(status='QUALIFIED',accepted_steps=1,completed_gene_solves=256)
            return loaded
        def save_then_expire(s,path,budget=None):
            return original_save(s,path,budget=LateBudget())
        before=set(out.iterdir())
        with patch.object(M,'_fit',side_effect=returning_state),patch.object(M,'save_state',side_effect=save_then_expire):
            failed,receipt=M.fit(fields,dict(config,state_path=str(failed_destination)))
        demand(failed is None and receipt['status']!='QUALIFIED' and receipt['accepted_steps']==0,'publication deadline cannot return qualified predictor')
        retained=set(out.iterdir())-before
        demand(retained and any(p.is_file() and p.stat().st_size>0 for p in retained),'own failed publication/partial evidence retained')
    return ['public_fit_all256_atomic','old_invented_oracle_exact_transform_B_alpha_gradient','old_invented_oracle_exact_J_R_probes_no_history_reconstruction','unbounded12_panelgJ_probes_J_and_R','infinity_residual','save_reload_newH_no_RNA','query_batch_order','failed_first_late_solve_no_commit','deadline_no_qualification','OSreserve_no_qualification','stationary_zero_accepted_steps','unknown_destination_preserved','postpublication_fail_noqualified_evidence_retained']


def perform(outputdir):
    """Direct caller-supervised worker; fresh identity must be checked by root first."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    out=Path(outputdir).resolve()
    demand(out.is_relative_to(ROOT/'work') and not out.exists(),'exclusive private invented-check output directory')
    out.mkdir(parents=True)
    start=time.monotonic();receipt=dict(status='RUNNING',scope='INVENTED_ONLY_NO_SCIENTIFIC_GAIN',real_data_reads=0,checks=[])
    try:
        demand(sha(ROOT/'work/research_hub_20261016/d407_whole_alternative_v045.md')==CONTRACT_SHA,'final mathematical contract pin')
        demand(sha(ROOT/'work/research_hub_20261016/d407_distribution_response_v045.py')==IMPLEMENTATION_SHA,'exact implementation source pin')
        demand('torch' not in sys.modules,'fresh checker process must not preload old torch model')
        dep=importlib.import_module('work.research_hub_20261016.d407_distribution_dependency_equivalence_v045')
        receipt['dependency_static_proof']=dep.static_proof()
        M=importlib.import_module(MODULE)
        demand('torch' not in sys.modules,'new model import must omit torch')
        importlib.import_module('work.research_hub_20261016.d407_distribution_minimum_runner_v045')
        demand('torch' not in sys.modules,'new worker/controller import must omit torch')
        receipt['checks'].append('fresh_new_model_and_runner_no_torch')
        with threadpool_limits(limits=1):
            receipt['checks']+=algebra_checks(np,M)
            receipt['checks']+=feature_checks(np,M)
            fields,_=fixtures(np);bank=fake_bank(np,fields)
            receipt['checks']+=transform_checks(np,M,bank,fields)
            receipt['checks']+=public_checks(np,M,bank,fields,out)
        receipt.update(status='PASS',implementation_sha256=sha(M.__file__),contract_sha256=CONTRACT_SHA)
    except BaseException as error:
        receipt.update(status='FAIL',error=type(error).__name__+': '+str(error))
    receipt['seconds']=time.monotonic()-start
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False),encoding='utf8')
    return receipt
