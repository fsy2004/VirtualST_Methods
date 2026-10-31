"""Bounded CPU whole full197 ORIGINAL14 seam; constructed roles/counts only."""
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time
import traceback
import subprocess
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
import torch
from work.research_hub_20261016 import d405_staged_native_v040 as S
from work.research_hub_20261016 import d405_full_h_fit_v039 as F
from work.research_hub_20261016 import d405_full_h_v039 as H
from work.research_hub_20261016.d405_full_h_v039_check import raw_field
from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
BASE=Path(__file__).parent


def constructed_fixture():
    fields=[];panel=('aux0','native','aux1');aux=('aux0','aux1')
    for j,n in enumerate((2,3)):
        h=raw_field('staged_constructed_'+str(j),n,shift=.3+j)
        y=torch.tensor([[9.,3.,1.],[1.,8.,9.],[4.,2.,6.]][:n],dtype=torch.float64)
        mask=torch.ones_like(y,dtype=torch.bool)
        if j==1:mask[-1,0]=False;y[-1,0]=float('nan')
        fields.append(F.FullTrainingField(h,'invented_source_'+str(j),panel,y,mask,dict(scope='constructed_only')))
    fields=tuple(fields)
    contract=F.FullPartitionContract(panel,'full197:'+H.plain_hash(fields[0].h.provider.recipe),
        tuple(t.source_id for t in fields),('excluded_invented_source',),'constructed source groups')
    return fields,contract,aux


def main(result):
    torch.set_num_threads(2)
    started=time.monotonic()
    def guard():
        if time.monotonic()-started>180:raise TimeoutError('bounded constructed CPU180s deadline')
    def ck(name,condition):
        if not bool(condition):raise AssertionError(name)
        result['checks'].append(name)
    fields,contract,aux=constructed_fixture();panel=contract.panel
    original,origin,receipt=load_original14()
    result['original14']=dict(selected_members=receipt['selected_members'],initial_tail_identity=receipt['initial_tail_identity'])
    config=H.FullHConfig(representation=2,unit_batch=2,checkpoint_tail=False,tail_trainable=True,
        allow_constructed=True,device='cpu',attention_backend='sdpa')
    shared=F.make_shared_front(fields,contract,original,origin,config=config,seed=405040)
    shared_before={k:v.detach().clone() for k,v in shared['front'].state_dict().items()}
    spec=S.StagedSpec(teacher_steps=1,h_steps=1,h_step=.1,native_gene_block=2,native_steps=32)
    guard();teacher=S.fit_teacher_conditional(fields,contract,shared,aux,spec=spec,guard=guard)
    result['teacher']=teacher['report']
    ck('teacher conditional objective nonincreasing',teacher['report']['final']<=teacher['report']['initial'])
    ck('accepted actual FP32 conditional H classifier update',teacher['report']['events'][0]['accepted'] and teacher['report']['head_committed']>0)
    delta=sum(float((teacher['front'].state_dict()[k].double()-v.double()).square().sum()) for k,v in shared_before.items() if k.startswith('tail.'))**.5
    result['teacher_tail_delta_L2']=delta
    ck('teacher route exposes actual ORIGINAL14 tail_trainable True',teacher['front'].full_config.tail_trainable)
    ck('default conditional policy is profiled actual affine gate',teacher['report']['teacher_h_policy']=='profiled_affine_gate')
    ck('unknown emissions positive simplex',bool((teacher['emissions']>0).all()) and torch.allclose(teacher['emissions'].sum(0),torch.ones(2,dtype=torch.float64),atol=1e-14,rtol=0))
    ck('shared original front remains unmodified',all(torch.equal(v,shared['front'].state_dict()[k]) for k,v in shared_before.items()))
    mismatched=dict(teacher,ancestry=dict(teacher['ancestry'],initial_full_front_signature='mismatched'))
    try:S.fit_native_complement(fields,contract,shared,teacher=mismatched,spec=spec,guard=guard)
    except ValueError:ck('teacher shared-initial-front mismatch rejected before native fit',True)
    else:raise AssertionError('strict teacher/shared binding')
    guard();fit=S.fit_native_complement(fields,contract,shared,teacher=teacher,spec=spec,guard=guard)
    result['candidate_native']=fit['report']
    ck('all native output genes solved through blocks',sum(b['stop']-b['begin'] for b in fit['report']['blocks'])==len(panel))
    ck('native bounded quadratic actual monotonic acceptance',all(b['final']<=b['initial'] for b in fit['report']['blocks']))
    ck('native final conditional solver certificate',all(b['failing_genes']==0 for b in fit['report']['blocks']))
    ck('nonnegative deployment cannot raise constructed raw-count risk',fit['report']['native_deployed_risk']<=fit['report']['native_preclip_risk']+1e-12)
    ck('no training targets/private emissions in prediction state',not any(k in fit['state'] for k in ('counts','observed','targets','emissions','C_training_only','weighting')))
    with torch.no_grad():
        ts,xs=S._features(teacher['front'],shared['front'],fields)
        wh=S._h_weights(fields);A=fit['state']['projection']
        tc=[t[:,1:]-fit['state']['teacher_mean'] for t in ts]
        xc=[x-fit['state']['native_mean'] for x in xs]
        cross=sum(t.T@(w[:,None]*(x-t@A)) for t,x,w in zip(tc,xc,wh))
        ck('global approximate residual orthogonality eps A',torch.allclose(cross,spec.projection_ridge*A,atol=1e-13,rtol=1e-8))
        coeff=fit['state']['coefficients'];B=coeff[:,1:2].T;C=coeff[:,2:].T;bg=B-A@C
        for t,x in zip(tc,xc):
            ck('projection equals unprojected generic with transformed coefficients',torch.allclose(t@B+(x-t@A)@C,t@bg+x@C,atol=1e-13,rtol=1e-10))
        penalty=(spec.lambda_teacher*B.square().sum()+spec.lambda_residual*C.square().sum())/len(panel)
        transformed=(spec.lambda_teacher*(bg+A@C).square().sum()+spec.lambda_residual*C.square().sum())/len(panel)
        ck('directional penalty equals exact transformed generic penalty',torch.allclose(penalty,transformed,atol=1e-14,rtol=1e-12))
        generic=S.equivalent_generic_parameters(fit['state'])
        generic_penalty=torch.einsum('gi,ij,gj->',generic['coefficients'],generic['penalty_matrix'],generic['coefficients'])
        ck('implemented generic penalty matrix equals complete native penalty',abs(float(generic_penalty)-fit['report']['penalty'])<1e-12)
        ck('per-output penalties preserve full-panel scale',fit['report']['effective_teacher_penalty']==spec.lambda_teacher/len(panel) and fit['report']['effective_residual_penalty']==spec.lambda_residual/len(panel))
    guard();removal=S.fit_native_complement(fields,contract,shared,spec=spec,guard=guard)
    result['clean_removal_native']=removal['report']
    ck('clean removal has identical parameter dimensions',fit['report']['parameter_dimensions']==removal['report']['parameter_dimensions'])
    ck('clean removal teacher front retains initial tail',all(torch.equal(removal['state']['teacher_front']['predictor_tensors']['encoder.'+k],v) for k,v in shared_before.items()))
    saved=io.BytesIO();S.save_prediction(saved,fit['state']);result['saved_bytes']=saved.getbuffer().nbytes
    saved.seek(0);reloaded=S.load_prediction(saved);direct=S.SavedNative(fit['state'])
    query=raw_field('unseen_constructed_H_no_RNA',2,shift=5.)
    guard();a=direct.predict(query);b=reloaded.predict(query)
    ck('weights-only saved reload unseen full197 H prediction exact',torch.equal(a,b))
    ck('query full-domain identity slicing after complete context',torch.equal(reloaded.predict(query,(query.support_ids[1],)),b[1:2]))
    ck('deployed predictions nonnegative finite',bool(torch.isfinite(b).all() and (b>=0).all()))
    bad=dict(fit['state'],counts=torch.ones(1))
    try:S.SavedNative(bad)
    except ValueError:ck('strict deployment rejects training-array field',True)
    else:raise AssertionError('strict prediction schema')
    ck('no source/private/RNA argument at H-only query',list(__import__('inspect').signature(reloaded.predict).parameters)==['field','target_ids'])
    ck('native source-entry mask weights exact risk',abs(sum(float(((direct.predict(t.h)[t.observed]-t.counts[t.observed])**2).sum())/(2*sum(int(u.observed.sum()) for u in fields if u.source_id==t.source_id)) for t in fields)-fit['report']['native_deployed_risk'])<1e-10)
    # New learned-route seam; the frozen version is preserved in Git1103cc4.
    profiled_spec=replace(spec,backtracks=6,profile_steps=1,profile_initial_step=.001)
    profiled={}
    for mode in ('STAGED_LEARNED_NATIVE_X','DIRECT_NATIVE_TWO_ROUTES'):
        guard();item=S.fit_profiled_native(fields,contract,shared,aux,mode=mode,spec=profiled_spec,guard=guard)
        profiled[mode]=item
        result[mode]=dict(profile=item['profile_report'],native=item['report'],teacher=item['teacher_report'])
        ck(mode+' actual native route update accepted',any(e['accepted'] for e in item['profile_report']['events']))
        ck(mode+' every proposal head refitted and original profiled objective guarded',
            item['profile_report']['head_refit_returned']>=2 and all(e['after']<=e['before'] for e in item['profile_report']['events']))
        ck(mode+' final partial native mapping finite',math.isfinite(item['profile_report']['final_projected_mapping_max']))
        ck(mode+' distinct initial route parameter bytes',item['state']['route_initialization']['teacher_initial_front_signature']!=item['state']['route_initialization']['native_initial_front_signature'])
        ck(mode+' distinct ACTUAL initial H prior functions',item['state']['route_initialization']['actual_initial_max_probability_difference']>0)
    staged,direct_profiled=(profiled[k] for k in ('STAGED_LEARNED_NATIVE_X','DIRECT_NATIVE_TWO_ROUTES'))
    ck('candidate/direct SAME two clean independent starts',staged['state']['route_initialization']==direct_profiled['state']['route_initialization'])
    ck('same-capacity direct trains BOTH routes',direct_profiled['profile_report']['trainable_native_parameter_count']==direct_profiled['profile_report']['full_parameter_count'] and staged['profile_report']['trainable_native_parameter_count']*2==direct_profiled['profile_report']['full_parameter_count'])
    for role in ('teacher_front','native_front'):
        tensors=direct_profiled['state'][role]['predictor_tensors']
        dd=sum(float((tensors['encoder.tail.'+k].double()-v.double()).square().sum()) for k,v in original.items())**.5
        ck('direct native '+role+' actual ORIGINAL14 tail step',dd>0)
    # Snapshot ownership: mutation of the caller's state must not alter a predictor.
    owner_state=copy.deepcopy(direct_profiled['state']);snapshot=S.SavedNative(owner_state)
    old_coeff=snapshot.state['coefficients'].clone();owner_state['coefficients'].zero_()
    ck('saved predictor snapshots caller-owned tensors',torch.equal(snapshot.state['coefficients'],old_coeff))
    serialized=io.BytesIO();S.save_prediction(serialized,direct_profiled['state'])
    code="""import io,sys,json,torch
torch.set_num_threads(2)
from work.research_hub_20261016 import d405_staged_native_v040 as S
from work.research_hub_20261016.d405_full_h_v039_check import raw_field
m=S.load_prediction(io.BytesIO(sys.stdin.buffer.read()))
print(json.dumps(m.predict(raw_field('unseen_constructed_H_no_RNA',2,shift=5.)).tolist()))
"""
    guard();child=subprocess.run([sys.executable,'-c',code],input=serialized.getvalue(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd=ROOT,timeout=max(1.,180-(time.monotonic()-started)))
    if child.returncode:raise RuntimeError('fresh process: '+child.stderr.decode(errors='replace')[-2000:])
    child_prediction=torch.tensor(json.loads(child.stdout),dtype=torch.float64)
    ck('profiled two-route weights-only FRESH PROCESS unseen H equality',torch.equal(snapshot.predict(query),child_prediction))
    # Force deadline AFTER a returned trial refit, before commit. Old head and
    # both original starts must be retained atomically, not trial frontend only.
    def deadline_on_returned_trial():
        guard();frame=__import__('inspect').currentframe().f_back
        if frame.f_code.co_name=='refit' and frame.f_locals.get('warm') is not None and 'result' in frame.f_locals:
            raise TimeoutError('constructed deadline after returned trial refit')
    stopped=S.fit_profiled_native(fields,contract,shared,aux,mode='DIRECT_NATIVE_TWO_ROUTES',spec=profiled_spec,guard=deadline_on_returned_trial)
    result['deadline_rollback_profile']=stopped['profile_report']
    ck('expired returned profile proposal never committed',stopped['profile_report']['status'].startswith('BUDGET_STOPPED') and stopped['profile_report']['head_refit_returned']==2 and stopped['profile_report']['head_refit_committed']==1)
    ck('deadline rollback preserves initial head objective',stopped['report']['objective']==stopped['profile_report']['events'][0]['before'])
    for role in ('teacher_front','native_front'):
        ck('deadline rollback preserves '+role+' original tail',all(torch.equal(stopped['state'][role]['predictor_tensors']['encoder.tail.'+k],v) for k,v in original.items()))
    result['elapsed_seconds']=time.monotonic()-started
    guard()


def paired_input_check(result):
    """Only the affected two-route whole-gradient/checkpoint seam; no fitting."""
    torch.set_num_threads(2);started=time.monotonic()
    def guard():
        if time.monotonic()-started>180:raise TimeoutError('paired constructed CPU180s deadline')
    def ck(name,condition):
        if not bool(condition):raise AssertionError(name)
        result['checks'].append(name)
    fields,contract,aux=constructed_fixture()
    original,origin,receipt=load_original14()
    result['original14']=dict(selected_members=receipt['selected_members'],initial_tail_identity=receipt['initial_tail_identity'])
    config=H.FullHConfig(representation=2,unit_batch=2,checkpoint_tail=True,tail_trainable=True,
        allow_constructed=True,device='cpu',attention_backend='sdpa')
    shared=F.make_shared_front(fields,contract,original,origin,config=config,seed=405040)
    route_t,route_x=S.initialize_route_pair(fields,contract,shared)
    ft,fx=route_t['front'],route_x['front']
    named=[(role+'.'+n,p) for role,f in [('teacher',ft),('native',fx)] for n,p in f.named_parameters() if p.requires_grad]
    params=tuple(p for n,p in named)
    # Fixed lawful coefficient fixture; no head/teacher/native model fit occurs.
    coefficient=torch.tensor([[5.,.4,-.6],[7.,-.3,.8],[3.,.6,.5]],dtype=torch.float64)
    spec=S.StagedSpec();original_signatures=[t.h.signature() for t in fields]
    originals=[];active={'reads':0,'payload':0,'wrapped_seen':False}
    for field in fields:
        provider=field.h.provider;had='read_rows'in provider.__dict__;previous=provider.__dict__.get('read_rows');bound=provider.read_rows
        def copying_read(start,stop,original=bound,provider=provider):
            active['reads']+=1;active['wrapped_seen']|=bool(getattr(provider,'_d405_paired_input_scope',False))
            values={k:v.clone() for k,v in original(start,stop).items()}
            active['payload']+=sum(v.numel()*v.element_size() for v in values.values())
            return values
        provider.read_rows=copying_read;originals.append((provider,had,previous,copying_read))
    def restored():return all(p.read_rows is copied and not getattr(p,'_d405_paired_input_scope',False) for p,h,old,copied in originals)
    def reset_counter():active.update(reads=0,payload=0,wrapped_seen=False)
    def run(share):
        reset_counter();ledger=S.new_input_sharing_ledger();capture=[];saved_raw=[]
        for f in (ft,fx):f.work={k:0 for k in f.work}
        def pack(x):
            if x.dtype==torch.float32 and x.ndim==3 and tuple(x.shape[1:])==(197,768):
                st=x.untyped_storage();saved_raw.append((st.data_ptr(),st.nbytes()))
            return x
        handles=[f.register_forward_hook(lambda module,args,out,role=role:capture.append((role,out.detach().clone()))) for role,f in [('teacher',ft),('native',fx)]]
        try:
            with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):
                value=S._profile_partial(ft,fx,fields,coefficient,spec,train_teacher=True,
                    share_inputs=share,input_ledger=ledger,guard=guard)
                ck(('shared' if share else 'independent')+' provider restored and local cache cleared BEFORE backward',restored() and ledger['active_entries_after_context']==0)
                gradients=torch.autograd.grad(value,params,allow_unused=True)
        finally:
            for h in handles:h.remove()
        metadata=dict(objective=float(value.detach()),underlying_copying_provider_calls=active['reads'],
            copying_provider_returned_payload_bytes=active['payload'],logical_model_raw_batches=sum(f.work['raw_batches'] for f in (ft,fx)),
            checkpoint_raw_argument_saves=len(saved_raw),checkpoint_unique_raw197_storages=len(set(saved_raw)),
            checkpoint_unique_raw197_storage_bytes=sum(size for ptr,size in set(saved_raw)),ledger=ledger)
        return capture,gradients,metadata
    try:
        guard();uncached,gu,mu=run(False);guard();cached,gc,mc=run(True)
        result['independent']=mu;result['shared']=mc
        ck('complete full197 outputs equal across raw sharing',all(a[0]==b[0] and torch.equal(a[1],b[1]) for a,b in zip(uncached,cached)))
        ck('raw source-entry objective exactly unchanged',mu['objective']==mc['objective'])
        atol=2e-5;rtol=2e-5;max_abs=0.;scaled_error=0.
        for (name,p),a,b in zip(named,gu,gc):
            if (a is None)!=(b is None):raise AssertionError('gradient presence '+name)
            if a is not None:
                if not torch.allclose(a,b,atol=atol,rtol=rtol):raise AssertionError('whole parameter gradient '+name)
                max_abs=max(max_abs,float((a-b).abs().max()))
                scaled_error=max(scaled_error,float(((a-b).abs()/(atol+rtol*a.abs())).max()))
        ck('all teacher AND native full197 parameter gradients equal at declared FP32 tolerance',True)
        ck('both actual ORIGINAL14 tail gradient routes remain nonzero',all(any(n.startswith(role+'.tail.') and g is not None and bool((g!=0).any()) for (n,p),g in zip(named,gc)) for role in ('teacher','native')))
        result['gradient_comparison']=dict(atol=atol,rtol=rtol,maximum_absolute_difference=max_abs,maximum_scaled_tolerance_fraction=scaled_error,parameter_tensors=len(named))
        ck('underlying copying reads halved with unchanged logical model batches',mc['underlying_copying_provider_calls']*2==mu['underlying_copying_provider_calls'] and mc['logical_model_raw_batches']==mu['logical_model_raw_batches'])
        ck('checkpoint retained inputs share raw197 storage after cache lifetime',mc['checkpoint_unique_raw197_storages']*2==mu['checkpoint_unique_raw197_storages'] and mc['checkpoint_raw_argument_saves']==mu['checkpoint_raw_argument_saves'])
        ck('all raw roles immutable and original provider signatures unchanged',original_signatures==[t.h.signature() for t in fields] and mc['ledger']['mutation_rejections']==0)
        # Predictions reconstructed from the actual full197 output tensors, with
        # unchanged source-equal means/projection/native coefficients.
        def prediction(capture):
            ps=[v.exp() for role,v in capture if role=='teacher'];xs=[v.exp()[:,:-1] for role,v in capture if role=='native']
            wh=S._h_weights(fields);ts=[p[:,:-1] for p in ps]
            mt=sum((w[:,None]*t).sum(0) for t,w in zip(ts,wh));mx=sum((w[:,None]*x).sum(0) for x,w in zip(xs,wh))
            tc=[t-mt for t in ts];xc=[x-mx for x in xs];A=S._projection(tc,xc,wh,spec.projection_ridge)
            return torch.cat([torch.cat((torch.ones(len(t),1,dtype=torch.float64),t,x-t@A),1)@coefficient.T for t,x in zip(tc,xc)]).clamp_min(0)
        ck('deployed native predictions exactly unchanged by sharing',torch.equal(prediction(uncached),prediction(cached)))
        for no_grad,train_teacher in ((True,True),(False,False)):
            reset_counter();ledger=S.new_input_sharing_ledger()
            with torch.set_grad_enabled(not no_grad):
                value=S._profile_partial(ft,fx,fields,coefficient,spec,train_teacher=train_teacher,input_ledger=ledger,guard=guard)
            ck(('NoGrad' if no_grad else 'single-gradient route')+' bypasses paired cache',ledger['enabled_field_pairs']==0 and not active['wrapped_seen'] and restored())
            del value
        provider=fields[0].h.provider;copy_method=provider.read_rows
        ledger=S.new_input_sharing_ledger()
        try:
            with S.paired_role_inputs(fields[0].h,ft,fx,ledger=ledger,guard=guard):
                provider.read_rows(0,2);raise RuntimeError('constructed mid-pair exception')
        except RuntimeError as exc:
            if str(exc)!='constructed mid-pair exception':raise
        ck('exception restores exact provider instance method and clears cache',provider.read_rows is copy_method and ledger['active_entries_after_context']==0 and ledger['phase_entries_cleared']==1)
        ledger=S.new_input_sharing_ledger()
        try:
            with S.paired_role_inputs(fields[0].h,ft,fx,ledger=ledger,guard=guard):
                data=provider.read_rows(0,2);data['local'].add_(1);provider.read_rows(0,2)
        except RuntimeError as exc:
            if 'mutated'not in str(exc):raise
        else:raise AssertionError('shared raw mutation rejection')
        ck('ephemeral raw tensor mutation rejected and provider restored',restored() and ledger['mutation_rejections']>0)
        ledger=S.new_input_sharing_ledger();bias=ft.context.gate[-1].bias;old_bias=bias.detach().clone()
        try:
            try:
                with S.paired_role_inputs(fields[0].h,ft,fx,ledger=ledger,guard=guard):
                    provider.read_rows(0,2)
                    with torch.no_grad():bias.add_(.001)
                    provider.read_rows(0,2)
            except RuntimeError as exc:
                if 'mutation'not in str(exc):raise
            else:raise AssertionError('parameter mutation reuse rejection')
        finally:
            with torch.no_grad():bias.copy_(old_bias)
        ck('parameter mutation forbids reuse across changed model state',restored() and ledger['mutation_rejections']>0)
        ck('source raw tensors unmodified after all negative cases',original_signatures==[t.h.signature() for t in fields])
    finally:
        for provider,had,previous,copied in originals:
            if had:provider.read_rows=previous
            else:del provider.read_rows
    result['elapsed_seconds']=time.monotonic()-started;guard()


def callback_check(result):
    """Affected accepted-state boundaries only; same constructed full197 fixture."""
    torch.set_num_threads(2);started=time.monotonic()
    def guard():
        if time.monotonic()-started>180:raise TimeoutError('callback constructed CPU180s deadline')
    def ck(name,condition):
        if not bool(condition):raise AssertionError(name)
        result['checks'].append(name)
    def digest(x):
        if isinstance(x,torch.Tensor):return H.tensor_hash(x)
        if isinstance(x,dict):return H.plain_hash({k:digest(v) for k,v in x.items()})
        if isinstance(x,(tuple,list)):return H.plain_hash([digest(v) for v in x])
        return x
    def validate_payload(kind,payload):
        if payload['kind']!=kind or payload['schema']!='d405.accepted_state_callback.v040' or not payload['scientific_acceptance']:
            raise AssertionError('typed accepted payload')
        forbidden={'counts','observed','targets','provider','optimizer','q'}
        def walk(x):
            if isinstance(x,dict):
                if forbidden&set(x):raise AssertionError('training input exposed in callback')
                for v in x.values():walk(v)
            elif isinstance(x,(tuple,list)):
                for v in x:walk(v)
            elif isinstance(x,torch.Tensor):
                if x.device.type!='cpu' or x.requires_grad or x.grad_fn is not None:raise AssertionError('nonowned callback tensor')
            elif x is not None and not isinstance(x,(str,int,float,bool)):raise AssertionError('nonplain callback object')
        walk(payload)
    fields,contract,aux=constructed_fixture();original,origin,receipt=load_original14()
    result['original14']=dict(selected_members=receipt['selected_members'],initial_tail_identity=receipt['initial_tail_identity'])
    config=H.FullHConfig(representation=2,unit_batch=2,checkpoint_tail=True,tail_trainable=True,
        allow_constructed=True,device='cpu',attention_backend='sdpa')
    shared=F.make_shared_front(fields,contract,original,origin,config=config,seed=405040)
    spec=S.StagedSpec(teacher_steps=2,h_steps=1,backtracks=1,h_step=.1,native_gene_block=2,native_steps=32)
    teacher_payloads=[];teacher_hashes=[]
    def teacher_callback(kind,payload):
        validate_payload(kind,payload);teacher_payloads.append(payload);teacher_hashes.append(digest(payload['state']))
    teacher=S.fit_teacher_conditional(fields,contract,shared,aux,spec=spec,guard=guard,on_accept=teacher_callback)
    result['teacher_callback_receipts']=teacher['report']['acceptance_callbacks']
    expected=[('teacher_gem',e['iteration']) for e in teacher['report']['events'] if e['accepted']]
    actual=[(p['kind'],p['accepted_index']) for p in teacher_payloads]
    ck('teacher callbacks exactly match accepted GEM decisions',actual==expected and len(actual)>=1)
    ck('teacher snapshots retain private emissions and frontend only',all(p['state_kind']=='teacher_private_fit' and p['state']['schema']=='d405.accepted_teacher_private.v040' for p in teacher_payloads))
    ck('teacher snapshot remains unchanged through later EM work',all(digest(p['state'])==h for p,h in zip(teacher_payloads,teacher_hashes)))
    ck('last teacher callback matches returned emissions',torch.equal(teacher_payloads[-1]['state']['emissions'],teacher['emissions']))
    result['teacher_callback_trace']=actual;result['teacher_callback_receipts']=teacher['report']['acceptance_callbacks']
    # Clock expiry/publication timeout is administrative AFTER committed native
    # outer acceptance; mutate initial payload to prove it cannot alter math.
    native_payloads=[];expired={'value':False}
    profile_spec=replace(spec,teacher_steps=1,backtracks=6,profile_steps=1)
    def publication_guard():
        guard()
        if expired['value']:raise TimeoutError('constructed postaccept publication drain expired')
    def native_callback(kind,payload):
        validate_payload(kind,payload);native_payloads.append(payload)
        if kind=='native_initial':
            payload['state']['coefficients'].add_(17.)
            payload['state']['projection'].add_(1.)
        elif kind=='native_outer':
            expired['value']=True;raise TimeoutError('constructed incomplete publication')
    native=S.fit_profiled_native(fields,contract,shared,aux,mode='DIRECT_NATIVE_TWO_ROUTES',spec=profile_spec,
        guard=publication_guard,on_accept=native_callback)
    accepted=[('native_initial',-1)]+[('native_outer',e['outer']) for e in native['profile_report']['events'] if e['accepted']]
    trace=[(p['kind'],p['accepted_index']) for p in native_payloads]
    ck('native callbacks exactly match initial and committed outer decisions',trace==accepted and ('native_outer',0) in trace)
    ck('postaccept publication timeout preserves scientific acceptance',native['profile_report']['status'].startswith('BUDGET_STOPPED') and native['profile_report']['events'][0]['accepted'])
    ck('incomplete publication is distinct from completed callbacks',native['profile_report']['acceptance_callbacks']['incomplete']==1 and native['profile_report']['acceptance_callbacks']['completed']==1)
    baseline=S.fit_profiled_native(fields,contract,shared,aux,mode='DIRECT_NATIVE_TWO_ROUTES',spec=profile_spec,guard=guard,on_accept=None)
    ck('None callback math identical despite mutated callback-owned initial payload',digest(native['state'])==digest(baseline['state']))
    query=raw_field('callback_unseen_H_no_RNA',2,shift=5.)
    from_callback=S.SavedNative(native_payloads[-1]['state']);returned=S.SavedNative(native['state'])
    ck('last native callback is self-contained H-only query state',native_payloads[-1]['state_kind']=='native_h_only_prediction' and torch.equal(from_callback.predict(query),returned.predict(query)))
    result['native_callback_trace']=trace;result['native_callback_receipts']=native['profile_report']['acceptance_callbacks']
    result['native_status_after_publication_timeout']=native['profile_report']['status']
    # Deadline AFTER a returned trial but BEFORE scientific commitment: exactly
    # one initial callback, never a native_outer proposal callback.
    expired_trace=[]
    def stop_before_commit():
        guard();frame=__import__('inspect').currentframe().f_back
        if frame.f_code.co_name=='refit' and frame.f_locals.get('warm') is not None and 'result' in frame.f_locals:
            raise TimeoutError('constructed expired uncommitted refit')
    interrupted=S.fit_profiled_native(fields,contract,shared,aux,mode='DIRECT_NATIVE_TWO_ROUTES',spec=profile_spec,
        guard=stop_before_commit,on_accept=lambda kind,payload:expired_trace.append((kind,payload['accepted_index'])))
    ck('zero callback for expired uncommitted native proposal',expired_trace==[('native_initial',-1)] and not interrupted['profile_report']['events'][0]['accepted'])
    # Teacher publication expiry must retain the accepted GEM and private state.
    teacher_expired={'value':False};late_teacher=[]
    def teacher_guard():
        guard()
        if teacher_expired['value']:raise TimeoutError('teacher callback clock expired')
    def late_teacher_callback(kind,payload):
        validate_payload(kind,payload);late_teacher.append(payload);teacher_expired['value']=True
        raise TimeoutError('teacher publication incomplete')
    late=S.fit_teacher_conditional(fields,contract,shared,aux,spec=replace(spec,teacher_steps=1),
        guard=teacher_guard,on_accept=late_teacher_callback)
    ck('teacher publication expiry never rolls back accepted GEM',late['report']['events'][0]['accepted'] and
        late['report']['acceptance_callbacks']['incomplete']==1 and torch.equal(late_teacher[-1]['state']['emissions'],late['emissions']))
    failed=[]
    def failed_publication(kind,payload):
        validate_payload(kind,payload);failed.append((kind,payload['accepted_index']))
        raise OSError('constructed publisher failure, prior durable file untouched by source')
    fixed=S.fit_native_complement(fields,contract,shared,spec=spec,guard=guard,on_accept=failed_publication)
    ck('publisher failure is administrative and retains native accepted state',failed==[('native_initial',-1)] and fixed['report']['acceptance_callbacks']['failed']==1 and bool(torch.isfinite(S.SavedNative(fixed['state']).predict(query)).all()))
    ck('callbacks contain accepted snapshot contract and never trainer resume',all('NOT trainer resume'in p['checkpoint_contract'] for p in teacher_payloads+native_payloads))
    result['expired_uncommitted_trace']=expired_trace;result['teacher_incomplete_receipts']=late['report']['acceptance_callbacks']
    result['failed_publication_receipts']=fixed['report']['acceptance_callbacks']
    result['elapsed_seconds']=time.monotonic()-started;guard()


if __name__=='__main__':
    paired_only='--paired-input-only'in sys.argv
    callback_only='--callback-only'in sys.argv
    pins={n:hashlib.sha256((BASE/n).read_bytes()).hexdigest() for n in (
        'd405_staged_native_v040.py','d405_staged_native_v040_check.py',
        'd405_full_h_v039.py','d405_full_h_fit_v039.py','d405_full_h_original14_v039.py',
        'd405_native_certificates_v040.py','d405_fit_only_qualification_v039.py',
        'd405_conditional_gate_solver_v040.py')}
    result=dict(schema='d405.staged_native_constructed_check.v040',status='RUNNING',checks=[],source_pins=pins,
        scope='CPU bounded constructed full197 roles/counts plus verified ORIGINAL14; no real prefix/count/held data or real fitting/card release',
        scientific_goals='BOTH ACTIVE_UNPROVEN',prior_complete_source_commit='58abdd1',legacy_failed_H_source_commit='3f22565',legacy_fixed_source_commit='1103cc4',
        previous_paired_source_sha256='2944a7765661e4466422fed9ae82a5f6cad79f160d80f7894feb24d633c004bd',
        executed_scope='ACCEPTANCE_CALLBACK_BOUNDARIES_ONLY' if callback_only else 'PAIRED_INPUT_ONLY_NO_MODEL_FIT' if paired_only else 'FULL_CONSTRUCTED_OPERATION')
    try:
        (callback_check if callback_only else paired_input_check if paired_only else main)(result)
        result['status']='PASS_ACCEPTED_STATE_CALLBACK_BOUNDARIES_ONLY' if callback_only else 'PASS_PAIRED_INPUT_WHOLE_GRADIENT_ONLY' if paired_only else 'PASS_CONSTRUCTED_COMPLETE_OPERATION_ONLY'
    except BaseException as exc:
        result.update(status='FAILED_CONSTRUCTED_SEAM',error=repr(exc),traceback=traceback.format_exc())
    result['source_bytes_unchanged']=all(hashlib.sha256((BASE/n).read_bytes()).hexdigest()==s for n,s in pins.items())
    previous=BASE/'d405_staged_native_v040_result.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        history=old.get('prior_attempts',[])+[{k:old[k] for k in ('status','source_pins','error','checks') if k in old}]
        result['prior_attempts']=[dict({k:v for k,v in a.items() if k!='checks'},check_count=len(a['checks'])) if 'checks'in a else a for a in history]
    (BASE/'d405_staged_native_v040_result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))
    if not result['status'].startswith('PASS'):raise SystemExit(1)
