"""Frozen tiny D404 count-supervised construction; no real study or source imports.

Only the adjacent new mathematical core is reused. Known latent rates are held
in diagnostic state, never passed to either training objective/predictor.
"""
from pathlib import Path
import hashlib
import json
import math
import time
import torch
import d404_math_scene as core

DTYPE=torch.float64
CASES=('informative_rearranged','symmetric_uninformative','noisy_unreliable')
TRAIN_SEED=404310
FRESH_SEED=404910
N_TRAIN=3
N_FRESH=8
OUTER=12
LR=.08
RIDGE=.08
INITIAL=core.tensor([.8,.4,.12,.9,.7,.6,.4,-.2])
LOW=core.tensor([0.,0.,0.,.3,0.,0.,0.,-2.])
HIGH=core.tensor([3.,3.,1.,2.,2.,2.,2.,2.])
CONTEXT_INITIAL=core.tensor([.8,.5,.1,.9])
CONTEXT_LOW=core.tensor([0.,0.,0.,.3])
CONTEXT_HIGH=core.tensor([3.,3.,3.,2.])
SPEC={
 'status':'FROZEN_BEFORE_FIRST_EXECUTION',
 'cases':list(CASES),'train_seed':TRAIN_SEED,'fresh_seed':FRESH_SEED,
 'train_episodes_per_case':N_TRAIN,'fresh_episodes_per_case':N_FRESH,
 'native_rows':3,'genes':2,'outer_updates':OUTER,'learning_rate':LR,
 'gamma_ridge_count_squared':RIDGE,'overlap':.72,'core_steps':core.STEPS,
 'core_projection_settings':'unchanged; no loosened qualification',
 'selection':'earliest minimum of initial plus12 visited fitting objectives',
 'controls':['unlearned_local','fixed_fused_niche','fixed_fused_raw_geometry',
             'learned_contextual_retrieval','unshrunk_fixed_fused_niche'],
 'risk_weights':'equal whole-case contribution, equal observed native entries',
 'noisy_bank_law':'10*Poisson(rate/10), query Poisson(rate); reference variance10*rate',
 'noisy_alignment':'independent query RNA-private reversal Bernoulli(.5)',
 'symmetric_alignment':'independent uniformly permuted query molecular states, all H identical',
 'information':'same H/niche descriptors and native coordinates available to all operations',
 'context_control':'local descriptors plus full-query sorted H and coordinate relation profiles',
 'rates':'diagnostic state only; absent from optimizer inputs',
 'no_sweep':True,'runtime_limit_seconds':180}


def episodes(case, split, number, seed):
    generator=torch.Generator(device='cpu').manual_seed(seed)
    out=[]
    for k in range(number):
        base_h=core.tensor([[0.,0.],[1.,.7],[1.,1.4]])
        coords=core.tensor([[0.],[1.],[2.]])
        base_rates=core.tensor([[2.,4.],[8.,15.],[20.,6.]])
        permutation=torch.tensor([0,2,1])
        multiplier=1.
        if case=='symmetric_uninformative':
            base_h=core.tensor([[1.,0.]]*3)
            permutation=torch.randperm(3,generator=generator)
        if case=='noisy_unreliable':
            base_rates=core.tensor([[1.,2.],[2.,3.],[3.,1.]])
            multiplier=10.
        query_h=base_h[permutation].clone()
        query_rates=base_rates[permutation].clone()
        if case=='noisy_unreliable' and float(torch.rand((),generator=generator))<.5:
            query_rates=query_rates[torch.tensor([0,2,1])]
        reference_counts=multiplier*torch.poisson(base_rates/multiplier,generator=generator)
        query_counts=torch.poisson(query_rates,generator=generator)
        mask=torch.ones((3,2),dtype=torch.bool)
        bank={'h':base_h,'counts':reference_counts,'mask':mask,
              'prior':core.tensor([.2,.8/3,.8/3,.8/3])}
        fallback=reference_counts.mean(0)[None,:].expand(3,-1)
        # Distinct entire cases for reference, query, fit and fresh roles.
        episode={'id':f'{case}:{split}:{k}',
          'reference_group':f'{case}:{split}:{k}:reference',
          'query_group':f'{case}:{split}:{k}:query',
          'h':query_h,'coords':coords,'bank_coords':coords,
          'bank':bank,'fallback':fallback,'labels':query_counts,'mask':mask}
        diagnostic={'rates':query_rates,'reference_rates':base_rates,
                    'reference_variance_multiplier':multiplier}
        out.append((episode,diagnostic))
    return out


def local_branch(e):
    # Explicitly unlearned H/niche retrieval, same null and native fallback.
    U=INITIAL[0]*(e['h'][:,None,:]-e['bank']['h'][None,:,:]).square().sum(-1)
    logits=torch.cat((torch.full_like(U[:,:1],-.3),-U),1)/INITIAL[3]
    a=core.tensor([1/3]*3)
    P=a[:,None]*torch.softmax(logits+e['bank']['prior'].log()[None,:],1)
    return core.masked_transfer(P,a,e['bank']['counts'],e['bank']['mask'],e['fallback'])


def scene_branches(e,theta):
    return core.query_branches(e['h'],e['bank'],theta,e['fallback'])


def raw_geometry_branches(e):
    h,bank=e['h'],e['bank']; a=core.tensor([1/3]*3)
    U=INITIAL[0]*(h[:,None,:]-bank['h'][None,:,:]).square().sum(-1)
    cq=torch.cdist(e['coords'],e['coords'])
    cr=torch.cdist(e['bank_coords'],e['bank_coords'])
    iq=int(h[:,0].argmin()); ir=int(bank['h'][:,0].argmin())
    anchor=(cq[:,iq,None]-cr[None,:,ir]).square()
    P,records=core.finite_coupling(U,cq,cr,a,bank['prior'],*INITIAL[1:4],.72,anchor)
    local=local_branch(e)
    if P is None:
        return e['fallback'],local,{'failed_state':True,'projection':records}
    v=core.masked_transfer(P,a,bank['counts'],bank['mask'],e['fallback'])
    Q,_=core.q_and_gradient(P,cq,cr)
    score=-INITIAL[5]*(U*P[:,1:]).sum()/.72-INITIAL[6]*Q/(.72**2)+.2*.72
    w=torch.softmax(torch.stack((score+math.log(.7),INITIAL[7]+math.log(.3))),0)
    return w[0]*v+w[1]*e['fallback'],local,{'failed_state':False,'projection':records}


def contextual_branches(e,theta):
    """Full query/reference contexts, no query RNA: a strong distinct mean class.

    Each row observes its descriptors and sorted relations to ALL other rows.
    This can distinguish the remote-landmark arrangements when H supports it.
    """
    h,r=e['h'],e['bank']['h']
    hc=torch.sort(torch.cdist(h,h,p=1),dim=1).values
    rc=torch.sort(torch.cdist(r,r,p=1),dim=1).values
    xc=torch.sort(torch.cdist(e['coords'],e['coords']),dim=1).values
    yc=torch.sort(torch.cdist(e['bank_coords'],e['bank_coords']),dim=1).values
    U=(theta[0]*(h[:,None,:]-r[None,:,:]).square().sum(-1)+
       theta[1]*(hc[:,None,:]-rc[None,:,:]).square().sum(-1)+
       theta[2]*(xc[:,None,:]-yc[None,:,:]).square().sum(-1))
    a=core.tensor([1/3]*3); bank=e['bank']
    logits=torch.cat((torch.full_like(U[:,:1],-.3),-U),1)/theta[3]
    P=a[:,None]*torch.softmax(logits+bank['prior'].log()[None,:],1)
    joint=core.masked_transfer(P,a,bank['counts'],bank['mask'],e['fallback'])
    return joint,local_branch(e),{'failed_state':False,'projection':[]}


def pack_branches(data,theta,operation):
    js=[]; ls=[]; labels=[]; masks=[]; failures=0; qualifications=0
    for e in data:
        j,l,info=operation(e,theta)
        js.append(j); ls.append(l); labels.append(e['labels']); masks.append(e['mask'])
        failures+=int(info['failed_state'])
        qualifications+=len(info['projection'])
    return (torch.stack(js),torch.stack(ls),torch.stack(labels),torch.stack(masks),
            failures,qualifications)


def objective(data,theta,operation):
    j,l,y,mask,failed,nq=pack_branches(data,theta,operation)
    # Equal whole-case weights, all6 native entries observed per episode.
    W=mask.to(DTYPE)/(len(data)*6)
    loss,gamma,risk=core.profile_gamma(j,l,y,mask,W,RIDGE)
    return loss,gamma,risk,failed,nq


def train(data,initial,lo,hi,operation):
    theta=initial.clone().requires_grad_(); trace=[]; best=None; best_loss=math.inf
    for t in range(OUTER+1):
        loss,gamma,risk,failed,nq=objective(data,theta,operation)
        grad=torch.autograd.grad(loss,theta)[0]
        record={'iteration':t,'loss':float(loss.detach()),'data_risk':float(risk.detach()),
                'gamma':float(gamma),'theta':theta.detach().tolist(),
                'gradient':grad.detach().tolist(),'gradient_norm':float(grad.norm()),
                'failed_states':failed,'projection_calls':nq}
        trace.append(record)
        if record['loss']<best_loss:
            best_loss=record['loss']; best=(theta.detach().clone(),float(gamma),t)
        if t<OUTER:
            theta=(theta-LR*grad).detach().clamp(lo,hi).requires_grad_()
    return best,trace


def assess(paired,theta,gamma,operation):
    observed=[]; expected=[]; ambiguity=[]; failures=0; rows=[]
    for e,diag in paired:
        j,l,info=operation(e,theta)
        prediction=l+gamma*(j-l)
        native_risk=float((prediction-e['labels']).square().mean())
        # Conditional on the independent reference counts, average new-query
        # Poisson risk exactly = squared bias + query variance.
        analytic_risk=float(((prediction-diag['rates']).square()+diag['rates']).mean())
        spread=float((prediction-prediction.mean(0)).abs().max())
        observed.append(native_risk); expected.append(analytic_risk); ambiguity.append(spread)
        failures+=int(info['failed_state'])
        rows.append({'episode':e['id'],'observed_count_mse':native_risk,
                     'conditional_query_poisson_risk':analytic_risk,
                     'prediction':prediction.detach().tolist()})
    return {'observed_count_mse':sum(observed)/len(observed),
            'conditional_query_poisson_risk':sum(expected)/len(expected),
            'max_prediction_row_spread':max(ambiguity),'failed_states':failures,
            'episodes':rows}


def serial_episode(pair):
    e,d=pair
    return {'episode':e['id'],'reference_group':e['reference_group'],'query_group':e['query_group'],
      'query_h':e['h'].tolist(),'reference_h':e['bank']['h'].tolist(),
      'query_counts':e['labels'].tolist(),'reference_counts':e['bank']['counts'].tolist(),
      'diagnostic_only_rates':d['rates'].tolist(),
      'reference_variance_multiplier':d['reference_variance_multiplier']}


def hard_copy_diagnostic(paired):
    observed=[]; marginal_copy=[]; marginal_mean=[]
    for e,d in paired:
        # Diagnostic only; fixed H nearest assignment, no optimized rate path.
        ids=torch.cdist(e['h'],e['bank']['h']).argmin(1)
        hard=e['bank']['counts'][ids]
        observed.append(float((hard-e['labels']).square().mean()))
        rates,ref=d['rates'],d['reference_rates']; v=d['reference_variance_multiplier']
        marginal_copy.append(float((rates+v*ref[ids]+(ref[ids]-rates).square()).mean()))
        marginal_mean.append(float((rates+v*ref.sum(0)[None,:]/9+
                                   (ref.mean(0)[None,:]-rates).square()).mean()))
    return {'hard_H_nearest_observed_mse':sum(observed)/len(observed),
            'hard_H_nearest_marginal_count_risk':sum(marginal_copy)/len(marginal_copy),
            'uniform_reference_mean_marginal_count_risk':sum(marginal_mean)/len(marginal_mean),
            'interpretation':'Analytical diagnostic integrates both bank and query count noise; rates never fit input.'}


def run():
    torch.set_num_threads(1)
    start=time.monotonic()
    results={}
    for ci,case in enumerate(CASES):
        paired=episodes(case,'fit',N_TRAIN,TRAIN_SEED+ci*100)
        fresh=episodes(case,'fresh',N_FRESH,FRESH_SEED+ci*100)
        fit=[e for e,_ in paired]  # rates physically absent from fit data.
        best,trace=train(fit,INITIAL,LOW,HIGH,scene_branches)
        context_best,context_trace=train(fit,CONTEXT_INITIAL,CONTEXT_LOW,CONTEXT_HIGH,contextual_branches)
        def fixed_scene(e,t):return scene_branches(e,INITIAL)
        def fixed_raw(e,t):return raw_geometry_branches(e)
        def local(e,t):
            l=local_branch(e)
            return l,l,{'failed_state':False,'projection':[]}
        controls={}
        for name,operation,theta in (
          ('unlearned_local',local,INITIAL),
          ('fixed_fused_niche',fixed_scene,INITIAL),
          ('fixed_fused_raw_geometry',fixed_raw,INITIAL)):
            _,g,_,_,_=objective(fit,theta,operation)
            controls[name]={'gamma':float(g),'fit':assess(paired,theta,float(g),operation),
                            'fresh':assess(fresh,theta,float(g),operation)}
        ct,cg,selected=context_best
        controls['learned_contextual_retrieval']={'gamma':cg,'selected_iteration':selected,
          'trace':context_trace,'fit':assess(paired,ct,cg,contextual_branches),
          'fresh':assess(fresh,ct,cg,contextual_branches)}
        controls['unshrunk_fixed_fused_niche']={'gamma':1.,
          'fit':assess(paired,INITIAL,1.,scene_branches),
          'fresh':assess(fresh,INITIAL,1.,scene_branches)}
        theta,gamma,selected=best
        learned={'selected_iteration':selected,'theta':theta.tolist(),'gamma':gamma,'trace':trace,
          'parameter_movement_l2':float((theta-INITIAL).norm()),
          'fit':assess(paired,theta,gamma,scene_branches),
          'fresh':assess(fresh,theta,gamma,scene_branches)}
        strongest=min((v['fresh']['observed_count_mse'],k) for k,v in controls.items())
        results[case]={'learned_scene':learned,'controls':controls,
            'fresh_hard_copy_diagnostic':hard_copy_diagnostic(fresh),
            'fresh_observed_best_control_for_description_only':strongest[1],
            'relative_to_that_control':1-learned['fresh']['observed_count_mse']/strongest[0],
            'fit_inputs':[serial_episode(e) for e in paired],
            'fresh_inputs':[serial_episode(e) for e in fresh]}
        print(json.dumps({'case':case,'elapsed_seconds':time.monotonic()-start,
          'scene_gamma':gamma,'selected_iteration':selected,
          'scene_fresh_count_mse':learned['fresh']['observed_count_mse'],
          'context_fresh_count_mse':controls['learned_contextual_retrieval']['fresh']['observed_count_mse']}),flush=True)
        if time.monotonic()-start>SPEC['runtime_limit_seconds']:
            raise RuntimeError('Frozen3minute budget exceeded; no further case execution allowed')
    return {'schema':'d404.synthetic_learning.v1','status':'CONTROLLED_CONSTRUCTION_ONLY',
      'frozen_specification':SPEC,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'core_source_sha256':hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
      'elapsed_seconds':time.monotonic()-start,'results':results,
      'real_goal_evidence':False,'real_data_used':False,
      'limits':['Constructed episodes, not biological donors or actual assay evidence.',
       'Fresh episodes are independent draws from the same invented law, not external data.',
       'N3 training cases and one fixed budget cannot rank general methods.',
       'No sweep, hyperparameter adjustment or rerun-until-gain is authorized.',
       'One gene group, scene/start/overlap core; no production fitter.',
       'Hard-copy analytic diagnostic is not a scientifically matched trained control.']}


if __name__=='__main__':
    result=run()
    path=Path(__file__).with_name('d404_scene_learning_result.json')
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'result':str(path),'elapsed_seconds':result['elapsed_seconds']}))
