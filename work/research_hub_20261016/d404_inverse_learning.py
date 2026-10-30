"""Frozen small synthetic finite-learning diagnostic, never a real benefit test.

Only local code import is the explicitly authorized restricted D404 math core.
"""
import json
import math
from pathlib import Path
import sys
import time

import torch
sys.dont_write_bytecode = True
import d404_math_inverse as core

ROOT = Path(__file__).parent
OUT = ROOT / 'd404_inverse_learning_result.json'
MANIFEST = {
    'id':'d404_inverse_learning', 'status':'FROZEN_BEFORE_EXECUTION',
    'seeds':{'signal_private':40431,'no_H_signal':40432,'stain_transport_flip':40433,'initialization':40434},
    'dimensions':{'fit_cases':8,'fresh_H_cases':24,'n':4,'F':3,'G':2,'tissue_rank':1,'global_tissue':1,'image_private':1,'global_RNA_private':1,'local_RNA_private':1,'q_rank':2},
    'settings':{'steps':120,'learning_rate':0.025,'eta':0.3,'gamma':0.08,'ridge':0.003,'limit':2.2,'dtype':'float64','device':'cpu','threads':1,'deadline_seconds':165,'mask_observation_probability':0.8,'checkpoint':'terminal only; no eval selection'},
    'cases':{
        'signal_private':'Gaussian tissue z_i=.5*z0+epsilon_i; H A=[.9,-.6,.5], private D=[.2,1,.4]; count W=[.7,-.5]; native Poisson clipped-normal law.',
        'no_H_signal':'Same native count law; H A=0 exactly; image private remains. Exact conditional native mean is unconditional.',
        'stain_transport_flip':'Fitting H A=[.45,2.7,2.7] becomes [.45,-2.7,-2.7] at fresh-H assessment; correlated high-variance stain residual and global private image effect. Inverse deliberately fixes D=0 and sigma=.5I. Smaller first channel is transportable. This is an unidentified transport shift from fitting observations alone.'},
    'controls':{
        'conditional_factor':'Rank-one same-feature Gaussian log-mean: local X projection + case-mean X projection, gene loading/bias and gene variance. Analytic clipped-native mean; direct Poisson-mean log score plus same .08 masked native MSE and .003 ridge. Mean-map capacity includes homogeneous inverse local/global rank-one map.',
        'constant':'Gene-specific positive exp(clipped b) constants; same direct Poisson-mean score/MSE/ridge.',
        'opportunity':'Identical fitting H, observed native Y, mask, case normalization,120 fullbatch Adam updates and LR/bounds. No oracle fitting, hypergrid, tuning, restarts, MAP/single draw baseline, or evaluation checkpoint selection. Param counts/cost differ; optimization opportunities equal by declared steps, not runtime.'},
    'bounds':{'theta_except_b':[-3.,3.],'theta_b':[-2.,2.],'phi_h':[-3.,3.],'phi_ell':[-2.,1.],'phi_U':[-1.,1.],'conditional_parameters':[-3.,3.]},
    'evaluation':'Fresh constructed H only. MSE to exact conditional native mean, equal case/index/gene weights. This is excess expected squared count risk, with irreducible count variance removed equally. Also report init/terminal mean changes and fitting terms; no claim from oracle supplied to fitting.',
    'failure_policy':'Stop affected learner on nonfinite objective/gradient/updated parameters; preserve trace and last accepted finite parameters. Global165s cap marks incomplete. No post-outcome scientific algorithm repair/search.'}


def save(result):
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def tensor(values):
    return torch.tensor(values,dtype=torch.float64)


def true_law(name, geom, fresh=False):
    A=tensor([[.9],[-.6],[.5]])
    D=tensor([[.2],[1.],[.4]])
    sigma=.18*torch.eye(3,dtype=torch.float64)
    if name=='no_H_signal':
        A.zero_()
    if name=='stain_transport_flip':
        sign=-1. if fresh else 1.
        A=tensor([[.45],[sign*2.7],[sign*2.7]])
        D=tensor([[0.],[.8],[.8]])
        stain=tensor([0.,1.,1.])
        sigma=torch.diag(tensor([.12,.25,.25]))+1.44*stain[:,None]*stain[None,:]
    return {'A':A,'B':tensor([[.5]]),'D':D,'sigma':sigma,
            'K':.4*torch.eye(4,dtype=torch.float64)+torch.nn.functional.softplus(tensor(.3))*geom,
            'intercept':tensor([0.,0.,0.]),'b':tensor([.45,.3]),'W':tensor([[.7],[-.5]]),'C':tensor([[.25],[.2]]),'V':tensor([[.2],[.3]])}


def generate(law, size, generator):
    cases=[]
    def rand(*shape):
        return torch.randn(*shape,dtype=torch.float64,generator=generator)
    for _ in range(size):
        z=rand(4,1)+rand(1,1)@law['B'].T
        x=z@law['A'].T+rand(1,1)@law['D'].T+torch.linalg.cholesky(law['K'])@rand(4,3)@torch.linalg.cholesky(law['sigma']).T
        t=law['b']+z@law['W'].T+rand(1,1)@law['C'].T+rand(4,1)@law['V'].T
        y=torch.poisson(t.clamp(-2.2,2.2).exp(),generator=generator)
        mask=(torch.rand(4,2,dtype=torch.float64,generator=generator)<.8).to(torch.float64)
        # Fixed ensure paired-case convention, independent of observed count values.
        mask[0,0]=1.
        cases.append((x,y,mask))
    return cases


def initialize():
    gen=torch.Generator().manual_seed(MANIFEST['seeds']['initialization'])
    def rand(*shape):
        return .12*torch.randn(*shape,dtype=torch.float64,generator=gen)
    theta={'A':rand(3,1),'B':tensor([[.1]]),'D':rand(3,1),'sigma_raw':-.5*torch.eye(3,dtype=torch.float64),
           'k_raw':tensor(0.),'intercept':tensor([0.,0.,0.]),'b':tensor([0.,0.]),'W':rand(2,1),'C':rand(2,1),'V':rand(2,1)}
    phis=[{'h':torch.zeros(9,dtype=torch.float64),'ell':torch.full((9,),-.2,dtype=torch.float64),'U':rand(9,2)*.2} for _ in range(8)]
    return theta,phis


def inverse_parameters(theta, phis, name):
    for value in theta.values():
        value.requires_grad_(True)
    if name=='stain_transport_flip':
        with torch.no_grad():
            theta['D'].zero_()
            # unpack_theta produces sigma=(softplus(d)+.2)^2+.1; set .5I.
            theta['sigma_raw'].zero_()
            theta['sigma_raw'].diagonal().fill_(math.log(math.expm1(math.sqrt(.4)-.2)))
        theta['D'].requires_grad_(False)
        theta['sigma_raw'].requires_grad_(False)
    for phi in phis:
        for value in phi.values():
            value.requires_grad_(True)
    return [v for v in theta.values() if v.requires_grad]+[v for phi in phis for v in phi.values()]


def prediction(theta,x,geom):
    return core.query(x,theta,geom)


def conditional_predict(params,x):
    factor=x@params['local']+x.mean(0)@params['global']
    mean=params['b']+factor[:,None]*params['W']
    variance=torch.nn.functional.softplus(params['variance']).expand_as(mean)+.01
    return core.clipped_normal_moments(mean,variance,2.2)[1]


def clone_state(params):
    return [v.detach().clone() for v in params]


def fit(kind,cases,geom,name,deadline):
    theta,phis=initialize()
    if kind=='inverse':
        params=inverse_parameters(theta,phis,name)
        predict=lambda x: prediction(theta,x,geom)
    elif kind=='conditional_factor':
        torch.manual_seed(MANIFEST['seeds']['initialization'])
        cp={'local':tensor([.12,-.09,.07]),'global':tensor([.06,.04,-.05]),'W':tensor([.15,-.1]),'b':tensor([0.,0.]),'variance':tensor([-1.,-1.])}
        params=list(cp.values())
        for v in params:v.requires_grad_(True)
        predict=lambda x: conditional_predict(cp,x)
    else:
        b=tensor([0.,0.]).requires_grad_(True)
        params=[b]
        predict=lambda x: b.clamp(-2.2,2.2).exp().expand(x.shape[0],2)
    initial_predict=[predict(c[0]).detach() for c in cases]
    initial_state=clone_state(params)
    optimizer=torch.optim.Adam(params,lr=.025)
    trace=[]
    status='COMPLETE_FIXED_120_STEPS'
    for step in range(121):
        if time.perf_counter()>deadline:
            status='INCOMPLETE_GLOBAL_TIME_CAP'
            break
        optimizer.zero_grad()
        totals={k:0. for k in ['objective','conditional_elbo','kl','image_evidence','native_mse','ridge','poisson_mean_score']}
        objectives=[]
        for i,(x,y,mask) in enumerate(cases):
            if kind=='inverse':
                obj,parts=core.composite_objective(x,y,mask,theta,phis[i],geom,eta=.3,gamma=.08,ridge=.003)
                metrics={'conditional_elbo':parts['conditional_elbo_per_observed'],'kl':parts['kl'],
                         'image_evidence':parts['image_log_evidence_per_coordinate'],'native_mse':parts['native_mse'],'ridge':parts['ridge']}
            else:
                mu=predict(x)
                score=(mask*(y*mu.log()-mu-torch.lgamma(y+1))).sum()/mask.sum()
                mse=(mask*(y-mu).square()).sum()/mask.sum()
                penalty=.003*sum(v.square().sum() for v in params)
                obj=score-.08*mse-penalty
                metrics={'poisson_mean_score':score,'native_mse':mse,'ridge':penalty}
            objectives.append(obj)
            totals['objective']+=float(obj.detach())/len(cases)
            for key,value in metrics.items():totals[key]+=float(value.detach())/len(cases)
        objective=torch.stack(objectives).mean()
        if not bool(torch.isfinite(objective)):
            status='FAILED_NONFINITE_OBJECTIVE'
            break
        (-objective).backward()
        if not all(v.grad is not None and bool(torch.isfinite(v.grad).all()) for v in params):
            status='FAILED_NONFINITE_OR_MISSING_GRADIENT'
            break
        norms=[float(v.grad.norm()) for v in params]
        trace.append({'step':step,**totals,'gradient_norm':math.sqrt(sum(v*v for v in norms)),
                      'gradient_max_abs':max(float(v.grad.abs().max()) for v in params),
                      'parameter_gradient_norms':norms})
        if step==120:break
        last=clone_state(params)
        optimizer.step()
        with torch.no_grad():
            for v in params:v.clamp_(-3.,3.)
            if kind=='inverse':
                theta['b'].clamp_(-2.,2.)
                for phi in phis:
                    phi['ell'].clamp_(-2.,1.)
                    phi['U'].clamp_(-1.,1.)
            if not all(bool(torch.isfinite(v).all()) for v in params):
                for v,old in zip(params,last):v.copy_(old)
                status='FAILED_NONFINITE_UPDATE_RESTORED_LAST'
                break
    return {'status':status,'trace':trace,'predict':predict,'parameter_count':sum(v.numel() for v in params),
            'parameter_change_norm':math.sqrt(sum(float((v-a).square().sum()) for v,a in zip(params,initial_state))),
            'initial_fit_predictions':initial_predict,'fit_prediction_change_mse':float(torch.stack([(predict(c[0]).detach()-a).square().mean() for c,a in zip(cases,initial_predict)]).mean())}


def main():
    started=time.perf_counter()
    torch.set_num_threads(1)
    # Durable prospective freeze happens before any generation or optimization.
    result={'manifest':MANIFEST,'status':'RUNNING','outcomes':{},
            'endpoint_label':'MEAN_ESTIMATION_ERROR',
            'endpoint_units':'squared native conditional-count-mean units; no raw observed count MSE or irreducible count variance added',
            'family_matching_scope':'Equicorrelated K and fixed n=4 imply exchangeable posterior marginal variance, so constant-by-site gene variance does not remove positional information. Local/global rank-one functional mean form is matched; numeric boxes induce different attainable coefficient/variance sets, so equality of entire bounded families is not claimed.'}
    save(result)
    geom=.75*torch.eye(4,dtype=torch.float64)+.25*torch.ones(4,4,dtype=torch.float64)
    deadline=started+165
    for name,seed in MANIFEST['seeds'].items():
        if name=='initialization':continue
        generator=torch.Generator().manual_seed(seed)
        fitcases=generate(true_law(name,geom),8,generator)
        # Fresh construction uses its own fixed seed; never consumed by optimizer.
        fresh=generate(true_law(name,geom,True),24,torch.Generator().manual_seed(seed+1000))
        law=true_law(name,geom,True)
        with torch.no_grad():
            truth=[core.native_mean(core.h_posterior(x,law['A'],law['B'],law['D'],law['sigma'],law['K'],law['intercept']),law['b'],law['W'],law['C'],law['V'],4,2.2) for x,_,_ in fresh]
        outcomes={'observed_fit_entries':[int(m.sum()) for _,_,m in fitcases],'learners':{}}
        for kind in ['inverse','conditional_factor','constant']:
            # Evaluate initialization separately without giving oracle to fit.
            if kind=='inverse':
                initial_theta,_=initialize()
                initial_mu=[core.query(x,initial_theta,geom).detach() for x,_,_ in fresh]
                if name=='stain_transport_flip':
                    inverse_parameters(initial_theta,[],name)
                    initial_mu=[core.query(x,initial_theta,geom).detach() for x,_,_ in fresh]
            elif kind=='conditional_factor':
                cp={'local':tensor([.12,-.09,.07]),'global':tensor([.06,.04,-.05]),'W':tensor([.15,-.1]),'b':tensor([0.,0.]),'variance':tensor([-1.,-1.])}
                initial_mu=[conditional_predict(cp,x) for x,_,_ in fresh]
            else:initial_mu=[torch.ones_like(v) for v in truth]
            fitted=fit(kind,fitcases,geom,name,deadline)
            with torch.no_grad():
                predicted=[fitted['predict'](x) for x,_,_ in fresh]
                initial_error=float(torch.stack([(p-t).square().mean() for p,t in zip(initial_mu,truth)]).mean())
                terminal_errors=[float((p-t).square().mean()) for p,t in zip(predicted,truth)]
            fitted.pop('predict');fitted.pop('initial_fit_predictions')
            names=list(theta_name for theta_name in ['A','B','D','sigma_raw','k_raw','intercept','b','W','C','V'] if not (name=='stain_transport_flip' and theta_name in ['D','sigma_raw']))
            fitted['gradient_parameter_order']=([f'theta.{k}' for k in names]+[f'phi[{i}].{k}' for i in range(8) for k in ['h','ell','U']]) if kind=='inverse' else (list(cp) if kind=='conditional_factor' else ['b'])
            fitted.update({'fresh_conditional_mean_mse_initial':initial_error,
                           'fresh_conditional_mean_mse_terminal':sum(terminal_errors)/len(terminal_errors),
                           'fresh_case_errors':terminal_errors})
            outcomes['learners'][kind]=fitted
            result['outcomes'][name]=outcomes
            save(result)
            print(name,kind,fitted['status'],fitted['fresh_conditional_mean_mse_initial'],fitted['fresh_conditional_mean_mse_terminal'],flush=True)
    result['elapsed_seconds']=time.perf_counter()-started
    result['status']='COMPLETED_SYNTHETIC_LEARNING_DIAGNOSTIC' if all(v['status']=='COMPLETE_FIXED_120_STEPS' for s in result['outcomes'].values() for v in s['learners'].values()) else 'INCOMPLETE_OR_FAILED_PRESERVED'
    result['interpretation']=['Only eight constructed fitting cases per named law; no donor/sample generalization or real efficacy inference.',
        'Oracle conditional means are assessment only and never objective/initialization/checkpoint inputs.',
        'q is an approximate training posterior; analytic moments do not produce exact count marginal likelihood.',
        'Fresh-H mean error is excess native-count MSE under the declared synthetic law, not a real20% endpoint.',
        'The conditional factor is a strong direct-mean comparator with the same local/global same-feature information; equal steps do not prove each finite fit is adequate.',
        'No tuning or repair based on outcomes; all initial/terminal losses, every-step gradients and failures retained.']
    save(result)
    lines=['# D404 controlled finite inverse learning','','Synthetic learnability diagnostic only. No real validation or production release.','',f"Status: {result['status']}; elapsed {result['elapsed_seconds']:.2f}s.",'','Endpoint: MEAN_ESTIMATION_ERROR to the known conditional native mean. It is not raw observed-count MSE. No irreducible count noise floor is included.','',result['family_matching_scope'],'','| law | learner | initial fresh mean error | terminal fresh mean error | fit objective initial -> terminal |','|---|---|---:|---:|---|']
    for name,out in result['outcomes'].items():
        for kind,v in out['learners'].items():
            tr=v['trace']
            objective=f"{tr[0]['objective']:.6g} -> {tr[-1]['objective']:.6g}" if tr else 'incomplete'
            lines.append(f"| {name} | {kind} | {v['fresh_conditional_mean_mse_initial']:.6g} | {v['fresh_conditional_mean_mse_terminal']:.6g} | {objective} |")
    lines+=['','Manifest was written before generation and learning. Eight fitting and24 independent fresh constructed cases per law; fixed120 steps, no hypergrid/restart. JSON preserves all case errors and every-step objective terms/gradients.','',*result['interpretation']]
    OUT.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
