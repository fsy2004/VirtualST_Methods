"""Independent tiny enumeration and complete invented fit/query contracts only."""
import copy
import ast
from dataclasses import replace
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import time
import torch
from work.research_hub_20261016 import d405_countfield_whole_v040 as C

T=lambda v:torch.tensor(v,dtype=torch.float64)
PRIOR31=dict(status='PASS',count=31,result_sha256='cac94a8201ae9a8f4f3d515abae9b689bf7de997defbbf413fc9a836c6bcb20d',
    source_sha256='8cdfcac41af5f2180615a72ec707ece5bb98301b76d60aa30d486c5744901842',
    checker_sha256='cb39a7f98c5b035ee6a0674ff8202d84e81cf6d610203b2bb9603154271faa63',
    elapsed_seconds=.8008626000009826,process_peak_RSS_bytes=433524736,
    meaning='prior pure-core evidence only; source/check identities retained without a version tree')
PRIOR33=dict(status='PASS',count=33,source_sha256='abd567e6820f0006da5bf365105709fcb7e343c4a749c68de8dffdef5d16643d',
    checker_sha256='83bcaabd4edd9f0c48e7d6b95a046e7f45ddf64f973b6df265d9fd4d7421bee5',
    combined_result_sha256='f3215982e3cd9bd71ade1f06f162716758c9a3dde6e76f607c8e0a6ea00dcdc1',
    pure_elapsed_seconds=.7303316999968956,adapter_count=9,adapter_elapsed_seconds=3.6628888999985065,
    adapter_process_peak_RSS_bytes=847818752,original14_selected_members=14,original14_file_bytes_read=28359424,
    meaning='prior legacy-Gamma pure33 + ONE frozen-original adapter9; not rerun for new Gamma policy')
PRIOR49=dict(status='PASS',count=49,source_sha256='7dd739cc59bfe13237a03b62830024cdf574702035d89740c561200993f26ee0',
    checker_sha256='9d68c4875ceb7062c7113ff69a5eacf0019aa414b4ad81e942d2043062144ea2',
    result_sha256='e1925384c10f4b5f40394721b25d30c11d20a5f6c8f1f792212339a5b308c4e7',
    elapsed_seconds=.9125014999954146,meaning='anchored Gamma Potts source scope before full-pair extension')
PRIOR79=dict(status='PASS',count=79,source_sha256='0dfb6779cf2a4c7196dcb9a687ca9988b5a9d8dcd70323643e52821585978849',
    checker_sha256='a1e6c296ea64274cfb9cc62db0263a9035d1b8b8dcfa232a3c75de9a64e6d763',
    result_sha256='9982edaf83bc4bdb0a7ecbb7cb5b3305e5bc95efca957f3b46395df428b1370b',
    pure_elapsed_seconds=1.851923700000043,adapter_count=9,adapter_elapsed_seconds=3.9392305000001215,
    local_preserved_commit='f5f2478b247eba24ceeda2a97a17a432ee066675',meaning='complete full-pair79 + ONE actual frozen fullK3 adapter9 before shared-bundle seam')
NATIVE79_AST='0028cd210f744b832ed0304cae50ecb41743ffecf063f9dcd4ca30c73a7c29e0'
GAMMA_AST={'prepare_gamma_prior':'b90fee31bc8ef54d9ce25536bc88548245d58ef3dbbd917c654e88de31ea15a6',
    'gamma_penalty':'daad0c6b153bace980365ee40dc10de396368c7e90fa01c1fbe1a295ba1c8572',
    'emission_proposal':'035bcfc27105413dce2cfbc3f6d69063fd89f88dc12fb50588181ec4e531b3a5'}
ADAPTER_AST={'CountFieldNative':'02c3c470f9c05b598f7d0231c9ac71938d92dc755c20ad998637adfef6d291a6',
    '_adapter_state':'eeba6c0eeb9300cc548ad4400a4f42d27a4d9f8e457ad7518554c68e88cf3100',
    '_restore_adapter':'3f8baef31b92adcc9398f46bed3f108c99a3fb91c46d73ce31b1473431559399',
    'fit_full_countfield':'18c9445437f64e29affe3ae02a4d59a91ddb08bf1339f1823ef72df0c8f07f00'}


def historical_frontier_oracle(h,spec):
    """Original tiny cubic scan, independent of the new maintained frontier."""
    trees=[]
    for metric in spec.metrics:
        distance=((h.positions[:,None]-h.positions[None])*T(metric)).square().sum(2)
        admitted={min(range(len(h.ids)),key=lambda i:h.ids[i])};edges=[]
        while len(admitted)<len(h.ids):
            _,_,_,i,j=min((float(distance[i,j]),h.ids[i],h.ids[j],i,j) for i in admitted for j in range(len(h.ids)) if j not in admitted)
            admitted.add(j);edges.append((min(i,j),max(i,j)))
        trees.append(tuple(sorted(edges)))
    return tuple(trees)


def enumerate_tree(u,pair,edges):
    n,K=u.shape;states=list(itertools.product(range(K),repeat=n));scores=[]
    for z in states:scores.append(sum(u[i,z[i]] for i in range(n))+sum(pair[e,z[i],z[j]] for e,(i,j) in enumerate(edges)))
    scores=torch.stack(scores);logZ=torch.logsumexp(scores,0);prob=torch.softmax(scores,0)
    nodes=torch.zeros(n,K,dtype=torch.float64);eb=torch.zeros(len(edges),K,K,dtype=torch.float64)
    for z,p in zip(states,prob):
        for i,k in enumerate(z):nodes[i,k]+=p
        for e,(i,j) in enumerate(edges):eb[e,z[i],z[j]]+=p
    return logZ,nodes,eb,states,scores


def enumerate_joint(field,theta,emissions,spec,trees):
    """Independent scalar Poisson likelihood for EVERY tree,scale,Z tuple."""
    alpha=torch.softmax(theta['mix'],0);records=[];logweights=[]
    for r,edges in enumerate(trees):
        u,b=C.potentials(field.h,theta,edges,spec);logZ,_,_,states,energies=enumerate_tree(u,b,edges)
        for q,(d,pi) in enumerate(zip(spec.dgrid,spec.dprior)):
            for z,energy in zip(states,energies):
                score=alpha[r].log()+torch.log(T(pi))+energy-logZ
                for i in range(len(z)):
                    for g in range(field.y.shape[1]):
                        if bool(field.mask[i,g]):
                            mean=d*emissions[z[i],g];y=field.y[i,g]
                            score=score+y*mean.log()-mean-torch.lgamma(y+1)
                records.append((r,q,z));logweights.append(score)
    logweights=torch.stack(logweights);loglike=torch.logsumexp(logweights,0);prob=torch.softmax(logweights,0)
    masses=torch.zeros(len(trees),len(spec.dgrid),dtype=torch.float64)
    nodes=torch.zeros(len(trees),len(spec.dgrid),len(field.h.ids),spec.states,dtype=torch.float64)
    for (r,q,z),p in zip(records,prob):
        masses[r,q]+=p
        for i,k in enumerate(z):nodes[r,q,i,k]+=p
    return loglike,masses,nodes,records,prob


def main():
    torch.set_num_threads(1);start=time.perf_counter();checks=[]
    def ck(name,value):
        if not bool(value):raise AssertionError(name)
        checks.append(name)
    def close(a,b):return torch.allclose(a,b,atol=2e-11,rtol=2e-11)
    def reject(name,fn):
        try:fn()
        except (ValueError,RuntimeError):ck(name,True)
        else:raise AssertionError(name)
    spec=C.CountFieldSpec(interaction_family='potts',teacher_steps=2,teacher_h_steps=1,native_steps=2,native_qp_steps=32,gene_block=2,native_upper=20.,emission_upper=20.)
    h=C.CoreH(('a','b','c','d'),T([[0.,0.],[1.,0.],[0.,1.],[1.1,1.2]]),T([[-.2,.7],[.1,-.4],[.6,.2],[-.3,-.1]]))
    field=C.CoreCounts(h,'patientA',T([[0.,2.],[1.,float('nan')],[4.,0.],[float('nan'),float('nan')]]),torch.tensor([[1,1],[1,0],[1,1],[0,0]],dtype=torch.bool),assay_id='complete_slide_A')
    theta=dict(unary=T([[.3,-.2],[.2,.1],[-.1,.1]]),edge=T([.3,-.2,.1]),mix=T([.2,-.1]))
    cT=T([[.4,2.],[3.,.8]]);trees=C.geometry_trees(h,spec)
    tied=C.CoreH(('z','a','m','b','c'),T([[0.,0.],[0.,0.],[1.,0.],[0.,1.],[1.,1.]]),torch.zeros(5,2,dtype=torch.float64))
    coincident=C.CoreH(tied.ids,torch.zeros(5,2,dtype=torch.float64),tied.x)
    ck('quadratic_frontier_Prim_matches_independent_original_tie_oracle',all(C.geometry_trees(v,spec)==historical_frontier_oracle(v,spec) for v in (h,tied,coincident)))
    scaled=C.CoreH(h.ids,h.positions*200.,h.x)
    ck('H_only_edge_distance_unit_avoids_pixel_scale_collapse',C.geometry_trees(scaled,spec)==trees and close(C.potentials(h,theta,trees[0],spec)[1],C.potentials(scaled,theta,trees[0],spec)[1]))
    for r,edges in enumerate(trees):
        u,b=C.potentials(h,theta,edges,spec);ez,en,ee,_,_=enumerate_tree(u,b,edges)
        ck('symmetric_centered_pair_potentials_'+str(r),close(b,b.transpose(1,2)) and close(b.sum(1),torch.zeros(len(edges),2,dtype=torch.float64)))
        for root in range(4):
            bp=C.tree_sum_product(u,b,edges,root=root)
            ck('independent_partition_node_edge_enumeration_tree'+str(r)+'_root'+str(root),close(bp['logZ'],ez) and close(bp['nodes'],en) and close(bp['edges'],ee))
    exact_l,exact_mass,exact_nodes,_,_=enumerate_joint(field,theta,cT,spec,trees)
    post=C.count_posterior(field,theta,cT,spec,trees)
    actual_nodes=torch.stack([torch.stack([v['nodes'] for v in row]) for row in post['components']])*post['weights'][:,:,None,None]
    ck('full_R2_Q3_K2_N4_joint_count_posterior_independent_enumeration',close(post['loglike'],exact_l) and close(post['weights'],exact_mass) and close(actual_nodes,exact_nodes))
    ck('emission_NKG_contractions_once_per_E_reused_all_Q_trees',post['emission_contractions']==1)
    ell=C.emission_terms(field,cT,spec)
    ck('missing_full_row_no_emission_observed_zero_negative_rate_information',torch.equal(ell[:,3],torch.zeros(3,2,dtype=torch.float64)) and bool((ell[:,2]<0).any()))
    # Full Poisson total-state association survives summing over shared scale.
    one_h=C.CoreH(('only',),T([[0.,0.]]),T([[0.,0.]]))
    one=C.CoreCounts(one_h,'A',T([[0.]]),torch.ones(1,1,dtype=torch.bool),assay_id='complete_single_support_slide')
    flat=dict(unary=torch.zeros(3,2,dtype=torch.float64),edge=torch.zeros(3,dtype=torch.float64),mix=torch.zeros(2,dtype=torch.float64))
    p0=C.count_posterior(one,flat,T([[1.],[4.]]),spec)
    marginal=sum(p0['weights'][r,q]*comp['nodes'][0,0] for r,row in enumerate(p0['components']) for q,comp in enumerate(row))
    ck('state_total_N_covariance_forbids_H_prior_cancellation',float(marginal)>.7 and abs(float(marginal)-.5)>.2)
    # Discarding tree identity hides positive KL when components coincide.
    reference_theta=copy.deepcopy(flat);reference_theta['mix']=T([.8,.2]).log()
    candidate=copy.deepcopy(flat);candidate['mix']=T([.2,.8]).log()
    reference=C.detached(C.prior_field(h,reference_theta,spec,trees))
    identityKL=C.augmented_prior_kl(reference,h,candidate,spec,trees)
    ck('augmented_KL_retains_tree_identity_when_Z_mixture_equal',close(reference['gamma'],C.prior_field(h,candidate,spec,trees)['gamma']) and abs(float(identityKL)-.6*torch.log(T(4.)).item())<1e-12)
    # Exact posterior/prior H-gradient identity, with original support weight.
    active={k:v.clone().requires_grad_() for k,v in theta.items()}
    marginal_loss=-C.count_posterior(field,active,cT,spec,trees)['loglike']/4
    g1=torch.autograd.grad(marginal_loss,tuple(active.values()))
    expected=C.expected_prior_nll(C.detached(post),h,active,spec,trees)/4
    g2=torch.autograd.grad(expected,tuple(active.values()))
    ck('dimension_stable_per_support_teacher_gradient_matches_full_marginal',all(close(a,b) for a,b in zip(g1,g2)))
    h2=C.CoreH(('e','f','g'),T([[0.,0.],[.8,.2],[.2,1.]]),T([[.3,.4],[-.5,.2],[.7,-.3]]))
    f2=C.CoreCounts(h2,'patientB',T([[0.,3.],[2.,0.],[1.,1.]]),torch.ones(3,2,dtype=torch.bool),assay_id='complete_slide_B')
    fields=(field,f2);aw,ew=C.source_weights(fields)
    ck('uneven_masks_support_teacher_vs_entry_native_weighting',aw==[1/8,1/6] and abs(ew['patientA']-.1)<1e-15 and abs(ew['patientB']-1/12)<1e-15)
    alltrees=[C.geometry_trees(f.h,spec) for f in fields]
    posts=[C.detached(C.count_posterior(f,theta,cT,spec,t)) for f,t in zip(fields,alltrees)]
    prior=C.prepare_gamma_prior(fields,aw,spec)
    proposal=C.emission_proposal(fields,posts,aw,cT,spec,prior)
    def emission_surrogate(c):
        value=C.gamma_penalty(c,spec,prior)
        for f,p,a in zip(fields,posts,aw):
            e=C.emission_terms(f,c,spec)
            for r,row in enumerate(p['components']):
                for q,component in enumerate(row):value=value-a*p['weights'][r,q]*(component['nodes']*e[q]).sum()
        return value
    ck('unknown_all_gene_Gamma_Poisson_EM_proposal_reduces_original_weighted_surrogate',float(emission_surrogate(proposal))<=float(emission_surrogate(cT)))
    # New prior units: independent weighted pooled anchors, no 1/G attenuation.
    ck('anchored_gene_prior_exact_unequal_source_mask_units',close(prior['exposure'],T([7/8,3/4])) and close(prior['pooled_mean'],T([9/7,11/9])) and close(prior['tau'],.01*prior['exposure']/2))
    blocked=C.prepare_gamma_prior(fields,aw,replace(spec,gene_block=1))
    ck('anchored_gene_block_matches_dense_sufficient_statistics',all(torch.equal(prior[k],blocked[k]) for k in ('exposure','pooled_mean','tau','log_power')))
    point=cT.clone().requires_grad_();penalty=C.gamma_penalty(point,spec,prior)
    derivative=torch.autograd.grad(penalty,point)[0]
    ck('anchored_penalty_autograd_exact_mode_not_mean_derivative',close(derivative,prior['tau'][None]*(1-prior['pooled_mean'][None]/point)))
    U=torch.zeros_like(cT);V=torch.zeros_like(cT)
    for f,a,ts in zip(fields,aw,alltrees):
        _,_,_,records,probabilities=enumerate_joint(f,theta,cT,spec,ts)
        for (r,q,z),p in zip(records,probabilities):
            for i,k in enumerate(z):
                for g in range(2):
                    if bool(f.mask[i,g]):
                        U[k,g]+=a*p*f.y[i,g];V[k,g]+=a*p*spec.dgrid[q]
    independent=((U+prior['tau']*prior['pooled_mean'])/(V+prior['tau'])).clamp(spec.emission_lower,spec.emission_upper)
    ck('anchored_Mstep_vs_independent_full_joint_enumeration_statistics',close(proposal,independent))
    optgrad=(V+prior['tau'])-(U+prior['log_power'])/proposal
    ck('anchored_box_optimum_derivative_KKT',bool(torch.where(proposal<=spec.emission_lower,optgrad>=-1e-10,torch.where(proposal>=spec.emission_upper,optgrad<=1e-10,optgrad.abs()<1e-10)).all()))
    # Replicated rows test normalization algebra ONLY, not repeated-observation law.
    duplicate=[]
    for f in fields:
        ids=tuple(s+':copy'+str(i) for i in range(2) for s in f.h.ids)
        duplicate.append(C.CoreCounts(C.CoreH(ids,f.h.positions.repeat(2,1),f.h.x.repeat(2,1)),f.source,f.y.repeat(2,1),f.mask.repeat(2,1),assay_id=f.assay_id))
    dup_weights,_=C.source_weights(duplicate);dup_prior=C.prepare_gamma_prior(duplicate,dup_weights,spec)
    ck('support_replication_prior_anchor_units_only_not_likelihood_invariance',all(close(prior[k],dup_prior[k]) for k in ('exposure','pooled_mean','tau','log_power')))
    expanded=tuple(C.CoreCounts(f.h,f.source,torch.cat((f.y,f.y[:,:1]),1),torch.cat((f.mask,f.mask[:,:1]),1),assay_id=f.assay_id) for f in fields)
    exp_prior=C.prepare_gamma_prior(expanded,aw,spec);expanded_c=torch.cat((cT,cT[:,:1]),1)
    expanded_proposal=C.emission_proposal(expanded,posts,aw,expanded_c,spec,exp_prior)
    ck('G_replication_fixed_q_prior_and_isolated_Mstep_no_G_division',all(close(prior[k],exp_prior[k][:2]) for k in ('exposure','pooled_mean','tau','log_power')) and close(expanded_proposal[:,:2],proposal))
    changed_post=C.count_posterior(expanded[0],theta,expanded_c,spec,trees)
    ck('gene_replication_is_actual_posterior_evidence_not_invariance_claim',not close(changed_post['weights'],post['weights']))
    # Independent reconstruction of exact seeded weighted partition initializer.
    init_theta,init_c=C.initial_parameters(fields,spec,prior,aw);gen=torch.Generator().manual_seed(spec.seed)
    torch.randn(3,2,dtype=torch.float64,generator=gen);torch.randn(3,dtype=torch.float64,generator=gen)
    direction=torch.randn(2,dtype=torch.float64,generator=gen);isum=torch.zeros(2,2,dtype=torch.float64);iexp=isum.clone()
    for f,a in zip(fields,aw):
        order=torch.argsort(f.h.x@direction,stable=True)
        for rank,i in enumerate(order):
            k=rank*2//len(order)
            for g in range(2):
                if bool(f.mask[i,g]):isum[k,g]+=a*f.y[i,g];iexp[k,g]+=a
    expected_init=((isum+prior['log_power'])/(iexp+prior['tau'])).clamp(spec.emission_lower,spec.emission_upper)
    expected_init=(expected_init*torch.exp(.03*torch.randn(2,2,dtype=torch.float64,generator=gen))).clamp(spec.emission_lower,spec.emission_upper)
    if not close(init_c,expected_init):raise AssertionError('weighted initializer discrepancy: '+repr(dict(actual=init_c.tolist(),expected=expected_init.tolist(),weights=aw,prior_mode=prior['pooled_mean'].tolist())))
    ck('initialization_uses_same_weighted_counts_exposure_and_prior_units',True)
    legacy8=replace(spec,states=8,dgrid=(1.,),dprior=(1.,),gamma_policy='legacy_fixed')
    flat8=dict(unary=torch.zeros(3,8,dtype=torch.float64),edge=torch.zeros(3,dtype=torch.float64),mix=torch.zeros(2,dtype=torch.float64))
    prior8=C.prepare_gamma_prior((one,),(1.,),legacy8);posts8=[C.detached(C.count_posterior(one,flat8,torch.ones(8,1,dtype=torch.float64),legacy8))]
    old=C.emission_proposal((one,),posts8,(1.,),torch.ones(8,1,dtype=torch.float64),legacy8,prior8)
    anchored8=replace(legacy8,gamma_policy='anchored_gene_MODE');newprior8=C.prepare_gamma_prior((one,),(1.,),anchored8)
    new=C.emission_proposal((one,),posts8,(1.,),torch.ones(8,1,dtype=torch.float64),anchored8,newprior8)
    ck('legacy_valid_zero_gene_079936_counterexample_and_new_exact_floor',close(old,T([[.01/(.125+.0001)]]).repeat(8,1)) and torch.equal(new,torch.full((8,1),spec.emission_lower,dtype=torch.float64)))
    permutation=torch.tensor([1,0]);permuted_c=cT[permutation]
    permuted_theta=dict(unary=theta['unary'][:,permutation],edge=theta['edge'],mix=theta['mix'])
    perm_posts=[C.detached(C.count_posterior(f,permuted_theta,permuted_c,spec,t)) for f,t in zip(fields,alltrees)]
    ck('anchored_Mstep_state_permutation_equivariance',close(C.emission_proposal(fields,perm_posts,aw,permuted_c,spec,prior),proposal[permutation]))
    # Complete finite fit: no known labels/emissions supplied, then query solely H.
    fit=C.fit_core(fields,('gene1','gene2'),spec=spec)
    report=fit['report'];teacher=report['teacher'];native=report['native']
    ck('weighted_GEM_original_marginal_guard_and_separate_native_endpoint',teacher['final']<=teacher['initial']+1e-12 and native['final']<=native['initial']+1e-12 and report['teacher_native_emissions_separate'])
    ck('anchors_fixed_once_in_private_teacher_provenance',all(torch.equal(fit['private_teacher_checkpoint']['fixed_gamma_prior'][k],prior[k]) for k in ('exposure','pooled_mean','tau','log_power')) and fit['private_teacher_checkpoint']['fixed_gamma_prior']['panel']==('gene1','gene2') and 'fixed_gamma_prior' not in fit['state'])
    ck('native_KL_and_nonincrease_guards_on_all_accepted_trials',all(not t['accepted'] or (t['augmented_teacher_KL_per_support']<=spec.native_kl_delta and t['native_objective']<=native['initial']+1e-12) for e in native['events'] for t in e['trials']))
    ck('all_genes_native_quadratic_certificate_and_all_H_support_coverage',native['certificate']['outputs']==2 and native['certificate']['guarded_excess_upper_bound']>=0 and report['native_nodes']==7 and report['unobserved_rows']==1)
    # Independently enumerate each constrained K2 native quadratic active set.
    gamma=[]
    for f,ts in zip(fields,alltrees):
        alpha=torch.softmax(fit['state']['theta']['mix'],0);gm=torch.zeros(len(f.h.ids),2,dtype=torch.float64)
        for a,edges in zip(alpha,ts):
            u,b=C.potentials(f.h,fit['state']['theta'],edges,spec)
            _,nm,_,_,_=enumerate_tree(u,b,edges);gm+=a*nm
        gamma.append(gm)
    optimum=0.
    for g in range(2):
        H=torch.eye(2,dtype=torch.float64)*spec.native_ridge/2;r=torch.zeros(2,dtype=torch.float64);constant=0.
        for f,z in zip(fields,gamma):
            z=z[f.mask[:,g]];yy=f.y[f.mask[:,g],g];w=ew[f.source]
            H+=w*z.T@z;r+=w*z.T@yy;constant+=w*float(yy.square().sum())
        candidates=[]
        for status in itertools.product((-1,0,1),repeat=2):
            free=[i for i,s in enumerate(status) if s==0];fixed=[i for i,s in enumerate(status) if s!=0]
            a=torch.zeros(2,dtype=torch.float64)
            for i in fixed:a[i]=0. if status[i]<0 else spec.native_upper
            if free:a[free]=torch.linalg.solve(H[free][:,free],r[free]-H[free][:,fixed]@a[fixed])
            if bool(((a>=0)&(a<=spec.native_upper)).all()):candidates.append(float(a@H@a-2*r@a)+constant)
        optimum+=min(candidates)
    excess=native['final']-optimum
    ck('native_masked_source_entry_excess_upper_bound_vs_independent_box_optimum',excess>=-1e-10 and excess<=native['certificate']['guarded_excess_upper_bound']+1e-10)
    # Same-information clean direct/removal is a separate callable operation.
    removal=C.fit_core(fields,('gene1','gene2'),spec=spec,teacher_enabled=False)
    ck('direct_native_removal_complete_same_capacity_no_teacher',removal['state']['theta']['unary'].shape==fit['state']['theta']['unary'].shape and removal['report']['teacher']['status']=='DIRECT_NATIVE_REMOVAL_NO_TEACHER')
    pred=fit['model'].predict(h);subset=fit['model'].predict(h,('d','a'))
    ck('H_only_all_support_prediction_then_ID_slice',pred.shape==(4,2) and close(subset,pred[[3,0]]) and bool((pred>=0).all()))
    reject('query_count_object_rejected',lambda:fit['model'].predict(field))
    state=fit['model'].state();buffer=io.BytesIO();torch.save(state,buffer);buffer.seek(0)
    restored=C.CountFieldNative(torch.load(buffer,weights_only=True,map_location='cpu'))
    ck('weights_only_persistence_fresh_H_query_without_teacher_RNA',torch.equal(restored.predict(h),pred) and not any(k in state for k in ('cT','counts','y','posterior','teacher_theta')))
    zero=C.CoreCounts(h,'zero',torch.zeros(4,2,dtype=torch.float64),torch.tensor([[1,1],[1,1],[0,0],[1,1]],dtype=torch.bool),assay_id='complete_zero_slide')
    zero_fit=C.fit_core((zero,),('gene1','gene2'),spec=replace(spec,teacher_steps=1,native_steps=1))
    ck('all_zero_counts_and_absent_row_preserved_finite_query',float(zero_fit['model'].predict(h).abs().max())==0 and zero_fit['report']['native_nodes']==4 and zero_fit['report']['observed_zeros']==6)
    ck('anchored_zero_gene_teacher_floor_is_numerical_not_measured_zero',torch.equal(zero_fit['private_teacher_checkpoint']['cT'],torch.full((2,2),spec.emission_lower,dtype=torch.float64)) and zero_fit['report']['gamma_prior']['zero_gene_numerical_floor_mass_per_support']==2*spec.emission_lower)
    legacy=replace(spec,gamma_policy='legacy_fixed')
    cn0,cert0=C.refit_native(fields,theta,spec,alltrees,ew);cn1,cert1=C.refit_native(fields,theta,legacy,alltrees,ew)
    ck('native_cN_KL_unchanged_for_identical_supplied_theta_under_prior_policies',torch.equal(cn0,cn1) and cert0==cert1 and close(C.augmented_prior_kl(reference,h,candidate,spec,trees),C.augmented_prior_kl(reference,h,candidate,legacy,trees)))
    invalid=C.CoreCounts(h,'bad',field.y,field.mask&torch.tensor([[True,False]]),assay_id='unsupported_gene_slide')
    reject('gene_without_measurements_fail_closed',lambda:C.fit_core((invalid,),('gene1','gene2'),spec=spec))
    reject('same_assay_fragments_not_treated_as_independent_scale_draws',lambda:C.fit_core((field,replace(f2,assay_id=field.assay_id)),('gene1','gene2'),spec=spec))
    reject('invalid_fixed_scale_mean_gauge_fail_closed',lambda:replace(spec,dgrid=(1.,2.,3.)).validate())
    reject('epsilon_zero_rejected_proper_Gamma_policy',lambda:replace(spec,gamma_epsilon=0.).validate())
    parsed=ast.parse(Path(__file__).with_name('d405_countfield_whole_v040.py').read_text(encoding='utf-8'))
    actual_ast={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in parsed.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in ADAPTER_AST}
    normalized=copy.deepcopy(next(n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='fit_full_countfield'))
    index=next(i for i,arg in enumerate(normalized.args.kwonlyargs) if arg.arg=='teacher_bundle')
    normalized.args.kwonlyargs.pop(index);normalized.args.kw_defaults.pop(index)
    normalized.body=[n for n in normalized.body if not (isinstance(n,ast.If) and 'teacher_bundle' in ast.unparse(n.test))]
    for node in ast.walk(normalized):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='fit_core':node.keywords=[k for k in node.keywords if k.arg!='teacher_bundle']
    normalized_hash=hashlib.sha256(ast.dump(normalized,include_attributes=False).encode()).hexdigest()
    ck('query_adapter_AST_unchanged_except_explicit_bundle_forwarding',actual_ast['CountFieldNative']==NATIVE79_AST and all(actual_ast[k]==ADAPTER_AST[k] for k in ('_adapter_state','_restore_adapter')) and normalized_hash==ADAPTER_AST['fit_full_countfield'])
    gamma_ast={n.name:hashlib.sha256(ast.dump(n,include_attributes=False).encode()).hexdigest() for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name in GAMMA_AST}
    ck('anchored_Gamma_functions_AST_unchanged_by_interaction_extension',gamma_ast==GAMMA_AST)
    witness=full_family_checks(ck,fields,spec)
    shared_teacher_checks(ck,fields,spec)
    from work.research_hub_20261016.d405_fit_only_qualification_v039 import host_memory
    memory=host_memory()
    ck('bounded_CPU_peak_process_memory_below_075GiB',memory['peak_RSS_bytes']<.75*1024**3)
    paths=[Path(__file__),Path(__file__).with_name('d405_countfield_whole_v040.py')]
    result=dict(schema='d405.poisson_countfield_constructed.v040',status='PASS',count=len(checks),checks=checks,
        elapsed_seconds=time.perf_counter()-start,CPU_threads=1,model_reads=False,original14_reads=False,real_arrays=False,real_fits=False,
        process_peak_RSS_bytes=memory['peak_RSS_bytes'],prior_failed_attempts=[dict(stage='independent_weighted_initializer',attempts=2,
            reason='fractional Python source weight times integer mask sum used default FP32; explicit FP64 exposure sums repaired in prior and initializer',
            observed_max_discrepancy=3.60264948984268e-8)],prior_evidence=[PRIOR31,PRIOR33,PRIOR49,PRIOR79],
        adapter_interface_AST=actual_ast,actual_current_policy_adapter_reexecuted=False,
        actual_full197_adapter_tested='historical fullK3 adapter9 only; unchanged query/helper AST + bundle-only forwarding attested',
        adapter_bundle_only_normalized_AST=normalized_hash,anchored_Gamma_AST=gamma_ast,invented_fixed_unary_capability=witness,
        scientific_status='Both full goals ACTIVE_UNPROVEN; no useful increment/novelty claim',
        unresolved='GNN owner must delegate authoritative C bundle helpers and consume identical bundle; real grouped benefit unproved',
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    result['pure_core']=dict(status='PASS',count=len(checks),elapsed_seconds=result['elapsed_seconds'],
        process_peak_RSS_bytes=memory['peak_RSS_bytes'],model_reads=False,original14_reads=False)
    Path(__file__).with_name('d405_countfield_whole_v040_result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))


def full_family_checks(ck,fields,base):
    close=lambda a,b:torch.allclose(a,b,atol=3e-10,rtol=3e-10)
    full=replace(base,states=3,interaction_family='full_symmetric_centered',teacher_steps=1,native_steps=1,backtracks=4,native_qp_steps=16)
    potts=replace(full,interaction_family='potts');aw,ew=C.source_weights(fields)
    p3=C.prepare_gamma_prior(fields,aw,full);pt,pc=C.initial_parameters(fields,potts,p3,aw);ft,fc=C.initial_parameters(fields,full,p3,aw)
    center=C.centered_identity(3)
    ck('full_initialization_exact_matched_seed_Potts_embedding_no_residual_draw',torch.equal(pt['unary'],ft['unary']) and torch.equal(pt['mix'],ft['mix']) and torch.equal(pc,fc) and torch.equal(ft['edge'],pt['edge'][:,None,None]*center[None]) and float(C.interaction_residual(ft['edge']).abs().max())<1e-15)
    ck('matched_Potts_Frobenius_penalty_no_duplicate_norm',close(C.theta_penalty(pt,potts),C.theta_penalty(ft,full)) and close(C.theta_penalty(ft,replace(full,interaction_residual_ridge=7.)),C.theta_penalty(ft,full)))
    f=fields[0];h=f.h;trees=C.geometry_trees(h,full)
    priorp=C.prior_field(h,pt,potts,trees);priorf=C.prior_field(h,ft,full,trees)
    ck('nested_Potts_initial_prior_teacher_native_mean_objective_equal',close(priorp['gamma'],priorf['gamma']) and close(priorp['gamma']@pc,priorf['gamma']@fc) and close(C.teacher_objective(fields,pt,pc,potts,[C.geometry_trees(v.h,potts) for v in fields],aw,p3),C.teacher_objective(fields,ft,fc,full,[C.geometry_trees(v.h,full) for v in fields],aw,p3)))
    A=T([[[5.,-2.,1.],[.3,1.,-4.],[2.,-.1,3.]],[[1.,2.,3.],[-1.,.2,4.],[.4,.9,2.]],[[0.,1.,2.],[1.,0.,-3.],[2.,-3.,0.]]])
    projected=C.project_interactions(A,full);radius=full.interaction_bound*math.sqrt(2)
    ck('exact_symmetric_center_radial_norm_projection_idempotent',close(projected,projected.transpose(1,2)) and float(projected.sum(2).abs().max())<1e-14 and bool((projected.square().sum((1,2)).sqrt()<=radius+1e-13).all()) and close(C.project_interactions(projected,full),projected))
    for i in range(3):
        raw=center@((A[i]+A[i].T)/2)@center;expected=raw*min(1.,radius/float(raw.norm()))
        ck('independent_radial_projection_formula_feature'+str(i),close(projected[i],expected))
    v=T([.3,-.2,.8]);shift=v[:,None]+v[None,:]
    ck('projection_removes_symmetric_row_column_gauge',close(C.project_interactions(A+shift[None],full),projected))
    perm=torch.tensor([2,0,1]);permuted=C.project_interactions(A[:,perm][:,:,perm],full)
    ck('projection_state_label_permutation_equivariance',close(permuted,projected[:,perm][:,:,perm]))
    indefinite=center@torch.diag(T([-1.,.7,.3]))@center
    preserved=C.project_interactions(indefinite[None].repeat(3,1,1),full)
    ck('full_family_retains_centered_indefinite_compatibility_not_PSD_only',close(preserved[0],indefinite) and float(torch.linalg.eigvalsh(preserved[0])[0])<-.1)
    theta=dict(unary=ft['unary'],edge=projected*.25,mix=ft['mix']);c=T([[.4,2.],[3.,.8],[1.2,5.]])
    for r,edges in enumerate(trees):
        u,b=C.potentials(h,theta,edges,full);ez,en,ee,_,_=enumerate_tree(u,b,edges)
        ck('fullK3_independent_partition_nodes_edges_all_roots_tree'+str(r),all(close(C.tree_sum_product(u,b,edges,root=root)['logZ'],ez) and close(C.tree_sum_product(u,b,edges,root=root)['nodes'],en) and close(C.tree_sum_product(u,b,edges,root=root)['edges'],ee) for root in range(4)))
        degrees=T([sum(i in edge for edge in edges) for i in range(4)]);gauged_u=u-degrees[:,None]*v
        gauged_b=b+shift[None];gauge=C.tree_sum_product(gauged_u,gauged_b,edges)
        ck('full_BP_unary_edge_gauge_compensation_tree'+str(r),close(gauge['logZ'],ez) and close(gauge['nodes'],en))
    exact,mass,nodes,records,probabilities=enumerate_joint(f,theta,c,full,trees)
    post=C.count_posterior(f,theta,c,full,trees)
    actual=torch.stack([torch.stack([v['nodes'] for v in row]) for row in post['components']])*post['weights'][:,:,None,None]
    ck('fullK3_tree_scale_state_joint_posterior_independent_enumeration',close(post['loglike'],exact) and close(post['weights'],mass) and close(actual,nodes))
    changed=dict(unary=theta['unary'][:,perm],edge=theta['edge'][:,perm][:,:,perm],mix=theta['mix'])
    pp=C.count_posterior(f,changed,c[perm],full,trees)
    perm_seed=dict(unary=ft['unary'][:,perm],edge=ft['edge'][:,perm][:,:,perm],mix=ft['mix'])
    original_kl=C.augmented_prior_kl(C.detached(C.prior_field(h,ft,full,trees)),h,theta,full,trees)
    permuted_kl=C.augmented_prior_kl(C.detached(C.prior_field(h,perm_seed,full,trees)),h,changed,full,trees)
    ck('full_count_likelihood_native_mean_and_KL_state_permutation_invariant',close(pp['loglike'],post['loglike']) and close(C.prior_field(h,changed,full,trees)['gamma']@c[perm],post['prior']['gamma']@c) and close(C.theta_penalty(theta,full),C.theta_penalty(changed,full)) and close(original_kl,permuted_kl))
    # Exact fixed-q matrix derivative: prior moments use COUNT-posterior t mass.
    target=C.detached(post);active={k:v.clone().requires_grad_() for k,v in theta.items()}
    ce=C.expected_prior_nll(target,h,active,full,trees)
    gradient=torch.autograd.grad(ce,active['edge'])[0];oracle=torch.zeros(3,3,3,dtype=torch.float64);wrong=oracle.clone()
    distances=[[math.dist(h.positions[i].tolist(),h.positions[j].tolist()) for j in range(4)] for i in range(4)]
    nearest=sorted(min(d for d in row if d>0) for row in distances);pitch=nearest[(len(nearest)-1)//2]
    for r,edges in enumerate(trees):
        u,b=C.potentials(h,theta,edges,full);_,_,prior_edges,_,_=enumerate_tree(u,b,edges)
        posterior_edges=torch.zeros_like(prior_edges)
        for (rr,q,z),prob in zip(records,probabilities):
            if rr==r:
                for e,(i,j) in enumerate(edges):posterior_edges[e,z[i],z[j]]+=prob
        for e,(i,j) in enumerate(edges):
            d=distances[i][j]/(pitch*full.edge_length);decay=math.exp(-d)
            feature=T([decay,decay*d,decay*math.tanh(float((h.x[i]-h.x[j]).abs().mean()))])
            oracle+=feature[:,None,None]*(mass[r].sum()*prior_edges[e]-posterior_edges[e])[None]
            wrong+=feature[:,None,None]*(post['prior']['alpha'][r]*prior_edges[e]-posterior_edges[e])[None]
    ck('matrix_H_GEM_gradient_uses_count_posterior_tree_mass_not_prior_alpha',close(gradient,oracle) and float((gradient-wrong).abs().max())>1e-9)
    target_seed=C.detached(C.count_posterior(f,ft,c,full,trees));af={k:v.clone().requires_grad_() for k,v in ft.items()};ap={k:v.clone().requires_grad_() for k,v in pt.items()}
    gf=torch.autograd.grad(C.expected_prior_nll(target_seed,h,af,full,trees)+C.theta_penalty(af,full),af['edge'])[0]
    gp=torch.autograd.grad(C.expected_prior_nll(target_seed,h,ap,potts,trees)+C.theta_penalty(ap,potts),ap['edge'])[0]
    ck('full_gradient_component_matches_nested_Potts_directional_derivative',close((gf*center[None]).sum((1,2)),gp))
    linear=center[None]@((gf+gf.transpose(1,2))/2)@center[None]
    moved=C.project_interactions(ft['edge']-.1*gf,full)
    ck('RNA_pair_statistics_can_learn_nonPotts_residual_from_zero',float(C.interaction_residual(linear).norm())>1e-7 and float(C.interaction_residual(moved).norm())>1e-8)
    # K2 full space is exactly Potts, including projection and native functional.
    k2=replace(full,states=2);p2=replace(k2,interaction_family='potts');C2=C.centered_identity(2)
    x=T([-.3,.7,2.5]);bm=C.project_interactions(x[:,None,None]*C2[None],k2)
    random2=T([[[2.,-1.],[.7,.2]],[[-.2,.1],[3.,-2.]],[[2.,4.],[-1.,.3]]]);general2=C.project_interactions(random2,k2)
    scalar2=(general2*C2[None]).sum((1,2));twopotts=dict(unary=T([[.2,-.3],[.4,.1],[.2,.1]]),edge=scalar2,mix=T([.1,-.2]));twofull=dict(twopotts,edge=general2)
    ck('K2_full_exact_Potts_projection_penalty_query_equivalence',close(bm,C.project_interactions(x,p2)[:,None,None]*C2[None]) and close(general2,scalar2[:,None,None]*C2[None]) and close(C.theta_penalty(twopotts,p2),C.theta_penalty(twofull,k2)) and close(C.prior_field(h,twopotts,p2,trees)['gamma'],C.prior_field(h,twofull,k2,trees)['gamma']))
    k1=replace(full,states=1);z=C.project_interactions(torch.ones(3,1,1,dtype=torch.float64),k1)
    ck('K1_interactions_bypass_zero_dimension_without_division',torch.equal(z,torch.zeros_like(z)))
    legacy_state=dict(schema='d405.poisson_countfield_native.v040',panel=('gene1','gene2'),theta=pt,cN=pc,spec=C.asdict(potts),adapter=None,provenance={})
    for key in ('interaction_family','interaction_bound','interaction_residual_ridge'):legacy_state['spec'].pop(key)
    legacy_model=C.CountFieldNative(legacy_state)
    ck('legacy_scalar_schema_stays_explicit_Potts_no_matrix_cast',legacy_model.spec.interaction_family=='potts' and legacy_model.state()['theta']['edge'].shape==(3,) and close(legacy_model.predict(h),priorp['gamma']@pc))
    k4=replace(full,states=4,theta_bound=1.,interaction_bound=2.);v4=T([3.,-1.,-1.,-1.])/math.sqrt(12.)
    B4=(2*math.sqrt(3))*torch.outer(v4,v4);s4=dict(schema='d405.poisson_countfield_native_fullpair.v040',panel=('gene1','gene2'),
        theta=dict(unary=torch.zeros(3,4,dtype=torch.float64),edge=B4[None].repeat(3,1,1),mix=torch.zeros(2,dtype=torch.float64)),cN=torch.ones(4,2,dtype=torch.float64),spec=C.asdict(k4),adapter=None,provenance={})
    m4=C.CountFieldNative(s4)
    ck('legal_Frobenius_matrix_can_exceed_unary_entry_box',float(B4.abs().max())>k4.theta_bound and bool(torch.isfinite(m4.predict(h)).all()))
    # Fixed-unary conditional capacity witness; no observed/real gain assertion.
    L=40.;unary=T([[L,0.,0.],[-L,0.,0.]]);one_edge=((0,1),);vclass=T([1.,1.,-2.]);t=.3
    matrix=t*torch.outer(vclass,vclass);belief=C.tree_sum_product(unary,matrix[None],one_edge)['nodes'][1]
    p=float(torch.sigmoid(T(3*t)))
    ck('K3_fixed_unary_class_specific_adjacency_witness_beyond_Potts',abs(float(belief[1])-p)<1e-12 and float(belief[1])>.5 and all(abs(float(C.tree_sum_product(unary,(a*center)[None],one_edge)['nodes'][1,1])-.5)<1e-12 for a in (-2.,-.2,0.,2.)))
    means=T([[2.,5.],[7.,1.]]);truth=p*means[0]+(1-p)*means[1];generic=means.mean(0);contrast=float((means[0]-means[1]).square().sum());bias=(p-.5)**2*contrast
    def risk(pred,scales=(1.,),scaleprob=(1.,)):
        return sum(pr*state*(float((d*m).sum())+float((d*m-pred).square().sum())) for d,pr in zip(scales,scaleprob) for state,m in zip((p,1-p),means))
    floor=float(truth.sum())+p*(1-p)*contrast
    sd2=sum(pr*(d-1)**2 for d,pr in zip(full.dgrid,full.dprior));scaled_floor=float(truth.sum())+(1+sd2)*p*(1-p)*contrast+sd2*float(truth.square().sum())
    ck('invented_native_mean_bias_and_Poisson_shared_scale_floor_exact_moments',abs(risk(truth)-floor)<1e-12 and abs(risk(generic)-risk(truth)-bias)<1e-12 and abs(risk(truth,full.dgrid,full.dprior)-scaled_floor)<1e-12)
    # Full unknown-emission operation and strict matrix persistence, not oracle fit.
    fitted=C.fit_core(fields,('gene1','gene2'),spec=full);report=fitted['report'];state=fitted['model'].state()
    ck('full_unknown_emission_GEM_native_KL_end_to_end_finite_guards',report['teacher']['final']<=report['teacher']['initial'] and report['native']['final']<=report['native']['initial'] and all(not a['accepted'] or a['augmented_teacher_KL_per_support']<=full.native_kl_delta for e in report['native']['events'] for a in e['trials']))
    buffer=io.BytesIO();torch.save(state,buffer);buffer.seek(0);restored=C.CountFieldNative(torch.load(buffer,weights_only=True,map_location='cpu'))
    ck('full_matrix_explicit_schema_weights_only_H_query_persistence',state['schema']=='d405.poisson_countfield_native_fullpair.v040' and state['spec']['interaction_family']=='full_symmetric_centered' and torch.equal(restored.predict(h),fitted['model'].predict(h)))
    invalid=copy.deepcopy(state);invalid['theta']['edge'][0,0,1]+=.01
    try:C.CountFieldNative(invalid)
    except ValueError:ck('invalid_loaded_matrix_not_silently_projected',True)
    else:raise AssertionError('invalid loaded full matrix accepted')
    invalid=copy.deepcopy(state);invalid['schema']='d405.poisson_countfield_native_potts.v040'
    try:C.CountFieldNative(invalid)
    except ValueError:ck('schema_family_mismatch_rejects_implicit_Potts_conversion',True)
    else:raise AssertionError('implicit full/Potts conversion accepted')
    return dict(scope='INVENTED fixed-local-unary two-node conditional law, not fitted/real improvement',
        full_state1_probability=p,Potts_probability=.5,mean_bias_squared=bias,irreducible_Poisson_floor=floor,
        shared_scale_floor=scaled_floor,ideal_gain_fraction=bias/(floor+bias),scientific_result=False)


def shared_teacher_checks(ck,fields,base):
    spec=replace(base,states=3,interaction_family='full_symmetric_centered',teacher_steps=1,teacher_h_steps=1,native_steps=1,native_qp_steps=8,backtracks=2)
    panel=('gene1','gene2');internal=C.fit_core(fields,panel,spec=spec)
    bundle=C.prepare_teacher_bundle(fields,panel,spec=spec);before=C.digest(bundle)
    ck('Count_authoritative_teacher_matches_internal_teacher_exact',C.digest(bundle['theta'])==C.digest(internal['private_teacher_checkpoint']['theta']) and torch.equal(bundle['cT'],internal['private_teacher_checkpoint']['cT']) and bundle['bundle_identity']==internal['teacher_bundle']['bundle_identity'])
    ck('shared_bundle_full_report_once_and_compatible_marginal_targets',bundle['schema']==C.TEACHER_BUNDLE_SCHEMA and len(bundle['qY'])==len(fields) and len(bundle['full_H_prior'])==len(fields) and all(torch.allclose(v['node'].sum(1),torch.ones(len(f.h.ids),dtype=torch.float64),atol=1e-12,rtol=1e-12) for v,f in zip(bundle['qY'],fields)) and 'events' not in internal['report']['teacher'] and 'events' in bundle['teacher_report'])
    teacher_function=C.fit_teacher;native_function=C.refit_native
    def no_teacher(*args,**kwargs):raise AssertionError('external shared teacher was refitted')
    def no_native(*args,**kwargs):raise AssertionError('invalid bundle/data reached a native update')
    C.fit_teacher=no_teacher
    try:
        external=C.fit_core(fields,panel,spec=spec,teacher_bundle=bundle)
        second=C.fit_core(fields,panel,spec=spec,teacher_bundle=bundle)
        ck('external_same_bundle_no_teacher_refit_exact_final_state_twice',C.digest(external['state'])==C.digest(internal['state'])==C.digest(second['state']))
        ck('teacher_shared_once_plus_full_per_arm_cost_never_free_warm',internal['report']['teacher_work']['actual_teacher_fit_calls_here']==1 and external['report']['teacher_work']['actual_teacher_fit_calls_here']==0 and external['report']['teacher_work']['charged_full_cost_per_arm'] and external['report']['teacher_work']['shared_cost_once']['teacher_fit_calls']==1 and external['report']['teacher_work']['amortized_shared_cost']['numerator']==1)
        changed=replace(spec,native_steps=2,native_qp_steps=4,native_h_step=.01,native_ridge=.02,native_upper=25.,gene_block=1)
        modified=C.fit_core(fields,panel,spec=changed,teacher_bundle=bundle)
        ck('native_only_specs_and_gene_block_override_keep_same_frozen_teacher',C.teacher_relevant_spec(changed)==C.teacher_relevant_spec(spec) and C.digest(modified['private_teacher_checkpoint']['theta'])==C.digest(bundle['theta']) and torch.equal(modified['private_teacher_checkpoint']['cT'],bundle['cT']))
        ignored=fields[0].y.clone();ignored[~fields[0].mask]=12345.
        masked_fields=(replace(fields[0],y=ignored),)+tuple(fields[1:])
        untouched=C.fit_core(masked_fields,panel,spec=spec,teacher_bundle=bundle)
        ck('only_OBSERVED_values_bound_unobserved_numbers_not_data',C.fitting_identity(masked_fields,panel,spec)==bundle['fitting_identity'] and C.digest(untouched['state'])==C.digest(internal['state']))
        external['private_teacher_checkpoint']['theta']['unary'][0,0]+=.01
        external['state']['theta']['unary'][0,0]+=.01
        ck('consumer_owned_copy_cannot_mutate_caller_bundle',C.digest(bundle)==before)
        C.refit_native=no_native
        def rejects(name,changed_bundle=bundle,changed_fields=fields,changed_panel=panel,changed_spec=spec,enabled=True):
            try:C.fit_core(changed_fields,changed_panel,spec=changed_spec,teacher_enabled=enabled,teacher_bundle=changed_bundle)
            except ValueError:ck(name,True)
            else:raise AssertionError(name)
        bad=copy.deepcopy(bundle);bad['theta']['unary'][0,0]+=.001
        rejects('bundle_theta_mutation_rejected_before_updates',changed_bundle=bad)
        bad=copy.deepcopy(bundle);bad['qY'][0]['node'][0,0]+=.001
        rejects('bundle_count_posterior_target_mutation_rejected_before_updates',changed_bundle=bad)
        bad=copy.deepcopy(bundle);bad['producer_sha']='0'*64
        rejects('bundle_wrong_producer_bytes_rejected_before_updates',changed_bundle=bad)
        bad=copy.deepcopy(bundle);bad['prior']['pooled_mean'][0]+=.01
        rejects('bundle_Gamma_anchor_mutation_rejected_before_updates',changed_bundle=bad)
        rejects('bundle_teacher_seed_mismatch_rejected_before_updates',changed_spec=replace(spec,seed=spec.seed+1))
        rejects('bundle_shared_backtracks_is_teacher_relevant_not_native_override',changed_spec=replace(spec,backtracks=spec.backtracks+1))
        rejects('bundle_gene_order_mismatch_rejected_before_updates',changed_panel=panel[::-1])
        mask=fields[0].mask.clone();mask[0,0]=False
        rejects('bundle_mask_mismatch_rejected_before_updates',changed_fields=(replace(fields[0],mask=mask),)+tuple(fields[1:]))
        y=fields[0].y.clone();y[0,0]+=1
        rejects('bundle_observed_count_mismatch_rejected_before_updates',changed_fields=(replace(fields[0],y=y),)+tuple(fields[1:]))
        h=fields[0].h;pos=h.positions.clone();pos[0,0]+=.1
        rejects('bundle_H_coordinates_mismatch_rejected_before_updates',changed_fields=(replace(fields[0],h=replace(h,positions=pos)),)+tuple(fields[1:]))
        x=h.x.clone();x[0,0]+=.1
        rejects('bundle_H_descriptor_mismatch_rejected_before_updates',changed_fields=(replace(fields[0],h=replace(h,x=x)),)+tuple(fields[1:]))
        rejects('bundle_H_support_ID_mismatch_rejected_before_updates',changed_fields=(replace(fields[0],h=replace(h,ids=tuple(s+':renamed' for s in h.ids))),)+tuple(fields[1:]))
        rejects('bundle_patient_source_mismatch_rejected_before_updates',changed_fields=(replace(fields[0],source=fields[0].source+':changed'),)+tuple(fields[1:]))
        rejects('bundle_complete_assay_ID_mismatch_rejected_before_updates',changed_fields=(replace(fields[0],assay_id=fields[0].assay_id+':changed'),)+tuple(fields[1:]))
        rejects('clean_native_removal_cannot_inherit_teacher_bundle',enabled=False)
        rejects('duplicate_assay_units_rejected_before_shared_native_updates',changed_fields=(fields[0],replace(fields[1],assay_id=fields[0].assay_id)))
    finally:
        C.fit_teacher=teacher_function;C.refit_native=native_function
    clean=C.fit_core(fields,panel,spec=spec,teacher_enabled=False)
    ck('clean_reference_has_no_teacher_bundle_provenance_or_checkpoint',clean['teacher_bundle'] is None and clean['private_teacher_checkpoint'] is None and clean['state']['provenance']['teacher_bundle_identity'] is None and clean['report']['teacher_work']['actual_teacher_fit_calls_here']==0)
    snapshot=C.validate_teacher_bundle(bundle,fields,panel,spec);snapshot['theta']['unary'][0,0]+=.2
    ck('validator_returns_own_snapshot_keeps_canonical_signature',C.digest(bundle)==before)
    buf=io.BytesIO();torch.save(bundle,buf);buf.seek(0);loaded=torch.load(buf,weights_only=True,map_location='cpu')
    ck('private_shared_teacher_weights_only_roundtrip_validates',C.validate_teacher_bundle(loaded,fields,panel,spec)['bundle_identity']==bundle['bundle_identity'])


def adapter_check():
    """ONE separately invoked actual ORIGINAL14/constructed full197 operation."""
    raise RuntimeError('No further model/ORIGINAL14 authorization in shared-bundle slice; reuse scoped79+9 evidence')
    import gc
    from work.research_hub_20261016 import d405_full_h_v039 as H
    from work.research_hub_20261016 import d405_full_h_fit_v039 as F
    from work.research_hub_20261016.d405_full_h_v039_check import raw_field
    from work.research_hub_20261016.d405_full_h_original14_v039 import load_original14
    from work.research_hub_20261016.d405_fit_only_qualification_v039 import host_memory
    target=Path(__file__).with_name('d405_countfield_whole_v040_result.json')
    result=json.loads(target.read_text(encoding='utf-8'))
    for name,pin in result['hashes'].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=pin:raise RuntimeError('pure core must pass these exact current source/check bytes first')
    if result.get('actual_full197_adapter_tested'):raise RuntimeError('ONE adapter qualification already completed; do not silently rerun')
    torch.set_num_threads(1);started=time.perf_counter();checks=[]
    def ck(name,value):
        if not bool(value):raise AssertionError(name)
        if time.perf_counter()-started>180:raise TimeoutError('180s constructed adapter cap')
        checks.append(name)
    def tail_hash(front):return H.tail_state_identity({name:p.detach() for name,p in front.tail.named_parameters()})
    try:
        original,origin,read_receipt=load_original14()
        ha,hb=raw_field('whole_adapter_A',2,.3),raw_field('whole_adapter_B',3,.8)
        panel=('ZERO','G1','G2')
        fields=(F.FullTrainingField(ha,'invented_patientA',panel,T([[0.,1.,3.],[0.,2.,float('nan')]]),torch.tensor([[1,1,1],[1,1,0]],dtype=torch.bool),{'scope':'CONSTRUCTED_COUNTS_ONLY'}),
                F.FullTrainingField(hb,'invented_patientB',panel,T([[0.,4.,1.],[0.,1.,2.],[float('nan')]*3]),torch.tensor([[1,1,1],[1,1,1],[0,0,0]],dtype=torch.bool),{'scope':'CONSTRUCTED_COUNTS_ONLY'}))
        contract=F.FullPartitionContract(panel,'full197:'+H.plain_hash(ha.provider.recipe),('invented_patientA','invented_patientB'),('excluded_no_reads',),'constructed complete slides and patient groups')
        shared=F.make_shared_front(fields,contract,original,origin,config=H.FullHConfig(representation=3,unit_batch=2,checkpoint_tail=False,tail_trainable=False,allow_constructed=True,device='cpu'),seed=405)
        front=shared['front'];old_tail=tail_hash(front);old_mean=front.derived_mean.clone();old_scale=front.derived_scale.clone()
        ck('actual_ORIGINAL14_initial_tail_and_full197_fitting_normalization',read_receipt['selected_members']==14 and old_tail==origin['initial_tail_identity'] and front.scaler_fitting_fields==(ha.field_id,hb.field_id))
        spec=C.CountFieldSpec(states=3,interaction_family='full_symmetric_centered',teacher_steps=1,teacher_h_steps=1,native_steps=1,native_qp_steps=16,gene_block=2,backtracks=2,emission_upper=20.,native_upper=20.)
        outcome=C.fit_full_countfield(fields,contract,front,spec=spec)
        state=outcome['model'].state();report=outcome['report']
        ck('complete_unknown_emission_fullK3_whole_adapter_full2314_all_panel_genes',state['theta']['unary'].shape==(2315,3) and state['theta']['edge'].shape==(3,3,3) and state['spec']['interaction_family']=='full_symmetric_centered' and len(state['panel'])==3 and report['full197_adapter_executed'] and report['native_nodes']==5 and report['observed_entries']==11 and report['unobserved_rows']==1)
        ck('d_per_COMPLETE_H_slide_patient_weights_separate',[(u['assay_id'],u['patient_source'],u['native_supports']) for u in report['assay_scale_units']]==[(ha.field_id,'invented_patientA',2),(hb.field_id,'invented_patientB',3)])
        ck('original_tail_and_saved_norm_unchanged_after_fit',tail_hash(front)==old_tail and torch.equal(front.derived_mean,old_mean) and torch.equal(front.derived_scale,old_scale) and torch.equal(state['adapter']['mean'],old_mean) and torch.equal(state['adapter']['scale'],old_scale))
        # The boundary rejection occurs before any second valid descriptor fit.
        invalid=copy.copy(front);invalid.scaler_fitting_fields=('different_training_boundary',)
        try:C.fit_full_countfield(fields,contract,invalid,spec=spec)
        except ValueError:ck('saved_normalization_strict_training_boundary_rejected',True)
        else:raise AssertionError('invalid normalization boundary accepted')
        del outcome;gc.collect()
        model=C.CountFieldNative(state);new=raw_field('whole_adapter_NEW',2,1.2)
        prediction=model.predict(new);subset=model.predict(new,(new.support_ids[1],))
        ck('new_actual_full197_H_only_all_nodes_then_ID_slice',prediction.shape==(2,3) and torch.equal(subset,prediction[1:2]) and bool((prediction>=0).all()) and float(prediction[:,0].abs().max())==0.)
        ck('query_tail_frozen_original_and_norm_unchanged',not model._front.full_config.tail_trainable and not any(p.requires_grad for p in model._front.tail.parameters()) and tail_hash(model._front)==old_tail and torch.equal(model._front.derived_mean,old_mean) and torch.equal(model._front.derived_scale,old_scale))
        forbidden={'counts','observed','y','q','cT','teacher_theta','private_teacher_checkpoint','posterior','training_fields'}
        def clean(value):
            if isinstance(value,dict):return not (set(value)&forbidden) and all(clean(v) for v in value.values())
            if isinstance(value,(tuple,list)):return all(clean(v) for v in value)
            return True
        ck('deployment_excludes_raw_counts_private_teacher_and_q',clean(state))
        buffer=io.BytesIO();torch.save(state,buffer);buffer.seek(0);loaded=torch.load(buffer,weights_only=True,map_location='cpu')
        del model;gc.collect();restored=C.CountFieldNative(loaded)
        ck('weights_only_whole_adapter_roundtrip_newFullH_query',torch.equal(restored.predict(new),prediction) and tail_hash(restored._front)==old_tail)
        result.update(actual_full197_adapter_tested=True,actual_current_policy_adapter_reexecuted=True,
            original14_reads=True,model_reads=True,
            combined_material_scope=dict(original14_read=True,original14_members=14,real_prefix_arrays=False,real_RNA=False,real_fits=False,
                current_fullK3_adapter_valid_fit_calls=1,current_fullK3_adapter_qualification_invocations=1),
            unresolved='same-teacher contextual native GNN/control, resource admission at real shape and grouped real benefit; all unproved',
            adapter=dict(status='PASS',checks=checks,count=len(checks),elapsed_seconds=time.perf_counter()-started,
                process_peak_RSS_bytes=host_memory()['peak_RSS_bytes'],CPU_threads=1,original14_receipt=read_receipt,
                real_prefix_arrays=False,real_RNA=False,real_fits=False,variant='FROZEN ORIGINAL14 full_symmetric_centered K3 by design; no trainable-tail claim'))
    except BaseException as exc:
        result['adapter']=dict(status='FAILED',checks=checks,elapsed_seconds=time.perf_counter()-started,error=repr(exc))
        target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');raise
    target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result['adapter'],indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--adapter',action='store_true');args=parser.parse_args()
    adapter_check() if args.adapter else main()
