"""R2 finite row-constrained FGW-like native molecular-scene transfer.

Construction prototype only. CPU float64; source fields are RNA-derived private
artifacts and must stay outside Git. No real IO/fitting occurs on import.
"""
import hashlib
import math
import time
import numpy as np
import torch
from work.research_hub_20261016 import d407_count_native_v043g as G

H=G.H
E=G.E
require=E.require
DTYPE=torch.float64
SCHEMA='d407.scene_transfer.v044c'
MODES=('scene','local','unsmoothed','same_orientation')
ETA=1e-3
SCALE_FLOOR=1e-5
PARAMETER_NAMES=tuple(['group'+str(i) for i in range(8)]+['local_role','context_role','relation_mix','kappa','c0','alpha','rho','epsilon'])
LOWER=np.array([.1]*10+[0.,.01,0.,0.,0.,.05])
UPPER=np.array([10.]*10+[1.,10.,3.,3.,3.,2.])


class FitIncomplete(RuntimeError):
    pass


def tensor(x):
    return torch.as_tensor(x,dtype=DTYPE,device='cpu')


def array_sha(x):
    x=np.ascontiguousarray(x);h=hashlib.sha256(str((x.shape,x.dtype.str)).encode());h.update(x.tobytes());return h.hexdigest()


def initialize(mode='scene'):
    require(mode in MODES,'declared scene mode')
    v=np.array([1.]*10+[.5,1.,.3,.5,.1,.5])
    if mode=='local':v[13:15]=0.
    return tensor(v)


def _permutations(side):
    grid=np.arange(side*side).reshape(side,side)
    return np.stack([np.rot90(base,k).ravel() for base in (grid,np.fliplr(grid)) for k in range(4)])


def _ordered(fields):
    result=[]
    for f in sorted(fields,key=lambda f:f['case']):
        require(isinstance(f['case'],str) and all(isinstance(s,str) for s in f['ids']),'stable string scene IDs')
        require(len(f['ids'])==len(f['rows'])>0 and len(set(f['ids']))==len(f['ids']),'nonempty unique source sites')
        for sid,row in sorted(zip(f['ids'],f['rows']),key=lambda p:p[0]):
            result.append((row,1/(len(fields)*len(f['rows']))))
    return result


def _raw_site(bank,row,projection):
    raw=np.asarray(bank.data['tokens'][row],float);weight=np.asarray(bank.data['weights'][row],float)
    require(raw.ndim==3 and raw.shape[0]==2 and raw.shape[-1]==projection.shape[0] and np.isfinite(raw).all(),'finite original two-role encoded tokens')
    patches=raw.shape[1]-1;side=int(np.sqrt(patches))
    require(side*side==patches and patches>0 and weight.shape==(patches,) and np.isfinite(weight).all() and (weight>=0).all() and weight.sum()>0,'square encoded grid/local weights')
    return raw@projection,np.stack((weight/weight.sum(),np.full(patches,1/patches)))


def _scaler(bank,fields,projection):
    mean=np.zeros(32);second=np.zeros(32);minimum=np.full(32,np.inf);maximum=np.full(32,-np.inf)
    for row,mass in _ordered(fields):
        projected,w=_raw_site(bank,row,projection)
        for role in range(2):
            z=projected[role,1:];weight=.5*mass*w[role]
            mean+=weight@z;second+=weight@(z*z)
            positive=z[w[role]>0];minimum=np.minimum(minimum,positive.min(0));maximum=np.maximum(maximum,positive.max(0))
    variance=np.maximum(second-mean*mean,0.);active=(variance>0)&(maximum>minimum)
    return mean,np.maximum(np.sqrt(variance),SCALE_FLOOR),active


def _scene(bank,field,projection,mean,scale,active):
    tokens=[];weights=[]
    for row in field['rows']:
        t,w=_raw_site(bank,row,projection);tokens.append((t-mean)/scale*active);weights.append(w)
    xy=np.asarray(bank.data['positions'][field['rows']],float)
    require(xy.shape==(len(field['rows']),2) and np.isfinite(xy).all(),'finite scene XY')
    return dict(tokens=np.asarray(tokens),weights=np.asarray(weights),xy=xy.copy(),ids=list(field['ids']),case=field['case'])


def _merge(scenes):
    return dict(tokens=np.concatenate([s['tokens'] for s in scenes]),weights=np.concatenate([s['weights'] for s in scenes]),
                xy=np.concatenate([s['xy'] for s in scenes]),ids=[(s['case'],sid) for s in scenes for sid in s['ids']],case='MERGED_FITTING_ONLY')


def pair_cost_cache(query,source):
    """Exact grouped squared-cost statistics; permute source weights WITH tokens.

    tokens: [sites,2,1+square_patches,32]; weights: [sites,2,patches].
    grid[role,q,r,D4,group], cls[role,q,r,group]. Four channels SUM
    within each group. Patch masses sum1; CLS adds group cost /197.
    """
    q=np.asarray(query['tokens'],float);r=np.asarray(source['tokens'],float)
    qw=np.asarray(query['weights'],float);rw=np.asarray(source['weights'],float)
    require(q.ndim==4 and r.ndim==4 and q.shape[1:]==r.shape[1:] and q.shape[-1]==32,'matched projected scene token layouts')
    patches=q.shape[2]-1;side=int(np.sqrt(patches));require(side*side==patches,'square cost grid')
    require(qw.shape==(len(q),2,patches) and rw.shape==(len(r),2,patches),'scene token weight shapes')
    permutations=_permutations(side);grid=np.empty((2,len(q),len(r),8,8));cls=np.empty((2,len(q),len(r),8))
    for role in range(2):
        for i in range(len(q)):
            for j in range(len(r)):
                cls[role,i,j]=((q[i,role,0]-r[j,role,0])**2).reshape(8,4).sum(1)
                for k,perm in enumerate(permutations):
                    mass=(qw[i,role]+rw[j,role,perm])/2
                    delta=(q[i,role,1:]-r[j,role,1:][perm]).reshape(patches,8,4)
                    grid[role,i,j,k]=(mass[:,None,None]*delta*delta).sum((0,2))
    require(np.isfinite(grid).all() and np.isfinite(cls).all(),'finite exact scene sufficient costs')
    identity=hashlib.sha256(b'R2.groupSUM.patchmass1.CLS1/197.D4sourceweights.permutation')
    for scene in (query,source):
        for key in ('tokens','weights'):identity.update(array_sha(scene[key]).encode())
        identity.update(repr(scene['ids']).encode())
    return dict(grid=tensor(grid),cls=tensor(cls),identity=identity.hexdigest(),permutations=permutations)


def orientation_costs(cache,theta):
    group=theta[:8];role=theta[8:10]
    grid=(cache['grid']*group).sum(-1)
    cls=(cache['cls']*group).sum(-1).unsqueeze(-1)/197.
    return ((grid+cls)*role[:,None,None,None]).sum(0)


def initial_normalizer(cache):
    costs=orientation_costs(cache,initialize()).detach().numpy()
    pair=costs[np.triu_indices(len(costs),1)].ravel();positive=pair[pair>0]
    value=float(np.median(positive)) if len(positive) else 1.
    require(np.isfinite(value) and value>0,'finite frozen initial cost normalizer')
    return value


def unary(cache,theta,normalizer,same_orientation=False):
    cost=orientation_costs(cache,theta)/normalizer
    if same_orientation:return cost[:,:,0]
    return -.1*(torch.logsumexp(-cost/.1,dim=-1)-math.log(8.))


def xy_distances(xy):
    xy=tensor(xy);d=torch.linalg.vector_norm(xy[:,None,:]-xy[None,:,:],dim=-1)
    values=d.detach().numpy();positive=values[np.triu_indices(len(values),1)];positive=positive[positive>0]
    scale=float(np.median(positive)) if len(positive) else 1.
    return d/scale


def relation(U,xy,theta):
    d=xy_distances(xy)
    appearance=torch.sqrt(U+1e-8)
    distance_cap=torch.where(d<10.,d,torch.full_like(d,10.))
    appearance_cap=torch.where(appearance<10.,appearance,torch.full_like(appearance,10.))
    C=theta[10]*distance_cap+(1-theta[10])*appearance_cap
    C=(C+C.T)/2
    return C*(1-torch.eye(len(C),dtype=DTYPE))


def graph_laplacian(U,xy):
    d=xy_distances(xy);adj=torch.exp(-U)*torch.exp(-d*d/2)
    adj=(adj+adj.T)/2;adj=adj*(1-torch.eye(len(adj),dtype=DTYPE))
    degree_scale=adj.sum(1).mean()
    degree_scale=torch.where(degree_scale>1e-8,degree_scale,torch.full_like(degree_scale,1e-8))
    adj=adj/degree_scale
    return torch.diag(adj.sum(1))-adj


def count_field(y,mask,L,kappa,unsmoothed=False):
    """S=C(M+kappa L+eta I)^-1 M C, source observed centering twice."""
    y=tensor(y);mask=torch.as_tensor(mask,dtype=torch.bool,device='cpu')
    clean=torch.where(mask,y,torch.zeros_like(y));m=mask.to(DTYPE);count=m.sum(0);supported=count>0
    mean=clean.sum(0)/torch.clamp(count,min=1.)
    rhs=m*(clean-mean)
    if unsmoothed:return rhs,supported,0.
    A=torch.diag_embed(m.T)+kappa*L[None,:,:]+ETA*torch.eye(len(y),dtype=DTYPE)[None,:,:]
    chol=torch.linalg.cholesky(A);z=torch.cholesky_solve(rhs.T[:,:,None],chol)[:,:,0].T
    residual=torch.linalg.vector_norm((A@z.T[:,:,None])[:,:,0]-rhs.T,dim=1)/torch.clamp(torch.linalg.vector_norm(rhs.T,dim=1),min=1.)
    maximum=float(residual.detach().max())
    if maximum>1e-10 or not bool(torch.isfinite(z).all()):raise FitIncomplete('source-field SPD residual exceeds1e-10')
    v=z-(m*z).sum(0)/torch.clamp(count,min=1.)
    return torch.where(supported[None,:],v,torch.zeros_like(v)),supported,maximum


def native_anchor(fields):
    y,w=E.native(fields);total=w.sum(0);b=np.zeros(y.shape[1]);np.divide((w*y).sum(0),total,out=b,where=total>0)
    return tensor(b),total>0


def gauge(z):
    """torch.max chooses first index at ties; clip threshold derivative is zero."""
    centered=z-torch.max(z,dim=1,keepdim=True).values
    return torch.where(centered>-30.,centered,torch.full_like(centered,-30.))


def transport(U,Cq,Cr,theta,steps=40):
    """Exact initialized local or finite40 scene map, no optimum assertion."""
    nq,nr=U.shape;a=torch.full((nq,1),1/nq,dtype=DTYPE);prior=torch.cat((tensor([.2]),torch.full((nr,),.8/nr,dtype=DTYPE)))
    c0,alpha,rho,eps=theta[12:16]
    costs=torch.cat((c0.expand(nq,1),U),dim=1)
    z=gauge(-costs/eps+torch.log(prior)[None,:]);P=a*torch.softmax(z,dim=1)
    for _ in range(steps):
        real=P[:,1:];rows=real.sum(1);columns=real.sum(0)
        gradQ=2*((Cq*Cq)@rows)[:,None]+2*((Cr*Cr)@columns)[None,:]-4*Cq@real@Cr.T
        column=2*rho*(columns-.8/nr)/(.8/nr)
        real_gradient=U+alpha*gradQ+column[None,:]
        entropy=eps*(torch.log(P/(a*prior[None,:]))+1)
        gradient=torch.cat((c0.expand(nq,1),real_gradient),dim=1)+entropy
        z=gauge(z-.1*gradient);P=a*torch.softmax(z,dim=1)
    if not bool(torch.isfinite(P).all()):raise FitIncomplete('nonfinite finite scene map')
    return P


def gamma_root(A,b,tau):
    """Qualified scalar logit root, detached for the envelope gradient."""
    A=float(A);b=float(b);tau=float(tau)
    require(np.isfinite([A,b,tau]).all() and A>0 and tau>0,'positive finite profiled warm objective')
    def sigmoid(s):
        return 1/(1+math.exp(-s)) if s>=0 else math.exp(s)/(1+math.exp(s))
    def f(s):return 2*A*sigmoid(s)-2*b+tau*s
    lo=-1.;hi=1.;left=0;right=0
    while f(lo)>0 and left<20:lo*=2;left+=1
    while f(hi)<0 and right<20:hi*=2;right+=1
    if not f(lo)<=0<=f(hi):raise FitIncomplete('warm gamma logit bracket failed')
    for _ in range(80):
        middle=(lo+hi)/2
        if f(middle)>0:hi=middle
        else:lo=middle
    s=(lo+hi)/2;gamma=sigmoid(s);residual=abs(f(s));bound=1e-8*max(1.,A,abs(b),tau)
    if not (math.isfinite(s) and 0<gamma<1 and residual<=bound):raise FitIncomplete('warm gamma root qualification failed')
    return gamma,dict(logit=s,residual=residual,tolerance=bound,left_doublings=left,right_doublings=right,bisections=80)


def profile(local,joint,target,weight,penalty):
    delta=joint-local;A=(weight*delta.square()).sum()+penalty;b=(weight*delta*(target-local)).sum()
    return A,b


def hard_candidate(local,joint,target,weight,penalty):
    A,b=profile(local,joint,target,weight,penalty);gamma=float(torch.clamp(b/A,0.,1.).detach())
    raw=local+gamma*(joint-local);surrogate=(weight*(target-raw).square()).sum()+penalty*gamma*gamma
    clipped=torch.clamp(raw,min=0.);deployed=(weight*(target-clipped).square()).sum()+penalty*gamma*gamma
    return dict(gamma=gamma,surrogate=float(surrogate.detach()),deployed=float(deployed.detach()),A=float(A.detach()),b=float(b.detach()))


def prepare_training(bank,fields):
    """Fitting H is shared across directed episodes; RNA memories remain separate."""
    require(len(fields)==2 and len({f['case'] for f in fields})==2,'two distinct fitting-source scenes')
    dim=bank.data['tokens'].shape[-1]
    projection=np.random.default_rng(405).choice([-1.,1.],size=(dim,32))/np.sqrt(dim)
    mean,scale,active=_scaler(bank,fields,projection)
    scenes=[_scene(bank,f,projection,mean,scale,active) for f in fields]
    merged=_merge(scenes);cache=pair_cost_cache(merged,merged);normalizer=initial_normalizer(cache)
    offsets=np.cumsum([0]+[len(f['rows']) for f in fields])
    y,w=E.native(fields)
    source_y=[];source_masks=[];anchors=[]
    for f in fields:
        sy,_=E.native([f]);source_y.append(tensor(sy));source_masks.append(np.asarray(f['mask'],bool))
        anchors.append(native_anchor([f])[0])
    return dict(fields=fields,projection=projection,mean=mean,scale=scale,active=active,scenes=scenes,
        merged=merged,cache=cache,normalizer=normalizer,offsets=offsets,source_y=source_y,source_masks=source_masks,
        episode_anchors=anchors,target=tensor(y),weight=tensor(w),count_scale=max(float((w*y*y).sum()),1.))


def source_fields(problem,theta,U,mode):
    values=[];supports=[];residuals=[]
    for p,(lo,hi) in enumerate(zip(problem['offsets'][:-1],problem['offsets'][1:])):
        scene=problem['scenes'][p];laplacian=graph_laplacian(U[lo:hi,lo:hi],scene['xy'])
        v,supported,residual=count_field(problem['source_y'][p],problem['source_masks'][p],laplacian,theta[11],mode=='unsmoothed')
        values.append(v);supports.append(supported);residuals.append(residual)
    return values,supports,max(residuals,default=0.)


def training_outputs(problem,theta,mode='scene'):
    """Actual two ordered leave-source-out field/anchor/scene learning episodes."""
    U=unary(problem['cache'],theta,problem['normalizer'],mode=='same_orientation')
    values,supports,residual=source_fields(problem,theta,U,mode)
    relations=[]
    for p,(lo,hi) in enumerate(zip(problem['offsets'][:-1],problem['offsets'][1:])):
        relations.append(relation(U[lo:hi,lo:hi],problem['scenes'][p]['xy'],theta))
    local=[];joint=[]
    for q in range(2):
        r=1-q;ql,qh=problem['offsets'][q:q+2];rl,rh=problem['offsets'][r:r+2]
        cross=U[ql:qh,rl:rh];P0=transport(cross,relations[q],relations[r],theta,0)
        P=transport(cross,relations[q],relations[r],theta,40) if mode!='local' else P0
        local.append(problem['episode_anchors'][r]+(qh-ql)*P0[:,1:]@values[r])
        joint.append(problem['episode_anchors'][r]+(qh-ql)*P[:,1:]@values[r])
    return torch.cat(local),torch.cat(joint),dict(maximum_field_residual=residual,
        supported_source_gene_counts=[int(s.sum()) for s in supports])


def warm_objective(problem,theta,tau,mode='scene'):
    """Exact envelope surrogate through all finite maps; gamma root is detached."""
    local,joint,diagnostics=training_outputs(problem,theta,mode)
    penalty=1e-3*problem['count_scale'];A,b=profile(local,joint,problem['target'],problem['weight'],penalty)
    gamma,root=gamma_root(float(A.detach()),float(b.detach()),tau)
    residual=problem['target']-local-gamma*(joint-local)
    # Root/entropy have no theta derivatives in the envelope, scale is frozen.
    objective=(problem['weight']*residual.square()).sum()+penalty*gamma*gamma
    objective=objective+tau*(gamma*math.log(gamma)+(1-gamma)*math.log1p(-gamma))
    return objective,local,joint,dict(diagnostics,gamma_warm=gamma,root=root)


def _project(theta,mode):
    value=np.clip(theta,LOWER,UPPER)
    if mode=='local':value[13:15]=0.
    return value


def optimize(problem,mode='scene'):
    """Exactly60 normalized warm proposals; choose61 visited hard predictors."""
    theta=initialize(mode).numpy().copy();incumbent=None;records=[];roots=[];maximum_residual=0.
    penalty=1e-3*problem['count_scale'];visited=0
    for temperature_factor in (1.,.1,.01):
        tau=problem['count_scale']*temperature_factor
        for _ in range(20):
            current=tensor(theta).requires_grad_(True)
            loss,local,joint,diagnostics=warm_objective(problem,current,tau,mode)
            candidate=hard_candidate(local,joint,problem['target'],problem['weight'],penalty)
            candidate.update(iteration=visited,theta=theta.copy())
            if incumbent is None or candidate['deployed']<incumbent['deployed']:incumbent=candidate
            gradient=torch.autograd.grad(loss,current)[0]
            if not bool(torch.isfinite(gradient).all()) or not bool(torch.isfinite(loss)):raise FitIncomplete('nonfinite complete scene envelope gradient')
            norm=float(torch.linalg.vector_norm(gradient));g=gradient.detach().numpy()
            records.append(dict(iteration=visited,tau=tau,warm_objective=float(loss.detach()),gamma_warm=diagnostics['gamma_warm'],
                gamma_hard=candidate['gamma'],hard_surrogate=candidate['surrogate'],deployed_selection=candidate['deployed'],
                gradient_norm=norm,theta=theta.tolist(),selected_incumbent_iteration=incumbent['iteration']))
            roots.append(diagnostics['root']);maximum_residual=max(maximum_residual,diagnostics['maximum_field_residual'])
            theta=_project(theta-.01*g/max(1.,norm),mode);visited+=1
    with torch.no_grad():
        local,joint,diagnostics=training_outputs(problem,tensor(theta),mode)
        candidate=hard_candidate(local,joint,problem['target'],problem['weight'],penalty)
        candidate.update(iteration=visited,theta=theta.copy())
    if candidate['deployed']<incumbent['deployed']:incumbent=candidate
    records.append(dict(iteration=visited,tau=None,gamma_warm=None,gamma_hard=candidate['gamma'],
        hard_surrogate=candidate['surrogate'],deployed_selection=candidate['deployed'],theta=theta.tolist(),
        selected_incumbent_iteration=incumbent['iteration']))
    maximum_residual=max(maximum_residual,diagnostics['maximum_field_residual'])
    return tensor(incumbent['theta']),incumbent['gamma'],dict(status='QUALIFIED',qualification='exact finite60-step fitting recipe, not convergence/stationarity',
        proposal_steps=60,visited_hard_predictors=61,selected_iteration=incumbent['iteration'],gamma=incumbent['gamma'],
        selected_surrogate=incumbent['surrogate'],selected_deployed=incumbent['deployed'],initial_deployed=records[0]['deployed_selection'],
        maximum_field_residual=maximum_residual,maximum_gamma_root_residual=max(r['residual'] for r in roots),
        gamma_root_receipts=roots,trajectory=records,count_scale=problem['count_scale'],lambda_gamma=penalty)


def _save_state(problem,fields,bank,theta,gamma,mode,panel):
    with torch.no_grad():
        U=unary(problem['cache'],theta,problem['normalizer'],mode=='same_orientation')
        values,supported,residual=source_fields(problem,theta,U,mode)
        relations=np.zeros(tuple(U.shape))
        for p,(lo,hi) in enumerate(zip(problem['offsets'][:-1],problem['offsets'][1:])):
            relations[lo:hi,lo:hi]=relation(U[lo:hi,lo:hi],problem['scenes'][p]['xy'],theta).numpy()
    b,all_supported=native_anchor(fields)
    arrays=dict(projection=problem['projection'],channel_mean=problem['mean'],channel_scale=problem['scale'],channel_active=problem['active'],
        theta=theta.numpy().copy(),gamma=np.asarray(gamma),cost_normalizer=np.asarray(problem['normalizer']),
        source_tokens=problem['merged']['tokens'],source_weights=problem['merged']['weights'],source_xy=problem['merged']['xy'],
        source_offsets=problem['offsets'],source_relations=relations,source_contrasts=torch.cat(values).numpy(),
        source_mask=np.concatenate(problem['source_masks']),source_supported=torch.stack(supported).numpy(),
        anchor=b.numpy(),supported=all_supported)
    meta=dict(schema=SCHEMA,mode=mode,bank=str(bank.path),bank_sha256=H.sha(bank.path),panel=list(panel),
        source_cases=[f['case'] for f in fields],source_ids=[list(f['ids']) for f in fields],parameter_names=list(PARAMETER_NAMES),
        supported_sources_per_gene=[np.flatnonzero(arrays['source_supported'][:,g]).tolist() for g in range(len(panel))],
        arrays_sha256={k:array_sha(v) for k,v in arrays.items()},cost_cache_identity=problem['cache']['identity'],
        preprocessing_contract='shared ALL fitting H scaler across pseudoquery episodes; no pseudoquery RNA in reference field/anchor; deployment freezes scaler',
        query_contract='complete declared H-only ROI scene; query subsetting changes scene relation input, no hidden neighbor RNA',
        artifact_contract='source H/denoised RNA-derived fields/masks are PRIVATE data artifacts outside Git; state is not an RNA-free model',
        constants=dict(seed=405,projected_channels=32,scale_floor=SCALE_FLOOR,eta=ETA,mirror_steps=40,mirror_step=.1,gauge_floor=-30.,
            unary_temperature=.1,cls_weight=1/197,proposal_step=.01,temperature_factors=[1.,.1,.01],steps_per_temperature=20,
            null_prior=.2,subgradient='torch.max first index at ties; gauge clip equality derivative0; finite gradient claims exclude ties',
            normalization='positive median all unordered distinct fitting pairs/all8 full initial orientation costs; fallback1; divide before logmeanexp',
            smoothing='symmetric adjacency exp(-U)*exp(-normalizedXY^2/2), diagonal0, mean degree normalization',
            covariance='use full anchor+contrast weights; no unconditional confidence interval or physical registration claim'),
        source_target_sha256=[array_sha(np.asarray(f['y'])) for f in fields],source_mask_sha256=[array_sha(f['mask']) for f in fields],
        maximum_final_field_residual=residual,scientific_evidence=False)
    return dict(arrays=arrays,meta=meta)


def fit(fields,config):
    """Complete finite native-risk scene learner. No actual-data admission implied."""
    start=time.monotonic();torch.set_num_threads(1)
    mode=config.get('mode','scene');require(mode in MODES,'declared finite scene mode')
    require(config.get('seed',405)==405,'fixed source projection seed405')
    panel=list(config['panel']);require(len(panel)>0 and len(set(panel))==len(panel),'unique ordered native panel')
    require(all(np.shape(f['y'])==(len(f['rows']),len(panel)) for f in fields),'count/panel shape')
    bank,_=H.rows(fields);problem=prepare_training(bank,fields)
    theta,gamma,report=optimize(problem,mode);state=_save_state(problem,fields,bank,theta,gamma,mode,panel)
    report.update(seconds=time.monotonic()-start,mode=mode,parameter_count=16,source_scenes=2,
        cost_cache_identity=problem['cache']['identity'],source_field_artifacts_private=True,scientific_evidence=False)
    return state,report


def _query_predictions(query,arrays,meta):
    """No source RNA loading/fitting: saved denoised fields and relations only."""
    theta=tensor(arrays['theta']);mode=meta['mode'];normalizer=float(arrays['cost_normalizer'])
    source=dict(tokens=arrays['source_tokens'],weights=arrays['source_weights'],xy=arrays['source_xy'],
        ids=[(case,sid) for case,ids in zip(meta['source_cases'],meta['source_ids']) for sid in ids],case='SAVED_SOURCE')
    cross=unary(pair_cost_cache(query,source),theta,normalizer,mode=='same_orientation')
    within=unary(pair_cost_cache(query,query),theta,normalizer,mode=='same_orientation')
    Cq=relation(within,query['xy'],theta);local=torch.zeros((len(query['tokens']),len(meta['panel'])),dtype=DTYPE);joint=torch.zeros_like(local)
    supported=torch.as_tensor(arrays['source_supported'],dtype=torch.bool);counts=supported.sum(0).clamp(min=1).to(DTYPE)
    for p,(lo,hi) in enumerate(zip(arrays['source_offsets'][:-1],arrays['source_offsets'][1:])):
        Cr=tensor(arrays['source_relations'][lo:hi,lo:hi]);U=cross[:,lo:hi]
        P0=transport(U,Cq,Cr,theta,0);P=transport(U,Cq,Cr,theta,40) if mode!='local' else P0
        v=tensor(arrays['source_contrasts'][lo:hi]);mass=supported[p].to(DTYPE)/counts
        local+=(len(query['tokens'])*P0[:,1:]@v)*mass[None,:]
        joint+=(len(query['tokens'])*P[:,1:]@v)*mass[None,:]
    raw=tensor(arrays['anchor'])+local+float(arrays['gamma'])*(joint-local)
    result=torch.clamp(raw,min=0.)
    if not bool(torch.isfinite(result).all()):raise FitIncomplete('nonfinite saved scene query')
    return result.numpy()


def predict(state,h,config):
    """Saved complete-scene H-only inference, CPU float64, no query RNA/refit."""
    torch.set_num_threads(1);meta=state['meta'];arrays=state['arrays']
    require(meta['schema']==SCHEMA,'saved scene schema')
    require(not {'y','mask'}&set(h) and h['case'] not in meta['source_cases'],'independent H-only scene query')
    require(h['bank']==meta['bank'] and H.sha(h['bank'])==meta['bank_sha256'],'immutable H-only bank identity')
    require(all(array_sha(v)==meta['arrays_sha256'].get(k) for k,v in arrays.items()),'saved scene artifact identity')
    bank,_=H.rows([h]);query=_scene(bank,h,arrays['projection'],arrays['channel_mean'],arrays['channel_scale'],arrays['channel_active'])
    with torch.no_grad():return _query_predictions(query,arrays,meta)
