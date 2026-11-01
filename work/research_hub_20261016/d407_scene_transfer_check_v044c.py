"""Independent named finite circuits for scene R2. Invented arrays only."""
import os,sys,time,json,subprocess,traceback,uuid
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
EXPECTED_MOTIF_NOT_USED=True

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def tensor(x,requires_grad=False):
    import torch
    return torch.tensor(x,dtype=torch.float64,requires_grad=requires_grad)

def array(x):
    return x.detach().cpu().numpy() if hasattr(x,'detach') else x

def manual_group_costs(qtokens,rtokens,qweights,rweights,perms):
    import numpy as np
    # Canonical fixture layout is [site,role,CLS+patch,channel]. Each group SUMS
    # four channel distances; source token masses move with the D4 permutation.
    nq,nr=len(qtokens),len(rtokens);n=qtokens.shape[2]-1
    group=np.zeros((2,nq,nr,len(perms),8));cls=np.zeros((2,nq,nr,8))
    for role in range(2):
        for i in range(nq):
            for j in range(nr):
                a=qweights[i]/np.sum(qweights[i]) if role==0 else np.ones(n)/n
                b=rweights[j]/np.sum(rweights[j]) if role==0 else np.ones(n)/n
                cls[role,i,j]=((qtokens[i,role,0]-rtokens[j,role,0])**2).reshape(8,4).sum(1)/197
                for r,perm in enumerate(perms):
                    diff=(qtokens[i,role,1:]-rtokens[j,role,1:][perm])**2
                    group[role,i,j,r]=np.sum(((a+b[perm])/2)[:,None]*diff.reshape(n,8,4).sum(2),axis=0)
    return group,cls

def manual_transport(U,Cq,Cr,theta,steps):
    """Separate NumPy finite algorithm: explicit four-index FGW derivative."""
    import numpy as np
    nq,nr=U.shape;a=np.full(nq,1/nq);prior=np.r_[.2,np.full(nr,.8/nr)]
    c0,alpha,rho,eps=theta[12:16]
    z=-np.column_stack((np.full(nq,c0),U))/eps+np.log(prior)
    def gauge(v):return np.maximum(v-v.max(1,keepdims=True),-30)
    def plan(v):
        p=np.exp(v-v.max(1,keepdims=True));return a[:,None]*p/p.sum(1,keepdims=True)
    z=gauge(z);P=plan(z)
    for _ in range(steps):
        real=P[:,1:];col=real.sum(0)
        # Direct index summation independently checks compact matrix formula.
        qgrad=np.zeros_like(real)
        for i in range(nq):
            for j in range(nr):
                qgrad[i,j]=2*sum((Cq[i,k]-Cr[j,l])**2*real[k,l] for k in range(nq) for l in range(nr))
        grad=np.column_stack((np.full(nq,c0),U+alpha*qgrad+2*rho*(col-.8/nr)/(.8/nr)))
        grad+=eps*(np.log(P/(a[:,None]*prior))+1)
        z=gauge(z-.1*grad);P=plan(z)
    return P

def field_circuit(S):
    import numpy as np
    eta=1e-3;kap=.7;edge=.8;L=np.array([[edge,-edge],[-edge,edge]])
    y=np.array([[2.],[8.]]);mask=np.ones_like(y,bool)
    actual,supported,residual=S.count_field(tensor(y),tensor(mask),tensor(L),tensor(kap))
    c=1/(1+eta+2*kap*edge);v=c*(y-y.mean())
    np.testing.assert_allclose(array(actual),v,atol=1e-13)
    h=np.ones(2)/2;C=np.eye(2)-np.ones((2,1))*h;A=np.eye(2)+kap*L+eta*np.eye(2)
    matrix=C@np.linalg.solve(A,C);t=np.array([[1.,0.]])
    full=h[None,:]+t@matrix;expected=np.array([[(1+c)/2,(1-c)/2]])
    np.testing.assert_allclose(full,expected,atol=1e-14)
    mu=np.array([3.,9.]);variance=(full@np.diag(mu)@full.T).item()
    reference=((1+c)**2*mu[0]+(1-c)**2*mu[1])/4
    np.testing.assert_allclose(variance,reference,atol=1e-14)
    cross=c*(mu[0]-mu[1])/2
    assert abs(cross)>1
    # Arbitrary mask, single-observed and wholly unsupported source genes.
    L3=np.array([[1.,-1.,0.],[-1.,2.,-1.],[0.,-1.,1.]])
    yy=np.array([[2.,5.,0.],[99.,5.,0.],[8.,5.,0.]])
    mm=np.array([[1,1,0],[0,0,0],[1,0,0]],bool)
    vv,ss,rr=S.count_field(tensor(yy),tensor(mm),tensor(L3),tensor(kap))
    refs=[]
    for g in range(3):
        m=mm[:,g].astype(float)
        if not m.any():refs.append(np.zeros(3));continue
        hh=m/m.sum();CC=np.eye(3)-np.ones((3,1))*hh
        AA=np.diag(m)+kap*L3+eta*np.eye(3)
        refs.append(CC@np.linalg.solve(AA,np.diag(m)@CC@yy[:,g]))
    np.testing.assert_allclose(array(vv),np.column_stack(refs),atol=1e-12)
    np.testing.assert_allclose(array(vv)[:,1:],0,atol=1e-13)
    assert list(array(ss))==[True,True,False]
    return dict(two_site_attenuation=c,full_K_variance=variance,twice_anchor_contrast_covariance=cross,
        independent_two_centering_masked_S=True,single_observation_and_constant_zero=True,unsupported_source_excluded=True,
        residual=float(array(rr)))

def cache_circuit(S):
    import numpy as np,torch
    rng=np.random.default_rng(5405)
    def scene(n):
        tokens=rng.normal(size=(n,2,5,32));w=rng.uniform(.01,1,size=(n,4));w/=w.sum(1,keepdims=True)
        return dict(tokens=tokens,weights=np.stack((w,np.full_like(w,.25)),axis=1),xy=rng.normal(size=(n,2)),ids=['s'+str(i) for i in range(n)])
    q=scene(3);r=scene(4);cache=S.pair_cost_cache(q,r);reverse=S.pair_cost_cache(r,q)
    perms=S._permutations(2);assert len(set(tuple(p) for p in perms))==8
    manual,cls=manual_group_costs(q['tokens'],r['tokens'],q['weights'][:,0],r['weights'][:,0],perms)
    np.testing.assert_allclose(array(cache['grid']),manual,atol=1e-13,rtol=0)
    np.testing.assert_allclose(array(cache['cls'])/197,cls,atol=1e-13,rtol=0)
    symmetry=0
    for k,perm in enumerate(perms):
        inverse=np.argsort(perm);ki=next(i for i,p in enumerate(perms) if np.array_equal(p,inverse))
        symmetry=max(symmetry,float(np.max(np.abs(array(cache['grid'])[:,:,:,k]-array(reverse['grid'])[:,:,:,ki].transpose(0,2,1,3)))))
    assert symmetry<1e-12
    theta=S.initialize().clone().requires_grad_(True);normalizer=7.3
    direct=((manual+cls[:,:,:,None,:])*array(theta)[:8]).sum(-1)
    direct=(direct*array(theta)[8:10,None,None,None]).sum(0)/normalizer
    maximum=(-direct/.1).max(-1);manualU=-.1*(maximum+np.log(np.exp(-direct/.1-maximum[:,:,None]).mean(-1)))
    np.testing.assert_allclose(array(S.unary(cache,theta,normalizer)),manualU,atol=1e-13,rtol=0)
    np.testing.assert_allclose(array(S.unary(cache,theta,normalizer,True)),direct[:,:,0],atol=1e-13)
    selfcache=S.pair_cost_cache(q,q);norm=S.initial_normalizer(selfcache)
    costs=array(S.orientation_costs(selfcache,S.initialize()));positives=costs[np.triu_indices(3,1)].ravel();positives=positives[positives>0]
    np.testing.assert_allclose(norm,np.median(positives),atol=1e-14)
    U=S.unary(selfcache,theta,norm);C=S.relation(U,q['xy'],theta)
    assert np.min(np.diag(array(U)))>0 and np.all(np.diag(array(C))==0)
    constant=dict(q,tokens=np.zeros_like(q['tokens']))
    np.testing.assert_array_equal(array(S.unary(S.pair_cost_cache(constant,constant),theta,1.)),np.zeros((3,3)))
    val=S.unary(cache,theta,normalizer).square().sum();grad=torch.autograd.grad(val,theta)[0];errors=[]
    for j in range(10):
        plus=array(theta).copy();minus=plus.copy();plus[j]+=2e-6;minus[j]-=2e-6
        fp=float(S.unary(cache,tensor(plus),normalizer).square().sum());fm=float(S.unary(cache,tensor(minus),normalizer).square().sum())
        errors.append(abs((fp-fm)/(4e-6)-float(grad[j])))
    assert max(errors)<2e-6,max(errors)
    return dict(direct_group_SUM_cache_max=float(np.max(np.abs(array(cache['grid'])-manual))),
        inverse_D4_weighted_symmetry_max=symmetry,group_and_role_unary_gradient_max=max(errors),
        asymmetric_self_U_min=float(np.diag(array(U)).min()),relation_diagonal_zero=True,constant_grid_U_zero=True,
        shared_full8_initial_normalizer=norm,theoretical36site_tensor_bytes=2*36*36*8*8*8,
        actual_cache_shape=list(cache['grid'].shape))

def transport_circuit(S):
    import numpy as np,torch
    theta=np.r_[np.ones(10),.4,.7,.3,.5,.1,.5]
    U=np.array([[.2,.9,1.3],[1.1,.4,.7],[.8,.6,.1]])
    Cq=np.array([[0.,.3,1.],[.3,0.,.8],[1.,.8,0.]])
    Cr=np.array([[0.,.6,1.2],[.6,0.,.4],[1.2,.4,0.]])
    reports={}
    for steps in (0,40):
        actual=S.transport(tensor(U),tensor(Cq),tensor(Cr),tensor(theta),steps=steps)
        ref=manual_transport(U,Cq,Cr,theta,steps)
        np.testing.assert_allclose(array(actual),ref,atol=2e-13,rtol=0)
        np.testing.assert_allclose(array(actual).sum(1),1/3,atol=1e-15)
        assert (array(actual)[:,0]>0).all() and (array(actual)[:,1:].sum(1)<1/3).all()
        reports[str(steps)]=dict(max_error=float(np.max(np.abs(array(actual)-ref))),null_positive=True)
    # Gauge subgradient at equal maxima: torch.max picks first index. A tie-
    # preserving direction has a valid FD; no arbitrary-tie smoothness asserted.
    z=tensor([[1.,1.,.3]],True);v=S.gauge(z);v[0,1].backward()
    np.testing.assert_array_equal(array(z.grad),np.array([[-1.,1.,0.]]))
    d=np.array([[.2,.2,-.4]]);eps=1e-6
    fd=(array(S.gauge(tensor(array(z)+eps*d)))-array(S.gauge(tensor(array(z)-eps*d))))/(2*eps)
    np.testing.assert_allclose(fd,np.array([[0.,0.,-.6]]),atol=1e-9)
    boundary=tensor([[0.,-30.,-31.]],True);S.gauge(boundary)[0,1:].sum().backward()
    np.testing.assert_array_equal(array(boundary.grad),np.zeros((1,3)))
    # Every matrix and every transport coefficient path stays attached.
    ut=tensor(U,True);cq=tensor(Cq,True);cr=tensor(Cr,True);th=tensor(theta,True)
    coefficient=tensor(np.arange(12).reshape(3,4)/10)
    objective=(S.transport(ut,cq,cr,th,steps=40)*coefficient).sum();grads=torch.autograd.grad(objective,(ut,cq,cr,th))
    errors={}
    for name,base,g in zip(('U','Cq','Cr','theta'),(U,Cq,Cr,theta),grads):
        values=np.zeros_like(base)
        for index in np.ndindex(base.shape):
            if name=='theta' and index[0]<12:continue
            plus=base.copy();minus=base.copy();plus[index]+=2e-6;minus[index]-=2e-6
            args=[U,Cq,Cr,theta];which=('U','Cq','Cr','theta').index(name)
            args[which]=plus;vp=float((array(S.transport(*[tensor(a) for a in args],steps=40))*array(coefficient)).sum())
            args[which]=minus;vm=float((array(S.transport(*[tensor(a) for a in args],steps=40))*array(coefficient)).sum())
            values[index]=(vp-vm)/(4e-6)
        if name=='theta':values[:12]=array(g)[:12]
        error=float(np.max(np.abs(values-array(g))));assert error<2e-7,(name,error)
        errors[name]=error
    return dict(finite_plans=reports,full_transport_gradient_fd=errors,gauge_first_index_tie_subgradient=True,tie_preserving_direction_fd=True)

def gamma_circuit(S):
    import numpy as np
    reports=[]
    for A,b,tau in ((1.,-.1,.2),(1.,.6,.1),(4.,8.,1.)):
        gamma,report=S.gamma_root(A,b,tau);g=float(array(gamma))
        # Independent root solve directly in probability for these nonsaturated
        # cases, avoiding the implementation's logit circuit.
        lo=np.nextafter(0.,1.);hi=np.nextafter(1.,0.)
        for _ in range(150):
            mid=(lo+hi)/2;derivative=2*A*mid-2*b+tau*(np.log(mid)-np.log1p(-mid))
            if derivative>0:hi=mid
            else:lo=mid
        expected=(lo+hi)/2
        assert 0<g<1 and abs(g-expected)<1e-12
        reports.append(dict(A=A,b=b,tau=tau,gamma=g,reference_error=abs(g-expected),qualification=report))
    # A hard gamma=0 still leaves a nonzero warm scene Jacobian. The true warm
    # profiled objective FD equals the fixed-gamma envelope derivative.
    def loss(t):
        local=2.;joint=2.2+t;delta=joint-local;y=1.;penalty=.01;tau=.2
        A=delta*delta+penalty;b=delta*(y-local)
        gamma,_=S.gamma_root(A,b,tau);g=float(array(gamma));residual=y-local-g*delta
        return residual**2+penalty*g*g+tau*(g*np.log(g)+(1-g)*np.log1p(-g)),g,residual
    value,g,residual=loss(0);fd=(loss(2e-6)[0]-loss(-2e-6)[0])/(4e-6);envelope=-2*residual*g
    assert abs(fd-envelope)<1e-8 and abs(envelope)>1e-4
    assert np.clip((.2*(1-2))/(.2**2+.01),0,1)==0
    try:S.gamma_root(1.,1e6,.1)
    except S.FitIncomplete:unqualified_root_rejected=True
    else:raise AssertionError('unqualified saturated/bracket root accepted')
    return dict(qualified_roots=reports,near_hard_zero_gamma=g,warm_nonzero_scene_envelope=envelope,
                warm_profile_fd_error=abs(fd-envelope),unqualified_root_rejected=unqualified_root_rejected,
                claim='Nonzero dj/dtheta circuit; symmetry/box faces may still block progress')

def fixture(S,p):
    import numpy as np
    rng=np.random.default_rng(7405);tokens=rng.normal(size=(10,2,5,8)).astype(np.float32)
    tokens[3:7]=tokens[3:7]*1.1+.35
    weights=rng.uniform(.1,1,size=(10,4));weights[0,0]=0
    positions=rng.normal(size=(10,2));ids=['A'+str(i) for i in range(3)]+['B'+str(i) for i in range(4)]+['Q'+str(i) for i in range(3)]
    cases=['A']*3+['B']*4+['Q']*3
    for n,a in [('tokens',tokens),('weights',weights),('positions',positions)]:np.save(p/(n+'.npy'),a)
    bp=p/'bank.json';dump(bp,dict(status='H_ONLY_BANK_SEALED',ids=ids,cases=cases,**{n:dict(file=n+'.npy',sha256=S.H.sha(p/(n+'.npy'))) for n in ('tokens','weights','positions')}))
    fields=[]
    for case,rows,signal in [('A',[0,1,2],[0,6,2]),('B',[3,4,5,6],[1,7,0,3])]:
        y=np.column_stack((signal,np.full(len(rows),5.),np.arange(len(rows)),np.zeros(len(rows)))).astype(float)
        mask=np.ones(y.shape,bool);mask[:,3]=False
        if case=='B':mask[:,2]=False;mask[1,0]=False;y[1,0]=np.nan
        fields.append(dict(case=case,ids=tuple(ids[i] for i in rows),rows=rows,bank=str(bp),y=y,mask=mask))
    return S.H.Bank(str(bp)),fields,dict(case='Q',ids=ids[7:],rows=[7,8,9],bank=str(bp))

def integrated_gradient(S,problem):
    import numpy as np,torch
    theta=S.initialize().clone().requires_grad_(True);tau=.1*problem['count_scale']
    value,local,joint,diag=S.warm_objective(problem,theta,tau)
    gradient=torch.autograd.grad(value,theta,retain_graph=True)[0];fd=[];eps=2e-5
    for j in range(16):
        plus=array(theta).copy();minus=plus.copy();plus[j]+=eps;minus[j]-=eps
        vp=float(S.warm_objective(problem,tensor(plus),tau)[0]);vm=float(S.warm_objective(problem,tensor(minus),tau)[0]);fd.append((vp-vm)/(2*eps))
    error=float(np.max(np.abs(fd-array(gradient))));assert error<3e-6,(error,fd,array(gradient))
    # Verify scene and smoothing/relations actually have nonzero attached paths,
    # as distinct from the scalar dead-zone example alone.
    probe=tensor(np.random.default_rng(23).normal(size=tuple(joint.shape)))
    jac=torch.autograd.grad((joint*probe).sum(),theta)[0]
    assert float(torch.linalg.vector_norm(jac))>1e-5
    assert abs(float(jac[11]))>1e-8,'kappa/cholesky path disconnected'
    assert float(torch.linalg.vector_norm(jac[10:]))>1e-5
    # Holding all allowed fitting H fixed, changing pseudoquery A's RNA cannot
    # alter B->A memory prediction. It may alter the reverse fitting episode.
    import copy
    changed=copy.copy(problem);changed['source_y']=list(problem['source_y']);changed['source_y'][0]=problem['source_y'][0]+100
    changed['episode_anchors']=list(problem['episode_anchors']);changed['episode_anchors'][0]=problem['episode_anchors'][0]+100
    nl,nj,_=S.training_outputs(changed,theta);nA=len(problem['fields'][0]['rows'])
    np.testing.assert_allclose(array(local)[:nA],array(nl)[:nA],atol=1e-13)
    np.testing.assert_allclose(array(joint)[:nA],array(nj)[:nA],atol=1e-13)
    ll,jj,_=S.training_outputs(problem,theta,'local');np.testing.assert_array_equal(array(ll),array(jj))
    # Conditional derivative circuit using actual transport/field outputs and a
    # fixed synthetic surrogate target chosen to make b<0. It is not another
    # count-data fit and introduces no claimed biological observation law.
    dead=dict(problem,target=(2*local-joint).detach())
    dead_value,dl,dj,dead_diag=S.warm_objective(dead,theta,tau)
    hard=S.hard_candidate(dl,dj,dead['target'],dead['weight'],.001*dead['count_scale'])
    assert hard['gamma']==0.
    dead_grad=torch.autograd.grad(dead_value,theta)[0]
    plus=array(theta).copy();minus=plus.copy();plus[13]+=eps;minus[13]-=eps
    dp=float(S.warm_objective(dead,tensor(plus),tau)[0]);dm=float(S.warm_objective(dead,tensor(minus),tau)[0]);dead_fd=(dp-dm)/(2*eps)
    assert abs(dead_fd-float(dead_grad[13]))<3e-6
    assert abs(float(dead_grad[13]))>1e-10,'actual alpha warm path disconnected at hard gamma0'
    return dict(full_theta_parameters=16,warm_envelope_coordinate_fd_max=error,scene_jacobian_norm=float(torch.linalg.vector_norm(jac)),
        kappa_cholesky_jacobian=float(jac[11]),warm_gamma=diag['gamma_warm'],field_residual=diag['maximum_field_residual'],
        pseudoquery_RNA_memory_isolation=True,local_zero_iteration_removal_exact=True,theta_gradient=array(gradient).tolist(),
        actual_pipeline_hard_gamma0_warm_alpha_gradient=float(dead_grad[13]),
        actual_pipeline_hard_gamma0_warm_alpha_fd_error=abs(dead_fd-float(dead_grad[13])),
        deadzone_scope='Fixed constructed floating surrogate target, actual source fields/transport; not another count fit')

def fit_and_saved(S,bank,fields,query,problem,p):
    import numpy as np,torch
    tracked=[];real_grad=torch.autograd.grad
    def grad(*args,**kw):
        result=real_grad(*args,**kw)
        variables=args[1] if len(args)>1 else kw['inputs']
        if isinstance(variables,torch.Tensor) and variables.numel()==16:tracked.append(array(result[0]).copy())
        return result
    torch.autograd.grad=grad
    try:state,report=S.fit(fields,dict(mode='scene',panel=['signal','constant','A_only','unsupported']))
    finally:torch.autograd.grad=real_grad
    assert report['proposal_steps']==60 and report['visited_hard_predictors']==61 and len(tracked)==60
    trajectory=report['trajectory'];assert len(trajectory)==61
    for i in range(60):
        expected=S._project(np.array(trajectory[i]['theta'])-.01*tracked[i]/max(1,np.linalg.norm(tracked[i])),'scene')
        np.testing.assert_allclose(trajectory[i+1]['theta'],expected,atol=1e-13)
        assert trajectory[i]['tau']==problem['count_scale']*(1.,.1,.01)[i//20]
    selected=min(range(61),key=lambda i:(trajectory[i]['deployed_selection'],i))
    assert report['selected_iteration']==selected
    np.testing.assert_array_equal(state['arrays']['theta'],trajectory[selected]['theta'])
    assert float(state['arrays']['gamma'])==trajectory[selected]['gamma_hard']
    assert state['meta']['supported_sources_per_gene']==[[0,1],[0,1],[0],[]]
    assert state['meta']['preprocessing_contract'].startswith('shared ALL fitting H')
    # Every hard score is independently evaluated from actual finite outputs;
    # only 3 chosen trajectory points are replayed, not a second fitting grid.
    for index in sorted(set((0,selected,60))):
        l,j,_=S.training_outputs(problem,tensor(trajectory[index]['theta']))
        y=problem['target'];w=problem['weight'];pen=.001*problem['count_scale'];delta=j-l
        A=float((w*delta.square()).sum())+pen;b=float((w*delta*(y-l)).sum());gamma=float(np.clip(b/A,0,1))
        raw=l+gamma*delta;sur=float((w*(y-raw).square()).sum())+pen*gamma*gamma
        deployed=float((w*(y-torch.clamp(raw,min=0)).square()).sum())+pen*gamma*gamma
        np.testing.assert_allclose([gamma,sur,deployed],[trajectory[index]['gamma_hard'],trajectory[index]['hard_surrogate'],trajectory[index]['deployed_selection']],atol=1e-10)
    # Concrete surrogate/deployment ranking reversal at hard gamma0; this is a
    # mathematical selection circuit, not claimed actual-tissue reachability.
    y=tensor([[0.],[0.]]);w=tensor([[.5],[.5]])
    one=S.hard_candidate(tensor([[-4.],[5.]]),tensor([[-4.],[5.]]),y,w,.01)
    two=S.hard_candidate(tensor([[-1.],[5.5]]),tensor([[-1.],[5.5]]),y,w,.01)
    assert one['surrogate']>two['surrogate'] and one['deployed']<two['deployed']
    pred=S.predict(state,query,{});assert np.isfinite(pred).all() and np.all(pred>=0)
    np.testing.assert_allclose(pred[:,1],5.,atol=1e-12);np.testing.assert_array_equal(pred[:,3],np.zeros(3))
    # Independent supported-source deployment average: gene A_only must not be
    # diluted by B's absent field. Complete query ROI is held fixed.
    a=state['arrays'];qs=S._scene(bank,query,a['projection'],a['channel_mean'],a['channel_scale'],a['channel_active'])
    theta=tensor(a['theta']);source=dict(tokens=a['source_tokens'],weights=a['source_weights'],ids=['s'+str(i) for i in range(7)])
    U=S.unary(S.pair_cost_cache(qs,source),theta,float(a['cost_normalizer']));within=S.unary(S.pair_cost_cache(qs,qs),theta,float(a['cost_normalizer']))
    Cq=S.relation(within,qs['xy'],theta);contrast=np.zeros_like(pred)
    for source_index,(lo,hi) in enumerate(zip(a['source_offsets'][:-1],a['source_offsets'][1:])):
        P0=S.transport(U[:,lo:hi],Cq,tensor(a['source_relations'][lo:hi,lo:hi]),theta,0)
        P=S.transport(U[:,lo:hi],Cq,tensor(a['source_relations'][lo:hi,lo:hi]),theta,40)
        transfer=(1-float(a['gamma']))*array(P0[:,1:])*3+float(a['gamma'])*array(P[:,1:])*3
        v=a['source_contrasts'][lo:hi];count=np.maximum(a['source_supported'].sum(0),1)
        contrast+=(transfer@v)*a['source_supported'][source_index]/count
    np.testing.assert_allclose(pred,np.maximum(0,a['anchor']+contrast),atol=1e-12)
    np.savez(p/'state.npz',**a);dump(p/'meta.json',state['meta']);dump(p/'query.json',query)
    run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_transfer_check_v044c','--fresh',str(p)],cwd=ROOT,capture_output=True,timeout=30)
    (p/'fresh.log').write_bytes(run.stdout+run.stderr);assert run.returncode==0,(run.stdout+run.stderr).decode(errors='replace')
    np.testing.assert_array_equal(pred,np.load(p/'pred.npy',allow_pickle=False))
    return dict(status=report['status'],proposal_steps=60,hard_candidates=61,selected_iteration=selected,
        selected_gamma=report['gamma'],selected_deployed=report['selected_deployed'],initial_deployed=report['initial_deployed'],
        every_normalized_projected_warm_step_recomputed=True,earliest_minimum_clipped_incumbent=True,
        hard_clip_ranking_reversal_verified=True,supported_source_average_exact=True,
        training_state_explicit_RNA_derived_contrasts_masks_private=True,fresh_saved_H_only_no_fit_no_RNA_exact=True,
        maximum_field_residual=report['maximum_field_residual'],maximum_gamma_root_residual=report['maximum_gamma_root_residual'])

def perform(p):
    import torch
    torch.set_num_threads(1)
    from work.research_hub_20261016 import d407_scene_transfer_v044c as S
    from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
    sha=S.H.sha(Path(S.__file__));start=time.monotonic();mem=memory()
    bank,fields,query=fixture(S,p)
    original_scaler=S._scaler
    class RNATrap:
        def __array__(self,*a,**kw):raise AssertionError('fitting H scaler accessed RNA/mask')
    def scaler(b,fs,projection):
        noRNA=[dict(f,y=RNATrap(),mask=RNATrap()) for f in fs]
        return original_scaler(b,noRNA,projection)
    S._scaler=scaler
    problem=S.prepare_training(bank,fields)
    result=dict(field=field_circuit(S),cache=cache_circuit(S),transport=transport_circuit(S),gamma=gamma_circuit(S))
    memory();result['integrated_gradient']=integrated_gradient(S,problem);memory()
    try:result['fit_and_saved']=fit_and_saved(S,bank,fields,query,problem,p)
    finally:S._scaler=original_scaler
    assert S.H.sha(Path(S.__file__))==sha
    return dict(status='PASS',model_sha256=sha,checker_sha256=S.H.sha(Path(__file__)),checks=result,
        scientific_evidence=False,real_arrays_read=False,seconds=time.monotonic()-start,memory_before=mem,memory_after=memory(),
        limits=dict(OS_available_min_bytes=2*1024**3,private_max_bytes=3*1024**3,BLAS_threads=1,worker_timeout_seconds=180),
        limitations=['Invented 3/4-site scenes and 2x2 encoded grids only; no scientific gain or real admission',
            'Finite60 trajectory and finite40 map are estimator definitions, not stationarity/global optimality',
            'Whole-ROI query is fixed; query subsetting changes relational input and is not an invariance claim',
            'Shared fitting-H preprocessing is transductive across pseudoquery episodes; source RNA memories remain excluded'])

def main():
    if len(sys.argv)>1 and sys.argv[1]=='--fresh':
        import numpy as np,torch
        torch.set_num_threads(1)
        from work.research_hub_20261016 import d407_scene_transfer_v044c as S
        from work.research_hub_20261016.d407_motif_interface_check_v044b import memory
        memory()
        def fail(*a,**kw):raise RuntimeError('saved scene query attempted fitting/source RNA reload')
        S.fit=S.optimize=S.prepare_training=S._scaler=S.count_field=S.native_anchor=S.E.native=fail
        p=Path(sys.argv[2])
        with np.load(p/'state.npz',allow_pickle=False) as f:a={k:f[k] for k in f.files}
        np.save(p/'pred.npy',S.predict(dict(arrays=a,meta=json.loads((p/'meta.json').read_text())),json.loads((p/'query.json').read_text()),{}));return 0
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        p=Path(sys.argv[2])
        try:r=perform(p)
        except BaseException as e:r=dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),scientific_evidence=False)
        dump(p/'result.json',r);return 0 if r['status']=='PASS' else 2
    p=ROOT/'work/d407_scene_transfer_constructed_v044c'/('check_'+uuid.uuid4().hex[:12]);p.mkdir(parents=True)
    try:
        run=subprocess.run([sys.executable,'-B','-m','work.research_hub_20261016.d407_scene_transfer_check_v044c','--worker',str(p)],cwd=ROOT,capture_output=True,timeout=180)
        (p/'worker.log').write_bytes(run.stdout+run.stderr);r=json.loads((p/'result.json').read_text());r['returncode']=run.returncode
    except subprocess.TimeoutExpired:r=dict(status='FAIL',error='180-second worker cap',returncode=3,scientific_evidence=False)
    r['output']=p.relative_to(ROOT).as_posix();dump(p/'receipt.json',r)
    print(json.dumps(dict(status=r['status'],output=r['output'],error=r.get('error'))));return r['returncode']

if __name__=='__main__':raise SystemExit(main())
