"""Named identity oracles only: exhaustive signs and two-gene integration.
No scientific data, fitting, learning simulation or old-source imports.
"""
import time
started_cpu=time.process_time()
import itertools, json, math, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
SNAPSHOT={
'd404_transport_reconstruction_v038.md':'6e9f7425014913f92d5971fdbf1d126bd58a082de9b4f60034eb21a179f63b87',
'd404_transport_reconstruction_v038.json':'a9a9320d5252de42e38450bd8c078b9004e7cfba78834c27e4f054d3994e1502',
'd404_whole_reconstruction_v038.md':'a05fa023be4e880e2feb5131147145bb6aba2496bbdfa67e8887321803f2d345',
'd404_whole_reconstruction_v038.json':'ef5b378286d13080b9a2a86d3f2bb941e891d4c29169478140e5185dccfb90e3'}

def main():
    designs=[np.array([[1,0],[1,1],[1,2.]],float),np.array([[1,0],[1,2],[1,3.]],float),np.array([[1,1],[1,3],[1,5.]],float)]
    masks=[np.array([[1,1],[1,0],[1,1]],bool),np.array([[1,1],[0,1],[1,1]],bool),np.array([[1,0],[1,1],[1,1]],bool)]
    B=np.array([[20,20],[1,-1.]],float)
    Q=np.array([[2,1],[1,3.]],float)
    pattern=np.array([[1,-1],[-1,1],[1,1.]],float)
    scales=[2,3,4]
    values=[]; positive=[]; minimum_y=math.inf; ols_errors=[]
    for signs in itertools.product([-1,1],repeat=3):
        operators=[]
        for s,X in enumerate(designs):
            Y=X@B+signs[s]*scales[s]*pattern
            minimum_y=min(minimum_y,float(Y.min()))
            Bs=np.empty((2,2))
            for g in range(2):
                a=X[masks[s][:,g]];y=Y[masks[s][:,g],g]
                Bs[:,g]=np.linalg.solve(a.T@a,a.T@y)
            operators.append(Bs)
        total=sum(operators)
        U=(total.T@Q@total-sum(a.T@Q@a for a in operators))/6
        eig,V=np.linalg.eigh(U)
        values.append(U);positive.append((V*np.maximum(eig,0))@V.T)
        ols_errors.append(np.stack(operators)-B)
    target=B.T@Q@B
    # A different scalar identity; finite symmetric independent errors, not fitted data.
    beta=2.;sd=np.array([1.,2.,3.]);scalar=[]
    for signs in itertools.product([-1,1],repeat=3):
        b=beta+np.array(signs)*sd
        scalar.append((b.sum()**2-(b*b).sum())/6)
    var_formula=4*beta**2*np.sum(sd**2)/9+4*sum(sd[i]**2*sd[j]**2 for i in range(3) for j in range(i+1,3))/(9*4)
    u_result={'designs':[a.tolist() for a in designs],'gene_masks':[a.astype(int).tolist() for a in masks],'common_B':B.tolist(),'common_Q':Q.tolist(),'noise_pattern':pattern.tolist(),'source_noise_scales':scales,'sign_configurations':8,'minimum_nonnegative_integer_Y':minimum_y,'max_abs_source_OLS_mean_error':float(abs(np.mean(ols_errors,axis=0)).max()),'expected_U':np.mean(values,axis=0).tolist(),'target_BprimeQB':target.tolist(),'max_abs_U_expectation_error':float(abs(np.mean(values,axis=0)-target).max()),'mean_positive_part_minus_target':(np.mean(positive,axis=0)-target).tolist(),'positive_part_bias_frobenius':float(np.linalg.norm(np.mean(positive,axis=0)-target)),'minimum_realized_U_eigenvalue':float(min(np.linalg.eigvalsh(a).min() for a in values)),'scalar_beta':beta,'scalar_error_sd':sd.tolist(),'scalar_expected_U':float(np.mean(scalar)),'scalar_variance_enumerated':float(np.var(scalar)),'scalar_variance_formula':float(var_formula),'scalar_variance_abs_error':float(abs(np.var(scalar)-var_formula))}
    # Unequal gene mask precision. Integrate each Gaussian PRIOR times risk tilt.
    D=np.diag([2.,.5]);h=np.array([1.,.75]);pi=np.array([.2,.5,.3])
    covs=[np.array([[1.,.6],[.6,2.]]),np.diag([.2,1.5])]
    q,w=np.polynomial.hermite.hermgauss(48)
    z=np.array(list(itertools.product(q,q)))*math.sqrt(2)
    qw=np.array([a*b/math.pi for a in w for b in w])
    analytic_evidence=[1.];quadrature_evidence=[1.];means=[np.zeros(2)];Vs=[np.zeros((2,2))];quad_b=[np.zeros(2)]
    for U in covs:
        V=np.linalg.inv(np.linalg.inv(U)+D);m=V@h
        evidence=float(np.exp(.5*h@V@h)/math.sqrt(np.linalg.det(np.eye(2)+U@D)))
        b=z@np.linalg.cholesky(U).T
        tilt=np.exp(b@h-.5*np.einsum('ni,ij,nj->n',b,D,b))
        qe=float(np.sum(qw*tilt));qb=np.sum((qw*tilt)[:,None]*b,axis=0)
        analytic_evidence.append(evidence);quadrature_evidence.append(qe);means.append(m);Vs.append(V);quad_b.append(qb)
    weights=pi*np.array(analytic_evidence);weights/=weights.sum()
    qweights=pi*np.array(quadrature_evidence);qweights/=qweights.sum()
    mean=sum(a*m for a,m in zip(weights,means))
    quadmean=sum(p*b for p,b in zip(pi,quad_b))/float(pi@quadrature_evidence)
    def density(x,cov,loc):
        a=x-loc
        return float(np.exp(-.5*a@np.linalg.solve(cov,a))/(2*math.pi*math.sqrt(np.linalg.det(cov))))
    x=np.array([.3,-.7]);normalizer=float(pi@analytic_evidence)
    direct=sum(pi[k+1]*density(x,U,np.zeros(2)) for k,U in enumerate(covs))*math.exp(h@x-.5*x@D@x)/normalizer
    factored=sum(weights[k+1]*density(x,Vs[k+1],means[k+1]) for k in range(2))
    g_result={'gene_specific_D':D.tolist(),'h':h.tolist(),'pi_spike_then_components':pi.tolist(),'component_covariances':[U.tolist() for U in covs],'hermite_order_per_dimension':48,'prior_evidence_analytic':analytic_evidence,'prior_evidence_quadrature':quadrature_evidence,'evidence_max_abs_error':float(abs(np.array(analytic_evidence)-quadrature_evidence).max()),'responsibilities_analytic':weights.tolist(),'responsibilities_quadrature':qweights.tolist(),'responsibility_max_abs_error':float(abs(weights-qweights).max()),'posterior_mean_analytic':mean.tolist(),'posterior_mean_quadrature':quadmean.tolist(),'posterior_mean_max_abs_error':float(abs(mean-quadmean).max()),'density_test_point':x.tolist(),'posterior_continuous_density_direct':direct,'posterior_continuous_density_component_update':factored,'density_abs_error':float(abs(direct-factored))}
    cpu=time.process_time()-started_cpu
    report={'status':'NAMED_IDENTITY_ORACLES_ONLY_NO_EFFICACY','snapshot_time':'2026-10-30T23:40:42.8924407+08:00','snapshot_HEAD':'56b43e5','source_hashes_at_review_snapshot':SNAPSHOT,'source_hashes_at_oracle_execution':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SNAPSHOT},'oracle_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'Ustat':u_result,'single_feature_Gibbs':g_result,'cpu_seconds_including_imports':cpu,'checks':{'Ustat_unbiased':u_result['max_abs_U_expectation_error']<1e-9,'scalar_variance_formula':u_result['scalar_variance_abs_error']<1e-10,'PSD_projection_is_biased':u_result['positive_part_bias_frobenius']>1e-8,'Gibbs_integral':g_result['evidence_max_abs_error']<1e-8 and g_result['posterior_mean_max_abs_error']<1e-8,'Gibbs_density_ratio':g_result['density_abs_error']<1e-12,'cpu_under_20_seconds':cpu<20}}
    (ROOT/'d404_predictive_sharing_review_v038.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'checks':report['checks'],'cpu_seconds':cpu,'Ustat_error':u_result['max_abs_U_expectation_error'],'PSD_projection_bias':u_result['positive_part_bias_frobenius'],'variance_error':u_result['scalar_variance_abs_error'],'Gibbs_evidence_error':g_result['evidence_max_abs_error'],'Gibbs_mean_error':g_result['posterior_mean_max_abs_error'],'Gibbs_density_error':g_result['density_abs_error']},indent=2))

if __name__=='__main__':
    main()
