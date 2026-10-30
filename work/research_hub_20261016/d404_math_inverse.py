"""D404 restricted mathematical construction, CPU float64, invented tensors only.

Not a fitter, production model, data loader or scientific benefit experiment.
Row vectorization throughout. Query has no RNA argument or variational state.
Run this file directly for the narrowly scoped independent mathematical checks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

DTYPE = torch.float64
SEED = 4042102
LOG2PI = math.log(2.0 * math.pi)


def cholsolve(matrix, rhs):
    return torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))


def logdet(matrix):
    return 2 * torch.log(torch.diagonal(torch.linalg.cholesky(matrix))).sum()


def kron(a, b):
    return torch.kron(a.contiguous(), b.contiguous())


def clipped_normal_moments(mean, variance, limit):
    """Return E[clip(T)] and E[exp(clip(T))], T Gaussian.

    CDF differences use log-CDF or survival differences in the appropriate tail.
    Exact zero variance is evaluated on its deterministic branch only. Positive
    variance derivatives are smooth; at zero variance and a clipping threshold
    no classical smooth variance derivative is claimed.
    """
    if bool((variance < 0).any()):
        raise ValueError("negative Gaussian variance")
    out_log = mean.clamp(-limit, limit).clone()
    out_exp = out_log.exp().clone()
    active = variance > 0
    if not bool(active.any()):
        return out_log, out_exp
    m, v = mean[active], variance[active]
    sd = v.sqrt()
    lo, hi = (-limit - m) / sd, (limit - m) / sd

    def log_interval(a, b):
        # If the interval is in the positive tail, reflect to negative tail.
        reflect = a + b > 0
        aa = torch.where(reflect, -b, a)
        bb = torch.where(reflect, -a, b)
        la, lb = torch.special.log_ndtr(aa), torch.special.log_ndtr(bb)
        return lb + torch.log(-torch.expm1(la - lb))

    plo = torch.special.log_ndtr(lo).exp()
    phi_tail = torch.special.log_ndtr(-hi).exp()
    middle = log_interval(lo, hi).exp()
    normal_lo = torch.exp(-0.5 * lo.square() - 0.5 * LOG2PI)
    normal_hi = torch.exp(-0.5 * hi.square() - 0.5 * LOG2PI)
    elog = -limit * plo + m * middle + sd * (normal_lo - normal_hi) + limit * phi_tail
    shifted = log_interval(lo - sd, hi - sd)
    emean = math.exp(-limit) * plo + torch.exp(m + 0.5 * v + shifted) + math.exp(limit) * phi_tail
    out_log[active], out_exp[active] = elog, emean
    return out_log, out_exp


def h_posterior(x, A, B, D, sigma, K, intercept):
    """Exact H-only Gaussian posterior via a bounded (n*r)-square system.

    zi=B*z0+epsilon_i; X_i=A*zi+D*u+e_i; Cov(vec E)=K kron sigma.
    No observation-space square matrix is built here. K is full SPD, no rank
    approximation or observation subsampling. Returns normalized log p(X).
    """
    n, f = x.shape
    r, g, s = A.shape[1], B.shape[1], D.shape[1]
    one = torch.ones(n, 1, dtype=x.dtype)
    kinv = cholsolve(K, torch.eye(n, dtype=x.dtype))
    sinv_A, sinv_D = cholsolve(sigma, A), cholsolve(sigma, D)
    k = kinv @ one
    Cz = torch.eye(g, dtype=x.dtype) + n * B.T @ B
    Cu = torch.eye(s, dtype=x.dtype) + (one.T @ k).squeeze() * D.T @ sinv_D
    Lz = kron(one, B)
    M, H = A.T @ sinv_A, A.T @ sinv_D
    Lu = kron(k, H)
    prior_precision = torch.eye(n * r, dtype=x.dtype) - Lz @ cholsolve(Cz, Lz.T)
    Q = prior_precision + kron(kinv, M) - Lu @ cholsolve(Cu, Lu.T)
    centered = x - intercept
    base_x = kinv @ centered @ cholsolve(sigma, torch.eye(f, dtype=x.dtype))
    rhs_u = D.T @ base_x.T @ one
    T = base_x @ A - k @ (H @ cholsolve(Cu, rhs_u)).T
    rhs = T.reshape(-1, 1)
    mean = cholsolve(Q, rhs).flatten()
    covariance = cholsolve(Q, torch.eye(n * r, dtype=x.dtype))
    logR = f * logdet(K) + n * logdet(sigma) + logdet(Cu)
    xRinvx = (centered * base_x).sum() - (rhs_u.T @ cholsolve(Cu, rhs_u)).squeeze()
    quadratic = xRinvx - (rhs.T @ mean[:, None]).squeeze()
    evidence = -0.5 * (n * f * LOG2PI + logR + logdet(Cz) + logdet(Q) + quadratic)
    return {"mean": mean, "covariance": covariance, "precision": Q,
            "logdet_covariance": -logdet(Q), "image_log_evidence": evidence,
            "evidence_quadratic": quadratic}


def native_mean(posterior, b, W, C, V, n, limit):
    """Private RNA unit normals are integrated, never set to zero or fitted at query."""
    r = W.shape[1]
    m = posterior["mean"].reshape(n, r)
    blocks = torch.stack([posterior["covariance"][i*r:(i+1)*r, i*r:(i+1)*r] for i in range(n)])
    mean = b[None, :] + m @ W.T
    var = torch.einsum("gr,nrs,gs->ng", W, blocks, W) + C.square().sum(1) + V.square().sum(1)
    return clipped_normal_moments(mean, var, limit)[1]


def query(x, theta, geometry, limit=2.2):
    """H-only API: parameters and fixed H geometry, no Y, mask, q or RNA totals."""
    p = unpack_theta(theta, geometry)
    post = h_posterior(x, p["A"], p["B"], p["D"], p["sigma"], p["K"], p["intercept"])
    return native_mean(post, p["b"], p["W"], p["C"], p["V"], x.shape[0], limit)


def unpack_theta(theta, geometry):
    p = dict(theta)
    raw = theta["sigma_raw"]
    L = torch.tril(raw, diagonal=-1) + torch.diag(torch.nn.functional.softplus(torch.diagonal(raw)) + 0.2)
    p["sigma"] = L @ L.T + 0.1 * torch.eye(raw.shape[0], dtype=raw.dtype)
    p["K"] = 0.4 * torch.eye(geometry.shape[0], dtype=geometry.dtype) + torch.nn.functional.softplus(theta["k_raw"]) * geometry
    return p


def rate_design(W, C, V, n):
    """Linear rate vectors over a=(vec Z,global RNA-private,vec local-private)."""
    g, r = W.shape
    shared, local = C.shape[1], V.shape[1]
    rows = []
    for i in range(n):
        zsel = torch.nn.functional.one_hot(torch.tensor(i), n).to(W.dtype)
        rows.append(torch.cat((kron(zsel[None, :], W), C, kron(zsel[None, :], V)), dim=1))
    return torch.cat(rows, dim=0)


def composite_objective(x, y, mask, theta, phi, geometry, limit=2.2,
                        eta=0.17, gamma=0.08, ridge=0.003):
    """One case's deterministic scaled conditional ELBO + evidence - native MSE.

    phi is free and training-only. No optimizer or convergence claim is made.
    The same observed count O divides both expected log likelihood and KL.
    """
    if mask.sum() <= 0:
        raise ValueError("paired objective requires at least one observed count")
    p = unpack_theta(theta, geometry)
    n, g = y.shape
    post = h_posterior(x, p["A"], p["B"], p["D"], p["sigma"], p["K"], p["intercept"])
    nr = n * p["W"].shape[1]
    h, ell, U = phi["h"], phi["ell"], phi["U"]
    diag = 0.05 + torch.exp(2 * ell)
    design = rate_design(p["W"], p["C"], p["V"], n)
    tm = p["b"].repeat(n) + design @ h
    tv = design.square() @ diag + (design @ U).square().sum(dim=1)
    elog, erate = clipped_normal_moments(tm, tv, limit)
    ll = (mask.flatten() * (y.flatten() * elog - erate - torch.lgamma(y.flatten() + 1))).sum()
    private_dim = h.numel() - nr
    precision = torch.block_diag(post["precision"], torch.eye(private_dim, dtype=x.dtype))
    prior_mean = torch.cat((post["mean"], torch.zeros(private_dim, dtype=x.dtype)))
    diff = h - prior_mean
    logdetS = diag.log().sum() + logdet(torch.eye(U.shape[1], dtype=x.dtype) + U.T @ (U / diag[:, None]))
    trace = (precision.diagonal() * diag).sum() + (U * (precision @ U)).sum()
    kl = 0.5 * (trace + diff @ precision @ diff - h.numel() + post["logdet_covariance"] - logdetS)
    mu = native_mean(post, p["b"], p["W"], p["C"], p["V"], n, limit)
    mse = (mask * (y - mu).square()).sum() / mask.sum()
    celbo = (ll - kl) / mask.sum()
    image = post["image_log_evidence"] / x.numel()
    penalty = ridge * sum(v.square().sum() for v in list(theta.values()) + list(phi.values()))
    objective = celbo + eta * image - gamma * mse - penalty
    return objective, {"conditional_elbo_per_observed": celbo, "kl": kl,
                       "image_log_evidence_per_coordinate": image, "native_mse": mse,
                       "ridge": penalty, "mu": mu, "posterior": post,
                       "q_rate_variance": tv, "rate_design": design}


def full_observed_oracle(x, p):
    """Independent tiny full observed Gaussian calculation; check code only."""
    n, f = x.shape
    r = p["A"].shape[1]
    Lz = kron(torch.ones(n, 1, dtype=x.dtype), p["B"])
    Kz = torch.eye(n*r, dtype=x.dtype) + Lz @ Lz.T
    H = kron(torch.eye(n, dtype=x.dtype), p["A"])
    Lu = kron(torch.ones(n, 1, dtype=x.dtype), p["D"])
    R = kron(p["K"], p["sigma"]) + Lu @ Lu.T
    observed = H @ Kz @ H.T + R
    xx = (x - p["intercept"]).flatten()[:, None]
    mean = Kz @ H.T @ cholsolve(observed, xx)
    cov = Kz - Kz @ H.T @ cholsolve(observed, H @ Kz)
    evidence = -0.5 * (n*f*LOG2PI + logdet(observed) + (xx.T @ cholsolve(observed, xx)).squeeze())
    return mean.flatten(), cov, evidence


def numerical_integrals(mean, variance, limit):
    """Independent deterministic Gauss-Legendre integration in standard-normal z.

    Split at clip kinks and integrate [-12,12]. Omitted normal tails have a
    declared conservative absolute bound exp(L)*2*Phi(-12).
    """
    if variance == 0:
        value = min(limit, max(-limit, mean))
        return value, math.exp(value)
    nodes, weights = np.polynomial.legendre.leggauss(256)
    sd = math.sqrt(variance)
    edges = sorted(set([-12.0, 12.0] + [v for v in [(-limit-mean)/sd, (limit-mean)/sd] if -12 < v < 12]))
    elog, emean = 0.0, 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        z = (b-a)*0.5*nodes + (b+a)*0.5
        measure = (b-a)*0.5*weights*np.exp(-0.5*z*z)/math.sqrt(2*math.pi)
        clipped = np.clip(mean + sd*z, -limit, limit)
        elog += float(measure @ clipped)
        emean += float(measure @ np.exp(clipped))
    return elog, emean


def fixture():
    torch.manual_seed(SEED)
    n, f, r, g, shared, local, qrank = 3, 4, 2, 2, 1, 1, 2
    def random(*shape):
        return 0.25 * torch.randn(*shape, dtype=DTYPE)
    theta = {"A": random(f,r), "B": random(r,1), "D": random(f,2),
             "sigma_raw": random(f,f), "k_raw": torch.tensor(0.3,dtype=DTYPE),
             "intercept": random(f), "b": random(g), "W": random(g,r),
             "C": random(g,shared), "V": random(g,local)}
    dim = n*r + shared + n*local
    phi = {"h": random(dim), "ell": random(dim), "U": random(dim,qrank)}
    geom = torch.tensor([[1.,.65,.12],[.65,1.,.4],[.12,.4,1.]],dtype=DTYPE)
    x = random(n,f) * 3
    y = torch.tensor([[0.,2.],[3.,1.],[1.,4.]],dtype=DTYPE)
    mask = torch.tensor([[1.,1.],[1.,0.],[1.,1.]],dtype=DTYPE)
    return x,y,mask,theta,phi,geom


def run_checks():
    torch.set_num_threads(1)
    x,y,mask,theta,phi,geom = fixture()
    p = unpack_theta(theta,geom)
    post = h_posterior(x,p["A"],p["B"],p["D"],p["sigma"],p["K"],p["intercept"])
    om,ov,oe = full_observed_oracle(x,p)
    oracle = {"mean_max_abs":float((om-post["mean"]).abs().max()),
              "covariance_max_abs":float((ov-post["covariance"]).abs().max()),
              "normalized_image_evidence_abs":float((oe-post["image_log_evidence"]).abs()),
              "posterior_min_eigenvalue":float(torch.linalg.eigvalsh(post["covariance"]).min()),
              "evidence_quadratic":float(post["evidence_quadratic"])}
    assert max(oracle[k] for k in ["mean_max_abs","covariance_max_abs","normalized_image_evidence_abs"]) < 1e-10
    cases = [(0.,0.),(2.2,0.),(-2.2,0.),(0.,1.),(3.,.03),(-3.,.03),(.3,4.),(-.2,.0001),(25.,.4),(-25.,.4)]
    rows=[]
    for m,v in cases:
        aa,bb = clipped_normal_moments(torch.tensor([m],dtype=DTYPE),torch.tensor([v],dtype=DTYPE),2.2)
        na,nb = numerical_integrals(m,v,2.2)
        rows.append({"mean":m,"variance":v,"elog_abs_error":abs(float(aa)-na),"exp_abs_error":abs(float(bb)-nb)})
    assert max(max(v["elog_abs_error"],v["exp_abs_error"]) for v in rows) < 1e-10

    for val in list(theta.values()) + list(phi.values()):
        val.requires_grad_(True)
    obj,parts = composite_objective(x,y,mask,theta,phi,geom)
    params = list(theta.values()) + list(phi.values())
    names = ["theta."+k for k in theta] + ["phi."+k for k in phi]
    # Check complete objective, plus individual material theta paths separately.
    targets={"complete_objective":obj,
             "image_evidence":parts["image_log_evidence_per_coordinate"],
             "native_mse":parts["native_mse"],
             "posterior_covariance_squared":parts["posterior"]["covariance"].square().sum()}
    all_results={}
    eps=1e-6
    for target_name in targets:
        # Rebuild after the preceding FD mutations; retained autograd graphs
        # cannot legally be reused after leaf version counters have changed.
        obj,parts=composite_objective(x,y,mask,theta,phi,geom)
        target={"complete_objective":obj,
                "image_evidence":parts["image_log_evidence_per_coordinate"],
                "native_mse":parts["native_mse"],
                "posterior_covariance_squared":parts["posterior"]["covariance"].square().sum()}[target_name]
        analytic=torch.autograd.grad(target,params,retain_graph=True,allow_unused=True)
        per_param=[]
        for name,param,grad in zip(names,params,analytic):
            if target_name != "complete_objective" and name.startswith("phi."):
                continue
            grad=torch.zeros_like(param) if grad is None else grad
            maxabs,maxscaled=0.,0.
            for idx in range(param.numel()):
                old=float(param.detach().flatten()[idx])
                values=[]
                for sign in [1.,-1.]:
                    with torch.no_grad():
                        param.flatten()[idx]=old+sign*eps
                        oo,pp=composite_objective(x,y,mask,theta,phi,geom)
                        value={"complete_objective":oo,"image_evidence":pp["image_log_evidence_per_coordinate"],
                               "native_mse":pp["native_mse"],
                               "posterior_covariance_squared":pp["posterior"]["covariance"].square().sum()}[target_name]
                        values.append(float(value))
                with torch.no_grad():
                    param.flatten()[idx]=old
                fd=(values[0]-values[1])/(2*eps)
                ad=float(grad.flatten()[idx])
                err=abs(fd-ad)
                maxabs=max(maxabs,err)
                maxscaled=max(maxscaled,err/(1+abs(fd)+abs(ad)))
            per_param.append({"parameter":name,"scalars":param.numel(),"max_abs_error":maxabs,
                              "max_scaled_error":maxscaled,"analytic_gradient_norm":float(grad.norm())})
        all_results[target_name]=per_param
        assert max(v["max_scaled_error"] for v in per_param) < 2e-7
    # A precise counterexample to discarding q's permitted cross-covariance.
    with torch.no_grad():
        design=parts["rate_design"]
        S=torch.diag(.05+torch.exp(2*phi["ell"]))+phi["U"]@phi["U"].T
        exact=torch.einsum("ij,jk,ik->i",design,S,design)
        dropped=design.square()@S.diagonal()
        qcheck={"analytic_vs_full_q_rate_variance_max_abs":float((exact-parts["q_rate_variance"]).abs().max()),
                "discarding_crosscov_changes_rate_variance_max_abs":float((exact-dropped).abs().max())}
        assert qcheck["analytic_vs_full_q_rate_variance_max_abs"]<1e-12
        # Independent dense q determinant/trace and observed-Gaussian posterior.
        dim=phi["h"].numel()
        prior_cov=torch.block_diag(ov,torch.eye(dim-om.numel(),dtype=DTYPE))
        delta=phi["h"]-torch.cat((om,torch.zeros(dim-om.numel(),dtype=DTYPE)))
        dense_kl=.5*(torch.trace(torch.linalg.solve(prior_cov,S))+
                     delta@torch.linalg.solve(prior_cov,delta)-dim+
                     torch.linalg.slogdet(prior_cov).logabsdet-torch.linalg.slogdet(S).logabsdet)
        qcheck["KL_vs_dense_oracle_abs"]=abs(float(dense_kl-parts["kl"]))
        # Direct numerical normal integrals for each full-oracle native marginal.
        mu_oracle=[]
        for i in range(y.shape[0]):
            row=[]
            for gene in range(y.shape[1]):
                w=p["W"][gene]
                t=float(p["b"][gene]+w@om[2*i:2*i+2])
                v=float(w@ov[2*i:2*i+2,2*i:2*i+2]@w+
                        p["C"][gene].square().sum()+p["V"][gene].square().sum())
                row.append(numerical_integrals(t,v,2.2)[1])
            mu_oracle.append(row)
        qcheck["native_mean_vs_full_oracle_numerical_integral_max_abs"]=float((query(x,theta,geom)-torch.tensor(mu_oracle,dtype=DTYPE)).abs().max())
        assert qcheck["KL_vs_dense_oracle_abs"]<1e-10
        assert qcheck["native_mean_vs_full_oracle_numerical_integral_max_abs"]<1e-10
        no_private=native_mean(post,p["b"],p["W"],torch.zeros_like(p["C"]),torch.zeros_like(p["V"]),3,2.2)
        private_difference=float((query(x,theta,geom)-no_private).abs().max())
        # A=0 gives an exactly H-independent native mean; all RNA-private terms retained.
        null_theta={k:v.detach().clone() for k,v in theta.items()}
        null_theta["A"].zero_()
        null_difference=float((query(x,null_theta,geom)-query(x+3,null_theta,geom)).abs().max())
        assert null_difference<1e-12
    result={"id":"d404_math_inverse","status":"TARGETED_MATH_CHECKS_PASS_OPEN_CONSTRUCTION",
            "seed":SEED,"runtime":{"torch":torch.__version__,"numpy":np.__version__,"dtype":"float64","device":"cpu","threads":1},
            "scope":{"n":3,"F":4,"r":2,"genes":2,"global_tissue":1,"image_private":2,"global_RNA_private":1,"local_RNA_private":1,"q_rank":2,"limit":2.2},
            "assumptions":["separable full SPD K tensor Sigma image residual covariance", "independent unit priors on global/local RNA-private variables", "Gaussian tissue prior I+(1 tensor B)(1 tensor B)'", "Poisson counts with clipped linear Gaussian log rate", "fixed synthetic H-only geometry; no physical window metadata inferred", "mask is ignorable and only observed count terms contribute", "free training-only q diagonal floor .05 plus exp(2ell), rank exactly two", "covariance floors sigma .1I and K .4I; all calculations CPU float64"],
            "oracle":oracle,"moments":rows,"quadrature":{"method":"256-point Gauss-Legendre split at clip kinks, z in [-12,12]","exp_tail_abs_bound":math.exp(2.2)*math.erfc(12/math.sqrt(2))},
            "finite_differences":{"step":eps,"definition":"abs(ad-fd)/(1+abs(ad)+abs(fd))","threshold":2e-7,"results":all_results},
            "cross_covariance":qcheck,"private_integration_changes_mean_max_abs":private_difference,
            "zero_A_change_under_changed_H":null_difference,
            "objective":{"value":float(obj.detach()),**{k:float(parts[k].detach()) for k in ["conditional_elbo_per_observed","kl","image_log_evidence_per_coordinate","native_mse","ridge"]},"eta":.17,"gamma":.08,"observed_count":5,"case_count":1},
            "limitations":["No optimizer, production wrappers, saved artifact reload, real data, geometry validation, or scientific benefit test executed.","Analytic Gaussian-q count ELBO is a variational bound, not exact marginal count likelihood.","Restricted Gaussian inverse may share its native mean map with a matched covariance-aware conditional factor.","Positive variance smooth derivatives checked at synthetic interior fixture only; no derivative at zero-variance clipping thresholds claimed.","No rank changes, latent draws, subsampling, causal interpretation, real improvement or resource qualification.","log-CDF formula reduces tail cancellation; no arbitrary float64 extreme-condition robustness guarantee."]}
    result["construction_execution_history"]=[{"attempt":1,"outcome":"CHECK_HARNESS_ERROR", "error":"RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation", "cause":"Reused retained graph after finite-difference parameter mutations incremented leaf version counters", "repair":"Recompute autograd graph independently before each derivative target; no model/rank/seed change"}, {"attempt":2,"outcome":"TARGETED_MATH_CHECKS_PASS"}, {"attempt":3,"outcome":"TARGETED_MATH_CHECKS_PASS", "extension":"Added independent dense KL and full-observed-Gaussian plus numerical-integral native mean comparisons; unchanged model, seed, ranks and derivative results"}]
    return result


if __name__ == "__main__":
    result=run_checks()
    out=Path(__file__).with_name("d404_math_inverse_result.json")
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    worst={k:max(v["max_scaled_error"] for v in rows) for k,rows in result["finite_differences"]["results"].items()}
    report=("# D404 restricted inverse mathematical core\n\n"
            "OPEN_CONSTRUCTION. Invented CPU float64 tensors only; seed 4042102. "
            "This closes checked algebra and derivative paths, with no real scientific or engineering release.\n\n"
            "The executable constructs the full correlated-H/shared-private posterior with an nr latent Cholesky, "
            "normalized determinant-lemma image evidence, private-integrated clipped-native mean, and a free "
            "training-only diagonal-plus-rank-two Gaussian count ELBO. Query has no RNA/q argument. "
            "No observation-space covariance is formed outside the independent tiny oracle.\n\n"
            f"Oracle maximum errors: {json.dumps(result['oracle'])}.\n\n"
            f"Central finite differences (step 1e-6), worst scaled errors: {json.dumps(worst)}. "
            "Every scalar theta/phi coordinate enters the complete objective check; individual image evidence, "
            "posterior covariance and native MSE paths are checked separately for every theta coordinate. "
            "Raw upper-triangle sigma coordinates are intentionally inactive because the covariance uses tril; "
            "their complete-objective ridge derivatives are still checked.\n\n"
            "Analytic Eclip and Eexpclip agree with independent deterministic normal integrals at zero variance, "
            "both clip thresholds, moderate tails, narrow/broad variance and saturated tails. "
            f"Quadrature tail bound: {result['quadrature']['exp_tail_abs_bound']:.3g}.\n\n"
            f"Permitted q cross-covariances: {json.dumps(result['cross_covariance'])}. "
            f"Integrating private variance changes this synthetic mean by {result['private_integration_changes_mean_max_abs']:.9g}; "
            f"A=0 gives exactly H-invariant means (difference {result['zero_A_change_under_changed_H']:.3g}).\n\n"
            "No fit is performed: finite optimizer adequacy, real descriptor/geometry instantiation, bounds/projection "
            "during training, reload, numerical conditioning at production scale and useful estimation advantage remain open. "
            "Analytic ELBO is not exact marginal count likelihood; latent coordinates are statistical, not causal. "
            "All parameter dimensions, numerical checks, objective values and limitations are in the adjacent JSON.\n")
    out.with_suffix(".md").write_text(report,encoding="utf-8")
    print(json.dumps({"status":result["status"],"worst_scaled_FD":worst,"oracle":result["oracle"]},indent=2))
