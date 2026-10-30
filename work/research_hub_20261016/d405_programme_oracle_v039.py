"""Independent finite algebra oracle. Invented constants only; no scientific fit.

Settles binary/spin recoding, profiled Gamma gradients and sequential source
updates before a programme learner is written. Enumeration is the oracle for
chain messages, not the proposed production inference operation.
"""
import hashlib
import itertools
import json
from pathlib import Path
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
ROOT = Path(__file__).resolve().parent


def chain_A(u, edges):
    states = torch.tensor([0., 1.])
    msg = u[0] * states
    for p in range(1, len(u)):
        msg = u[p]*states + torch.logsumexp(
            msg[:, None] + edges[p-1]*states[:, None]*states[None, :], dim=0)
    return torch.logsumexp(msg, dim=0)


def enumerated(u, edges):
    z = torch.tensor(list(itertools.product([0., 1.], repeat=len(u))))
    logw = z@u + (z[:, :-1]*z[:, 1:])@edges
    return z, logw.softmax(0), torch.logsumexp(logw, 0)


def gamma_kl(a, d, r):
    return (a*torch.log(d)-torch.lgamma(a)-r*torch.log(r)+torch.lgamma(r)
            +(a-r)*(torch.digamma(a)-torch.log(d))+(r-d)*a/d)


def profile(y, B, elog, r, alpha, beta):
    t, ell = alpha/beta, torch.digamma(alpha)-torch.log(beta)
    return (y*(ell+elog)-torch.lgamma(y+1)+r*torch.log(r)-torch.lgamma(r)
            +torch.lgamma(r+y)-(r+y)*torch.log(r+t*B)).sum()


def augmented(y, B, elog, r, alpha, beta, a, d):
    t, ell = alpha/beta, torch.digamma(alpha)-torch.log(beta)
    x, lx = a/d, torch.digamma(a)-torch.log(d)
    return (y*(ell+lx+elog)-t*x*B-torch.lgamma(y+1)-gamma_kl(a,d,r)).sum()


def run():
    checks = []

    def close(name, a, b, tol=1e-10):
        error = float((torch.as_tensor(a)-torch.as_tensor(b)).abs().max())
        checks.append(dict(name=name, max_error=error, tolerance=tol, passed=error <= tol))

    u = torch.tensor([.2, -.4, .7, -.1], requires_grad=True)
    edge = torch.tensor([.3, -.8, .6], requires_grad=True)
    z, prob, Ae = enumerated(u, edge)
    A = chain_A(u, edge)
    close('chain_partition_vs_full_enumeration', A, Ae)
    node, pair = torch.autograd.grad(A, (u, edge), create_graph=True)
    close('node_moments_vs_enumeration', node, prob@z)
    close('edge_moments_vs_enumeration', pair, prob@(z[:, :-1]*z[:, 1:]))
    W = torch.tensor([[.1, -.2, .4, -.3], [-.3, .6, .2, .1]])
    b = torch.tensor([.5, 1.])
    rates = torch.exp(b[None, :]+z@W.T)
    means = torch.stack([torch.exp(b[g]+chain_A(u+W[g],edge)-A) for g in range(2)])
    close('tilted_native_mean_vs_enumeration', means, prob@rates)
    close('tilted_second_moment_vs_enumeration', torch.stack([
        torch.exp(2*b[g]+chain_A(u+2*W[g],edge)-A) for g in range(2)]), prob@(rates**2))

    # Nonzero spin fields as well as edges must transform under X=2Z-1.
    h, J = torch.tensor([.2,-.3,.1,.4]), torch.tensor([.5,-.2,.3])
    binary_u = 2*h
    binary_u[:-1] -= 2*J
    binary_u[1:] -= 2*J
    offset = -h.sum()+J.sum()
    x = 2*z-1
    spin_logw = x@h+(x[:,:-1]*x[:,1:])@J
    close('spin_binary_partition_with_offset', torch.logsumexp(spin_logw,0),
          chain_A(binary_u,4*J)+offset)

    y = torch.tensor([0., 2., 7.])
    B = torch.tensor([1.3, 2.1, 4.2], requires_grad=True)
    elog = torch.tensor([-.2, .3, 1.1], requires_grad=True)
    r = torch.tensor([.8, 1.7, 3.1], requires_grad=True)
    alpha, beta, k = torch.tensor(4.3), torch.tensor(3.7), torch.tensor(2.2)
    a, d = r+y, r+(alpha/beta)*B
    P = profile(y,B,elog,r,alpha,beta)
    Q = augmented(y,B,elog,r,alpha,beta,a,d)
    close('profile_equals_augmented_optimum', P, Q)
    pg = torch.autograd.grad(P,(B,elog,r),retain_graph=True)
    qg = torch.autograd.grad(Q,(B,elog,r),retain_graph=True)
    for name, left, right in zip(('B','expected_log_rate','dispersion'),pg,qg):
        close('profile_gradient_'+name+'_vs_augmented',left,right)
    close('profile_B_envelope',pg[0],-(alpha/beta)*(r+y)/(r+(alpha/beta)*B))
    eps = 1e-5
    fd = []
    for g in range(3):
        step = torch.zeros(3); step[g] = eps
        fd.append((profile(y,B,elog,r+step,alpha,beta)-profile(y,B,elog,r-step,alpha,beta))/(2*eps))
    close('dispersion_all_terms_vs_central_difference',pg[2],torch.stack(fd),1e-8)
    initial = Q-gamma_kl(alpha,beta,k)
    new_alpha, new_beta = k+y.sum(), k+((a/d)*B).sum()
    intermediate = augmented(y,B,elog,r,new_alpha,new_beta,a,d)-gamma_kl(new_alpha,new_beta,k)
    final = profile(y,B,elog,r,new_alpha,new_beta)-gamma_kl(new_alpha,new_beta,k)
    checks.append(dict(name='sequential_global_update_then_local_reprofile_nondecrease',
                       initial=float(initial.detach()),intermediate=float(intermediate.detach()),
                       final=float(final.detach()),passed=bool(intermediate>=initial-1e-10 and final>=intermediate-1e-10)))

    # A source/H confounding counterexample, not a fitted empirical finding.
    # H==source: T_s*lambda(H) is invariant under lambda'=c_s*lambda,T'=T/c_s.
    t, lam, c = torch.tensor([.7,1.6]),torch.tensor([2.,5.]),torch.tensor([3.,.4])
    close('confounded_conditional_count_law_invariant',t*lam,(t/c)*(c*lam))
    changed_newsource_mean = float(((c*lam)-lam).abs().max())
    checks.append(dict(name='conditional_law_does_not_identify_population_native_mean',
                       native_mean_disagreement=changed_newsource_mean,passed=changed_newsource_mean>0,
                       limitation='Transformed fixed realized T need not obey same mean-one Gamma population prior. Counterexample concerns conditional fit; it does not refute identification under a correct replicated population law.'))
    result = dict(schema='d405.programme_oracle.v1',scope='Invented finite algebra only; no fit/data/scientific gain',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  checks=checks,passed=all(c['passed'] for c in checks))
    (ROOT/'d405_programme_oracle_v039_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    run()
