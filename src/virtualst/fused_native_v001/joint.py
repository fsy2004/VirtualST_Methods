"""Analytic further-Jensen ELBO bound for normalized native Poisson-lognormal law.

Implements the root theory packet a4ca2364; not an exact marginal likelihood.
KL occurs ONCE per case. No Monte Carlo is used in the training bound.
"""
import math

import torch
from torch import nn


class DiagonalPosterior(nn.Module):
    """Small free TRAINING-case q; bounded parameters, never part of deployment."""
    def __init__(self, latent_dim, *, logsd_min=-3., logsd_max=1., location_cap=5.,
                 dtype=torch.float64, device='cpu'):
        super().__init__()
        if (type(latent_dim) is not int or latent_dim < 1
                or not all(math.isfinite(v) for v in (logsd_min, logsd_max, location_cap))
                or not logsd_min < 0 < logsd_max or location_cap <= 0):
            raise ValueError('Finite posterior bounds containing the prior are required')
        self.logsd_min, self.logsd_max, self.location_cap = float(logsd_min), float(logsd_max), float(location_cap)
        p = -logsd_min/(logsd_max-logsd_min)
        self.raw_location = nn.Parameter(torch.zeros(latent_dim, dtype=dtype, device=device))
        self.raw_logsd = nn.Parameter(torch.full((latent_dim,), math.log(p/(1-p)), dtype=dtype, device=device))

    @property
    def location(self):
        return self.location_cap*torch.tanh(self.raw_location)

    @property
    def logsd(self):
        return self.logsd_min+(self.logsd_max-self.logsd_min)*torch.sigmoid(self.raw_logsd)

    def parameters_values(self):
        return self.location, torch.exp(self.logsd)


def gaussian_kl(location, logsd):
    if (not isinstance(location, torch.Tensor) or not isinstance(logsd, torch.Tensor)
            or location.ndim != 1 or logsd.shape != location.shape or location.numel() < 1
            or location.dtype != logsd.dtype or location.device != logsd.device
            or not location.is_floating_point() or not bool(torch.isfinite(location).all())
            or not bool(torch.isfinite(logsd).all())):
        raise ValueError('Finite aligned diagonal Gaussian parameters required')
    value = .5*(location.square()+torch.expm1(2*logsd)-2*logsd).sum()
    if not bool(torch.isfinite(value)):
        raise ValueError('Nonfinite Gaussian KL; whole proposed optimizer state must reject')
    return value


def _fields(case, m, L):
    if (not isinstance(m, torch.Tensor) or not isinstance(L, torch.Tensor)
            or m.ndim != 2 or L.ndim != 3 or L.shape[:2] != m.shape or L.shape[2] < 1
            or m.shape[0] != case.features.shape[0] or m.dtype != L.dtype or m.device != L.device
            or m.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(m).all())
            or not bool((m > 0).all()) or not bool(torch.isfinite(L).all())):
        raise ValueError('Aligned positive finite atomic means/loadings required')


def expected_intensity(m, L, location, logsd):
    """Analytic q intensity moment; at q=prior exactly m in this expression."""
    if m.ndim != 2 or L.shape[:2] != m.shape or location.shape != (L.shape[-1],) or logsd.shape != location.shape:
        raise ValueError('Moment dimensions differ')
    exponent = (L*location).sum(-1)+.5*(L.square()*torch.expm1(2*logsd)).sum(-1)
    log_value = torch.log(m)+exponent
    maximum = math.log(torch.finfo(m.dtype).max)-2.
    if not bool(torch.isfinite(log_value).all()) or bool((log_value >= maximum).any()):
        raise ValueError('Exponential moment exceeds declared numerical domain; no clipping')
    value = m*torch.exp(exponent)
    if not bool(torch.isfinite(value).all()):
        raise ValueError('Nonfinite exponential moment')
    return value


def jensen_elbo_bound(case, m, L, location, logsd, *, gene_chunk=32):
    """SUM observed further-Jensen bound minus ONE case KL; masks before Y math.

    Positive COO edges are summed in log space per support and gene chunk.
    Repeated COO edges represent W coefficients, not repeated observations.
    """
    _fields(case, m, L)
    if type(gene_chunk) is not int or gene_chunk < 1:
        raise ValueError('Positive gene chunk required')
    if getattr(case, 'derived_observation', False):
        raise ValueError('Derived/duplicate count aggregations are not independent likelihood factors')
    if case.targets is None or case.observed is None or tuple(case.targets.shape) != (case.n_supports, m.shape[1]):
        raise ValueError('Training observations aligned with the fixed mean panel required')
    if location.shape != (L.shape[-1],) or location.dtype != m.dtype or location.device != m.device:
        raise ValueError('Posterior and field dtype/device/dimension must agree')
    kl = gaussian_kl(location, logsd)
    target, observed = case.targets.to(device=m.device, dtype=m.dtype), case.observed.to(m.device)
    if (not bool(torch.isfinite(target[observed]).all()) or bool((target[observed] < 0).any())
            or not bool(torch.equal(target[observed], target[observed].round()))):
        raise ValueError('Observed Poisson counts must be finite nonnegative integers')
    if not bool(observed.any()):
        return -kl+m[0, 0]*0.+L[0, 0, 0]*0.  # No exponential work or zero denominator.
    row = case.row.to(m.device); col = case.col.to(m.device)
    weight = case.weight.to(device=m.device, dtype=m.dtype)
    s2 = torch.exp(2*logsd)
    if not bool(torch.isfinite(s2).all()):
        raise ValueError('Nonfinite posterior variance')
    value = m[0, 0]*0.+L[0, 0, 0]*0.  # Avoid an overflowing sum in a zero derivative.
    maximum = math.log(torch.finfo(m.dtype).max)-2.
    for i in range(case.n_supports):
        positive = (row == i) & (weight > 0)
        if not bool(positive.any()):
            raise ValueError('Empty native support')
        atoms = col[positive]
        log_w = torch.log(weight[positive])[:, None]
        for start in range(0, m.shape[1], gene_chunk):
            stop = min(m.shape[1], start+gene_chunk)
            genes = torch.nonzero(observed[i, start:stop], as_tuple=False).flatten()+start
            if not genes.numel():
                continue
            means = m.index_select(0, atoms).index_select(1, genes)
            loadings = L.index_select(0, atoms).index_select(1, genes)
            v = torch.log(means)+(loadings*location).sum(-1)-.5*loadings.square().sum(-1)
            geometric = torch.logsumexp(log_w+v, dim=0)
            log_rate = torch.logsumexp(log_w+v+.5*(loadings.square()*s2).sum(-1), dim=0)
            if (not bool(torch.isfinite(geometric).all()) or not bool(torch.isfinite(log_rate).all())
                    or bool((log_rate >= maximum).any())):
                raise ValueError('Nonfinite/overflowing bound rate; reject whole proposed state, no exponent clipping')
            rate = torch.exp(log_rate)
            if bool((rate <= 0).any()):
                raise ValueError('Underflowing positive native rate; no numerical clipping')
            y = target[i].index_select(0, genes)
            value = value+(y*geometric-rate-torch.lgamma(y+1.)).sum()
    result = value-kl
    if not bool(torch.isfinite(result)):
        raise ValueError('Nonfinite Jensen bound')
    return result


def prior_covariance(case, m, L, *, max_entries=65536):
    """Tiny diagnostic covariance; low-rank LOG factor is not rank-q count law."""
    _fields(case, m, L)
    J, G = m.shape; N = case.n_supports
    if type(max_entries) is not int or max_entries < 1 or max((J*G)**2, (N*G)**2) > max_entries:
        raise ValueError('Dense covariance is bounded to tiny diagnostic examples')
    flat_m, flat_L = m.reshape(-1), L.reshape(J*G, -1)
    argument = flat_L@flat_L.T
    if bool((argument >= math.log(torch.finfo(m.dtype).max)-2.).any()):
        raise ValueError('Covariance exponential outside numerical domain')
    atomic = flat_m[:, None]*flat_m[None, :]*torch.expm1(argument)
    W = m.new_zeros((N, J))
    W.index_put_((case.row.to(m.device), case.col.to(m.device)), case.weight.to(m), accumulate=True)
    transform = torch.kron(W, torch.eye(G, device=m.device, dtype=m.dtype))
    mean = case.aggregate(m).reshape(-1)
    covariance = transform@atomic@transform.T+torch.diag(mean)
    if not bool(torch.isfinite(covariance).all()):
        raise ValueError('Nonfinite prior count covariance')
    return covariance
