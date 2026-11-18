"""H-conditioned promoter switching and expected allocation under shared capacity."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class PromoterLaw:
    initial: Tensor       # [domain, state] at the first phase midpoint
    transitions: Tensor   # [phase-1, domain, previous state, next state]
    on_probability: Tensor  # [phase, domain]
    multiplier: Tensor    # [phase, domain, program, state], mean one
    sharing: Tensor       # [domain], probability of a common chain
    mode: str
    units: int = 1        # independent, equally weighted effective production units per domain


def promoter_law(equilibrium_logits, turnover, duration, initial_on, amplitude, sharing, mode, units=1):
    """Piecewise constant activation/deactivation rates, sampled at phase midpoints.

    The sum of switching rates is turnover. Their ratio fixes the local equilibrium.
    A phase's production is held at its sampled state for that entire interval.
    """
    phases, domains = equilibrium_logits.shape
    equilibrium = equilibrium_logits.sigmoid()
    stationary = torch.stack((1-equilibrium,equilibrium),-1)
    change = -torch.expm1(-turnover * (duration / (2*phases)))
    identity = torch.eye(2,device=turnover.device,dtype=turnover.dtype)
    half = (1-change[...,None,None])*identity + change[...,None,None]*stationary[...,None,:]
    start = torch.stack((1-initial_on,initial_on),-1)
    initial = (start.unsqueeze(-2) @ half[0]).squeeze(-2)
    transitions = half[:-1] @ half[1:]
    probabilities = [initial]
    for transition in transitions:
        probabilities.append((probabilities[-1].unsqueeze(-2) @ transition).squeeze(-2))
    on = torch.stack(probabilities)[...,1]
    high = 1 + amplitude
    levels = torch.stack((torch.ones_like(high),high),-1)
    multiplier = levels / (1 + on[:,:,None] * amplitude)[...,None]
    if mode == "matched_mean":
        multiplier = torch.ones_like(multiplier)
    return PromoterLaw(initial,transitions,on,multiplier,sharing,mode,units)


class HistologyPromoters(nn.Module):
    def __init__(self, channels, programs):
        super().__init__()
        self.context = nn.Conv2d(channels,3,1)
        self.signal_sensitivity = nn.Parameter(torch.ones(()))
        self.log_amplitude = nn.Parameter(torch.zeros(programs))

    def forward(self, features, tissue, domains, count, gain, duration, mode, units):
        """Use the fixed registered domain of origin for its entire inferred path."""
        def pool(values):
            rows = values.reshape(-1,domains.numel()) * tissue.flatten()
            index = domains.flatten().expand_as(rows)
            total = rows.new_zeros(len(rows),count).scatter_add(1,index,rows)
            area = tissue.new_zeros(count).scatter_add(0,domains.flatten(),tissue.flatten())
            return total / torch.where(area>0,area,torch.ones_like(area))

        basal, log_turnover, coupling = pool(self.context(features)[0])
        # The image-derived transcription gain is already in log-fold units here.
        activity = pool(gain.log().mean(1))
        equilibrium = basal + self.signal_sensitivity * activity
        turnover = F.softplus(log_turnover).expand_as(equilibrium)
        return promoter_law(equilibrium,turnover,duration,basal.sigmoid(),
                            F.softplus(self.log_amplitude),coupling.sigmoid(),mode,units)


def _other_product(values, axis):
    """Exclusive products, including exact zero factors."""
    values = values.movedim(axis,-1)
    one = torch.ones_like(values[...,:1])
    left = torch.cat((one,values.cumprod(-1)[...,:-1]),-1)
    right = torch.cat((values.flip((-1,)).cumprod(-1).flip((-1,))[...,1:],one),-1)
    return (left * right).movedim(-1,axis)


def _local_factors(emission, initial, transitions, emission_change=None):
    """Unnormalized forward/backward messages, vectorized over nodes, signs and groups."""
    # emission [quadrature,domain,sign,group,phase,state]
    forward = [emission[...,0,:] * initial[None,:,None,None,:]]
    for phase, transition in enumerate(transitions, start=1):
        advanced = (forward[-1].unsqueeze(-1)*transition[None,:,None,None]).sum(-2)
        forward.append(advanced * emission[...,phase,:])
    backward = torch.ones_like(forward[-1])
    marked = [forward[-1]]
    if emission_change is not None:
        # E[exp(-uD/M)-1 | state] preserves the per-unit deficit when M
        # is large enough for exp(-uD/M) to round to one.
        deficit = emission_change[...,-1,:]
    for phase in range(len(forward)-2,-1,-1):
        weighted = emission[...,phase+1,:] * backward
        backward = (transitions[phase][None,:,None,None] * weighted.unsqueeze(-2)).sum(-1)
        marked.append(forward[phase] * backward)
        if emission_change is not None:
            next_deficit=(transitions[phase][None,:,None,None]*deficit.unsqueeze(-2)).sum(-1)
            deficit = emission_change[...,phase,:] + emission[...,phase,:]*next_deficit
    partition_change = ((deficit*initial[None,:,None,None,:]).sum(-1)
                        if emission_change is not None else None)
    return forward[-1].sum(-1), torch.stack(marked[::-1],-2), partition_change


def _quadrature(low_request, high_request, local, sign, count, capacity, panels):
    index = 2*local+sign
    low = capacity.new_zeros(2*count).scatter_add(0,index,low_request)
    high = capacity.new_zeros(2*count).scatter_add(0,index,high_request)
    slow = capacity+low.reshape(-1,2).amin(-1).sum()
    fast = capacity+high.reshape(-1,2).amax(-1).sum()
    grid = torch.linspace(0,1,panels+1,device=capacity.device,dtype=capacity.dtype)
    mesh = torch.expm1(grid * torch.log1p(24*fast/slow)) / fast
    width = mesh.diff()
    mid = (mesh[1:]+mesh[:-1])/2
    delta = width * (math.sqrt(3/5)/2)
    return torch.cat((mid-delta,mid,mid+delta,mesh)),width,slow


def _integrate(values,width,slow):
    panels = len(width)
    left,center,right,end = values.split((panels,panels,panels,panels+1))
    lower = ((5*left+8*center+5*right)*width[:,None]/18).sum(0)
    upper = ((end[:-1]+4*center+end[1:])*width[:,None]/6).sum(0)+end[-1]/slow
    return lower,upper


def fixed_drive_acceptance(request,domain,sign,orientation,capacity,panels):
    if capacity.detach().item()==0:
        return request*0,request*0
    ids,local=domain.unique(return_inverse=True)
    nodes,width,slow=_quadrature(request,request,local,sign,len(ids),capacity,panels)
    demand=request.new_zeros(2*len(ids)).index_add(0,2*local+sign,request).reshape(-1,2)
    weights=torch.stack((1-orientation[ids],orientation[ids]),-1)
    factors=weights[None]*torch.exp(-nodes[:,None,None]*demand[None])
    integrand=(capacity*request)[None]*torch.exp(-capacity*nodes[:,None])
    integrand=integrand*factors[:,local,sign]*_other_product(factors.sum(-1),-1)[:,local]
    return _integrate(integrand,width,slow)


def burst_acceptance(request, domain, sign, phase_index, program, orientation, capacity,
                     law, panels):
    """Lower and upper expected edge amounts for one destination.

    Integrate the Laplace transform of reciprocal capacity plus demand.
    Hidden switching paths and orientation are marginalized within the integral.
    Three-point Gauss under-integrates a positive sum of exponentials
    (sixth derivative nonnegative). Simpson panels and a tail bound enclose it.
    """
    if law.mode == "matched_mean":
        return fixed_drive_acceptance(request,domain,sign,orientation,capacity,panels)
    if capacity.detach().item() == 0:
        return request*0, request*0
    ids, local = domain.unique(return_inverse=True)
    phases, _, programs, _ = law.multiplier.shape
    levels = law.multiplier[phase_index,domain,program]
    initial, transitions = law.initial[ids],law.transitions[:,ids]
    sign_prob = torch.stack((1-orientation[ids],orientation[ids]),-1)
    # Scale the quadrature grid to cover both fast and slow possible decays.
    nodes,width,slow = _quadrature(request*levels.amin(-1),request*levels.amax(-1),
                                  local,sign,len(ids),capacity,panels)

    def domain_terms(common):
        groups = 1 if common else programs
        group = torch.zeros_like(program) if common else program
        index = ((2*local+sign)*groups+group)*phases+phase_index
        table = request.new_zeros(len(ids)*2*groups*phases,2).index_add(
            0,index,request[:,None]*levels).reshape(len(ids),2,groups,phases,2)
        exponent = -nodes[:,None,None,None,None,None]*table[None]/law.units
        partition, marked, change = _local_factors(exponent.exp(),initial,transitions,
                                           exponent.expm1() if law.units>1 else None)
        complete = partition.prod(-1)
        other_group = _other_product(partition,-1)
        own = (marked[:,local,sign,group,phase_index,:]*levels[None]).sum(-1)
        # Each of M independent units supplies 1/M of the tissue demand. In
        # the numerator designate one marked unit. The M equal choices cancel
        # its 1/M prefactor and the other M-1 units retain their partition.
        if law.units > 1:
            near_one = complete > .5
            log_complete = torch.log1p(torch.where(near_one[...,None],change,0.)).sum(-1)
            small = torch.where(near_one,0.,complete)
            def repeated(n):
                return torch.where(near_one,(n*log_complete).exp(),small.pow(n))
            partners = repeated(law.units-1)[:,local,sign]
            complete = repeated(law.units)
        else:
            partners = 1.
        return ((complete*sign_prob[None]).sum(-1),
                own*other_group[:,local,sign,group]*partners*sign_prob[local,sign])

    if law.mode == "mixture":
        independent, indiv_mark = domain_terms(False)
        shared, common_mark = domain_terms(True)
        prob = law.sharing[ids]
        factor = torch.lerp(independent,shared,prob)
        marked = torch.lerp(indiv_mark,common_mark,prob[local])
    else:
        factor,marked = domain_terms(law.mode != "independent")
    values = ((capacity*request)[None] * torch.exp(-capacity*nodes[:,None])
              * marked * _other_product(factor,-1)[:,local])
    return _integrate(values,width,slow)


@torch.no_grad()
def capacity_matched_reference(request, domain, sign, orientation, capacity,
                               candidate_interval, mean_edges, refinements=20):
    """Enclose deterministic-drive edges with capacity matching candidate total.

    mean_edges(c) returns certified lower/upper mean-drive edge amounts. Each
    edge is monotone in capacity. Jensen conditional on orientation puts a
    matching scalar in [0,C]. Bounds are for the exact discrete law in exact
    arithmetic. This post-prediction diagnostic uses no observed target RNA.
    """
    target_low, target_high = (x.sum() for x in candidate_interval)
    zero = torch.zeros_like(capacity)
    if capacity.item() == 0:
        return torch.zeros_like(request),torch.zeros_like(request)
    local_prob = orientation[domain]
    if bool(((local_prob==0)|(local_prob==1)).all()):
        active = request * torch.where(sign.bool(),local_prob,1-local_prob)
        demand = active.sum()
        if demand.item() == 0:
            return active,active
        reference_limit = capacity*demand/(capacity+demand)
        return (active*(target_low/demand),
                active*(torch.minimum(target_high,reference_limit)/demand))
    # Two one-sided searches keep numerical uncertainty in the candidate total
    # and in the directional reference integral. No derivative of a fitted
    # capacity or exact convergence of the search is assumed.
    a,b = zero,capacity
    c,d = zero,capacity
    for _ in range(refinements):
        mid=(a+b)/2
        _,upper=mean_edges(mid)
        a,b = (mid,b) if upper.sum()<target_low else (a,mid)
        mid=(c+d)/2
        lower,_=mean_edges(mid)
        c,d = (c,mid) if lower.sum()>target_high else (mid,d)
    lo = mean_edges(a)[0] if a.item()>0 else torch.zeros_like(request)
    hi = mean_edges(d)[1] if d.item()>0 else torch.zeros_like(request)
    return lo,hi
