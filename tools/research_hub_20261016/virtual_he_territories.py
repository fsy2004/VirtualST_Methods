"""Exact local marginalization of independent H-defined territory directions.

Each origin inherits its territory's sign for its entire history and outgoing
path. Incoming requests from all territories/programs share destination capacity.
Only signs incident to one destination are enumerated, never the whole slide.
Work is exponential in local competing territories, not total territories.
"""
from itertools import product
import torch
from torch import Tensor
from tools.research_hub_20261016.virtual_he_transport import _path_bottleneck
from tools.research_hub_20261016.virtual_he_bursts import (
    burst_acceptance, capacity_matched_reference, fixed_drive_acceptance)


def laplace_acceptance(request: Tensor, territory: Tensor, sign: Tensor,
                       positive_probability: Tensor, capacity: Tensor, panels=128):
    """Return lower/upper bounds for expected accepted edges, in exact arithmetic.

    A positive mixture of exponentials is log-convex: midpoint log-tangents
    integrate below it; endpoint trapezoids integrate above it. Add an explicit
    exponential tail bound to the upper result. The lower prediction preserves
    capacity and nonnegative source refunds. Work O(panels*(edges+territories)).
    No division by a territory factor and no enumeration of joint signs.
    """
    ids, inverse = territory.unique(return_inverse=True)
    k = len(ids)
    demand = request.new_zeros(2*k).scatter_add(0, 2*inverse+sign, request).reshape(k,2)
    probability = torch.stack((1-positive_probability[ids],positive_probability[ids]),1)
    scale = capacity + demand.min(1).values.sum()
    if float(scale.detach()) == 0:
        # C=0 gives zero acceptance for every configuration.
        return request*0, request*0
    # A geometric mesh resolves fast early decay and the slow exponential tail.
    edge = torch.expm1(torch.linspace(0, torch.log(request.new_tensor(25.)),
                                     panels+1, device=request.device, dtype=request.dtype))
    width = edge[1:]-edge[:-1]; mid=(edge[1:]+edge[:-1])*.5
    def factors(u):
        # Sigmoid can saturate exactly at 0/1: log(0)'s infinite derivative
        # otherwise creates NaN when multiplied by the zero sigmoid derivative.
        positive = probability > 0
        log_probability = torch.where(positive, probability, torch.ones_like(probability)).log()
        log_probability = torch.where(positive, log_probability, -torch.inf)
        log_tilted = log_probability[None] - u[:,None,None]*demand[None]/scale
        log_factor = torch.logsumexp(log_tilted,-1)
        slope = (log_tilted.softmax(-1)*demand).sum(-1)/scale
        return log_factor, slope
    def excluding(values):
        zero = values.new_zeros((len(values),1))
        prefix = torch.cat((zero,values.cumsum(1)[:,:-1]),1)
        suffix = torch.cat((values.flip(1).cumsum(1).flip(1)[:,1:],zero),1)
        return prefix+suffix
    lm, sm = factors(mid)
    own = demand[inverse,sign]
    log_mid = -mid[:,None]*(capacity+own)/scale + excluding(lm)[:,inverse]
    slope = (capacity+own)[None]/scale + excluding(sm)[:,inverse]
    # Integrate the exponential tangent without subtracting close exponentials.
    lower_integral = (torch.exp(log_mid+slope*width[:,None]/2)
                      * (-torch.expm1(-slope*width[:,None]))/slope).sum(0)
    le,_ = factors(edge)
    log_end = -edge[:,None]*(capacity+own)/scale + excluding(le)[:,inverse]
    endpoint = log_end.exp()
    upper_integral = ((endpoint[:-1]+endpoint[1:])*width[:,None]/2).sum(0)
    min_other = demand.min(1).values.sum()-demand.min(1).values[inverse]
    tail_rate = (capacity+own+min_other)/scale
    upper_integral = upper_integral + endpoint[-1]/tail_rate
    multiplier = probability[inverse,sign]*request*capacity/scale
    return multiplier*lower_integral, multiplier*upper_integral


def marginal_acceptance(request: Tensor, territory: Tensor, sign: Tensor,
                        positive_probability: Tensor, capacity: Tensor) -> Tensor:
    """Expected accepted edge amounts for ONE destination.

    Edge requests include both sign alternatives; only the matching alternative
    is active in each configuration. Zero-valued geometric edges are retained
    so their one-sided interpolation derivatives participate.
    """
    ids, inverse = territory.unique(return_inverse=True)
    p = positive_probability[ids]
    expected = torch.zeros_like(request)
    for bits in product((0, 1), repeat=len(ids)):
        z = torch.tensor(bits, device=request.device)
        weight = torch.where(z.bool(), p, 1-p).prod()
        active = request * (sign == z[inverse])
        denominator = capacity + active.sum()
        acceptance = capacity / torch.where(denominator > 0, denominator,
                                             torch.ones_like(denominator))
        expected = expected + weight * active * acceptance
    return expected


def route_territory_mass(mobile: Tensor, territories: Tensor, probability: Tensor,
                         offsets_um: Tensor, polarity: Tensor, permeability: Tensor,
                         capacity_density: Tensor, tissue: Tensor,
                         pixel_size_um: float, *, method="exact", panels=128,
                         diagnostics=None, transit_survival=None, promoter=None,
                         kinetic_classes=1, capture_contrast=None, reference_kind=None,
                         pool_readout=False) -> dict[str, Tensor]:
    """Route sign-specific [2,P,H,W] mobile pools with exact source refunds.

    territories is a fixed H-derived integer HW partition, IDs 0..T-1, including
    background. probability[T] is H-only. No RNA-derived partition is admitted.
    Optional transit_survival applies after path feasibility and before shared
    capacity. Returned lost mass is expected molecular loss, never source refund.
    Memory O(PHW); local enumeration streams configurations. Geometry topology
    is piecewise constant, as in the global-sign transport control.
    """
    _, programs, height, width = mobile.shape
    n = height * width
    y, x = torch.meshgrid(torch.arange(height, device=mobile.device),
                          torch.arange(width, device=mobile.device), indexing='ij')
    x0, y0 = x.flatten()[None, None], y.flatten()[None, None]
    px, py = polarity.reshape(2, n)
    requests, destinations, origins, labels, signs, losses = [], [], [], [], [], []
    source = torch.arange(programs*n, device=mobile.device).reshape(programs, 1, n)
    for s, direction in enumerate((-1., 1.)):
        dx = direction * offsets_um[:, None] / pixel_size_um
        tx, ty = x0[:, 0] + dx*px, y0[:, 0] + dx*py
        left, top = tx.floor(), ty.floor()
        fx, fy = tx-left, ty-top
        cx = torch.stack((left, left+1, left, left+1), 1).long()
        cy = torch.stack((top, top, top+1, top+1), 1).long()
        weights = torch.stack(((1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy), 1)
        bottleneck, inside = _path_bottleneck(x0, y0, cx, cy, permeability, tissue)
        transmission = permeability.flatten()[bottleneck] * tissue.flatten()[bottleneck] * inside
        departing = mobile[s].reshape(programs, 1, n) * weights * transmission
        survival = 1. if transit_survival is None else transit_survival.reshape(programs,1,n)
        q = departing * survival
        loss = departing * (1-survival)
        # Topological exclusions have no live request or derivative.
        valid = inside & tissue.flatten()[bottleneck]
        requests.append(q[valid])
        losses.append(loss[valid])
        destinations.append((cy*width+cx)[valid])
        origins.append(source.expand_as(q)[valid])
        labels.append(territories.flatten()[None, None].expand_as(q)[valid])
        signs.append(torch.full_like(cx, s)[valid])
    q, dst, src, labels, signs = [torch.cat(v) for v in
                                 (requests, destinations, origins, labels, signs)]
    loss = torch.cat(losses)
    sign_probability = torch.where(signs.bool(), probability[labels], 1-probability[labels])
    lost = torch.zeros_like(mobile[0]).flatten().scatter_add(0,src,loss*sign_probability).reshape_as(mobile[0])
    order = dst.argsort()
    q, dst, src, labels, signs = [v[order] for v in (q, dst, src, labels, signs)]
    _, sizes = dst.unique_consecutive(return_counts=True)
    accepted, errors, start = [], [], 0
    if capture_contrast is not None:
        mean_edges, mean_errors, burst_errors = [], [], []
    if pool_readout:
        fixed_accepted=[]
    for size in sizes.tolist():
        stop = start + size
        args = (q[start:stop],labels[start:stop],signs[start:stop],probability,
                capacity_density.flatten()[dst[start]]*pixel_size_um**2)
        if promoter is not None:
            # src packs birth phase, program, kinetic class and pixel in this order.
            group_index = src[start:stop] // (n*kinetic_classes)
            n_programs = promoter.multiplier.shape[2]
            lower,upper = burst_acceptance(q[start:stop],labels[start:stop],signs[start:stop],
                    group_index // n_programs,group_index % n_programs,probability,args[-1],
                    promoter,panels)
            accepted.append(lower)
            errors.append((upper-lower).sum())
            if pool_readout or capture_contrast is not None:
                if pool_readout or reference_kind!="matched_capacity":
                    mean_low,mean_high = fixed_drive_acceptance(*args,panels)
                if pool_readout:
                    fixed_accepted.append(mean_low)
            if capture_contrast is not None:
                if reference_kind == "matched_capacity":
                    def mean_rule(cap):
                        return fixed_drive_acceptance(*args[:-1],cap,panels)
                    mean_low,mean_high = capacity_matched_reference(*args,(lower,upper),mean_rule)
                mean_edges.append(mean_low)
                mean_errors.append(mean_high-mean_low)
                burst_errors.append(upper-lower)
        elif method == "exact":
            accepted.append(marginal_acceptance(*args))
        elif method == "laplace":
            lower,upper = laplace_acceptance(*args,panels=panels)
            accepted.append(lower); errors.append((upper-lower).sum())
        else:
            raise ValueError("method must be exact or laplace")
        start = stop
    a = torch.cat(accepted) if accepted else q
    if diagnostics is not None:
        diagnostics['accepted_mass_error_bound'] = torch.stack(errors).sum() if errors else mobile.new_zeros(())
        if capture_contrast is not None:
            channels = promoter.multiplier.shape[2]*kinetic_classes
            def joined(parts):
                return torch.cat(parts) if parts else q
            diagnostics["capture_contrast_programs"] = capture_contrast.project(src%n,dst,
                (src//n)%channels,channels,a-joined(mean_edges),joined(burst_errors),joined(mean_errors))
    p = probability[territories][None]
    mean_mobile = (1-p)*mobile[0] + p*mobile[1]
    retained = mean_mobile.flatten().scatter_add(0, src, -a).reshape_as(mean_mobile) - lost
    target = torch.div(src, n, rounding_mode='floor')*n + dst
    deposited = torch.zeros_like(mean_mobile).flatten().scatter_add(0, target, a).reshape_as(mean_mobile)
    if pool_readout:
        if promoter is None:
            fixed_mobile,fixed_deposit=retained,deposited
        else:
            accepted_mean=torch.cat(fixed_accepted) if fixed_accepted else q
            fixed_mobile=mean_mobile.flatten().scatter_add(0,src,-accepted_mean).reshape_as(mean_mobile)-lost
            fixed_deposit=torch.zeros_like(mean_mobile).flatten().scatter_add(0,target,accepted_mean).reshape_as(mean_mobile)
        diagnostics["surviving_mobile_fields"]=torch.stack((fixed_mobile,fixed_deposit,retained,deposited))
    return dict(field=retained+deposited, retained=retained, deposited=deposited, lost=lost)
