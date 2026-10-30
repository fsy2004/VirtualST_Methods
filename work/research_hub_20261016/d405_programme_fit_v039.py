"""Finite profiled variational learner. UNEXECUTED on scientific data.

No entry-point, loaders, extraction, installs or remote operations. Partition
and H/TrainingField types are the existing canonical full-H interfaces.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from work.research_hub_20261016.d405_joint_teacher_fit import (
    PartitionContract, training_signature, field_identity,
)
from work.research_hub_20261016.d405_programme_model_v039 import (
    ProgrammeConfig, ProgrammePredictor, LocalDispersion, FeatureScaler,
    chain_log_partition, chain_moments, tilted_mean, prediction_state,
)


@dataclass(frozen=True)
class ProgrammeFitSpec:
    seed: int = 405
    outer_steps: int = 10
    q_sweeps: int = 1
    model_steps: int = 1
    backtracks: int = 12
    initial_step: float = .01
    alpha: float = .1
    ridge: float = 1e-6
    dispersion_initial: float = 3.
    initialization_scale: float = .02
    initialization_floor: float = 1e-6

    def validate(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError('saved nonnegative finite seed required')
        for key in ('outer_steps', 'q_sweeps', 'model_steps', 'backtracks'):
            if type(getattr(self, key)) is not int or not 1 <= getattr(self, key) <= 10000:
                raise ValueError('positive bounded finite work counts required')
        if self.backtracks > 32:
            raise ValueError('maximum 32 line-search trials')
        for key in ('initial_step', 'dispersion_initial', 'initialization_scale', 'initialization_floor'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError('positive finite optimization constants required')
        for key in ('alpha', 'ridge'):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError('nonnegative finite objective weights required')


class VariationalState(nn.Module):
    """Fitting-private free chain potentials plus one Gamma per SOURCE."""
    def __init__(self, predictor, fields, sources):
        super().__init__()
        self.nodes, self.edges = nn.ParameterList(), nn.ParameterList()
        with torch.no_grad():
            for t in fields:
                u, v = predictor.prior(t.h)
                self.nodes.append(nn.Parameter(u.detach().clone()))
                self.edges.append(nn.Parameter(v.detach().clone()))
        self.sources = tuple(sources)
        k = predictor.config.source_shape
        self.register_buffer('a', torch.full((len(sources),), k, dtype=torch.float64))
        self.register_buffer('d', torch.full((len(sources),), k, dtype=torch.float64))

    @torch.no_grad()
    def project_(self, bound):
        for p in self.parameters():
            p.clamp_(-bound, bound)


def gamma_kl(a, d, shape):
    """KL Gamma(a,d) || Gamma(shape,shape), shape/rate convention."""
    r = torch.as_tensor(shape, dtype=a.dtype, device=a.device)
    return (a*torch.log(d)-torch.lgamma(a)-r*torch.log(r)+torch.lgamma(r)
            +(a-r)*(torch.digamma(a)-torch.log(d))+(r-d)*a/d)


def local_profile(y, B, expected_log_rate, r, a, d):
    """Exact optimized qxi ELBO contribution including factorial and local KL.

    Input contains OBSERVED entries only; absent sentinels never enter maths.
    All explicit r terms remain differentiable. This is not NB plug-in scoring.
    """
    t, ell = a/d, torch.digamma(a)-torch.log(d)
    return (y*(ell+expected_log_rate)-torch.lgamma(y+1)+r*torch.log(r)
            -torch.lgamma(r)+torch.lgamma(r+y)-(r+y)*torch.log(r+t*B))


def source_entries(fields):
    sources = sorted({t.source_id for t in fields})
    return sources, {s: sum(int(t.observed.sum()) for t in fields if t.source_id == s) for s in sources}


def full_objective(predictor, dispersion, variational, fields, spec, components=False):
    """Source-equal native risk + alpha source-equal WHOLE negative ELBO + ridge.

    c_s=1/(S*N_s_observed) scales likelihood, all support tree KLs and the
    SINGLE source Gamma KL together. All H nodes remain present in context.
    """
    sources, entries = source_entries(fields)
    if tuple(sources) != variational.sources or any(entries[s] <= 0 for s in sources):
        raise ValueError('nonempty source-isolated objective contract')
    risk = predictor.b.new_zeros(())
    n_elbo = predictor.b.new_zeros(())
    for j, t in enumerate(fields):
        source_index = sources.index(t.source_id)
        coefficient = 1./(len(sources)*entries[t.source_id])
        eta, J = predictor.prior(t.h)
        u, v = variational.nodes[j], variational.edges[j]
        Aq, rho, pair = chain_moments(u, v, create_graph=True)
        Ap = chain_log_partition(eta, J)
        KL = ((u-eta)*rho).sum(-1)+((v-J)*pair).sum(-1)-Aq+Ap
        source_piece = -KL.sum()
        for g in range(0, len(predictor.panel), predictor.config.gene_block):
            stop = g+predictor.config.gene_block
            mask = t.observed[:, g:stop]
            # Mask before every target operation; unobserved NaNs are legal.
            y = t.counts[:, g:stop][mask]
            W, b = predictor.W[g:stop], predictor.b[g:stop]
            m = tilted_mean(eta, J, W, b, predictor.config.checkpoint_blocks)
            risk = risk + coefficient*((m[mask]-y)**2).sum()
            B = tilted_mean(u, v, W, b, predictor.config.checkpoint_blocks)
            elog = b[None, :]+rho@W.T
            r = dispersion.r[g:stop].expand_as(B)
            source_piece = source_piece + local_profile(y, B[mask], elog[mask], r[mask],
                                                        variational.a[source_index], variational.d[source_index]).sum()
        n_elbo = n_elbo - coefficient*source_piece
    # Source Gamma is global even when the source has multiple H fields.
    for j, s in enumerate(sources):
        n_elbo = n_elbo + gamma_kl(variational.a[j], variational.d[j], predictor.config.source_shape)/(len(sources)*entries[s])
    penalty = spec.ridge*(sum((p.to(torch.float64)**2).sum() for p in predictor.parameters())
                          +(dispersion.r**2).sum())
    value = risk+spec.alpha*n_elbo+penalty
    if components:
        return value, dict(native_risk=float(risk.detach()), weighted_negative_elbo=float(n_elbo.detach()),
                           ridge=float(penalty.detach()))
    return value


def _value(predictor, dispersion, q, fields, spec):
    # q moments require autograd even for scalar acceptance evaluation.
    with torch.enable_grad():
        return float(full_objective(predictor, dispersion, q, fields, spec).detach())


def sequential_source_update(predictor, dispersion, q, fields, spec, source_index):
    """Profile xi at incumbent -> exact qT holding xi -> reprofile on evaluation.

    No nG posterior is stored and no simultaneous fixed-point substitution is
    made. Full-objective rejection protects finite arithmetic transactions.
    """
    before = _value(predictor, dispersion, q, fields, spec)
    old_a, old_d = q.a[source_index].clone(), q.d[source_index].clone()
    s = q.sources[source_index]
    with torch.no_grad():
        k = predictor.config.source_shape
        a_new = q.a.new_tensor(k)
        d_new = q.d.new_tensor(k)
        tbar = old_a/old_d
        for j, field in enumerate(fields):
            if field.source_id != s:
                continue
            for g in range(0, len(predictor.panel), predictor.config.gene_block):
                stop = g+predictor.config.gene_block
                mask = field.observed[:, g:stop]
                y = field.counts[:, g:stop][mask]
                B = tilted_mean(q.nodes[j], q.edges[j], predictor.W[g:stop], predictor.b[g:stop], False)[mask]
                r = dispersion.r[g:stop].expand_as(mask)[mask]
                xbar = (r+y)/(r+tbar*B)  # incumbent optimal local Gamma mean
                a_new += y.sum()
                d_new += (xbar*B).sum()
        q.a[source_index].copy_(a_new)
        q.d[source_index].copy_(d_new)
    after = _value(predictor, dispersion, q, fields, spec)
    accepted = math.isfinite(after) and after <= before
    if not accepted:
        with torch.no_grad():
            q.a[source_index].copy_(old_a)
            q.d[source_index].copy_(old_d)
    return dict(phase='qT_then_profile_xi', source_index=source_index, before=before,
                proposal=after if math.isfinite(after) else None,
                after=after if accepted else before, accepted=accepted)


def projected_step(parameters, projection, objective, spec, phase):
    """Full incumbent objective, finite projected gradient/backtracking trials.

    No momentum, optimizer snapshots, rate clipping or gradient clipping.
    Missing gradients (e.g. unused empty edges) give zero updates.
    """
    params = tuple(parameters)
    value = objective()
    before = float(value.detach())
    if not math.isfinite(before):
        raise FloatingPointError('nonfinite accepted incumbent')
    grads = torch.autograd.grad(value, params, allow_unused=True)
    old = [p.detach().clone() for p in params]
    if any(g is not None and not bool(torch.isfinite(g).all()) for g in grads):
        return dict(phase=phase, before=before, after=before, accepted=False, trials=0, reason='nonfinite_gradient')
    attempts = []
    for trial in range(spec.backtracks):
        step = spec.initial_step*(.5**trial)
        with torch.no_grad():
            for p, x, grad in zip(params, old, grads):
                p.copy_(x if grad is None else x-step*grad)
            projection()
        proposed = float(objective().detach())
        changed = any(not torch.equal(p.detach(), x) for p, x in zip(params, old))
        attempts.append(proposed if math.isfinite(proposed) else None)
        if math.isfinite(proposed) and proposed <= before and changed:
            return dict(phase=phase, before=before, after=proposed, accepted=True,
                        trials=trial+1, step=step, proposals=attempts)
    with torch.no_grad():
        for p, x in zip(params, old):
            p.copy_(x)
    return dict(phase=phase, before=before, after=before, accepted=False,
                trials=spec.backtracks, proposals=attempts, reason='finite_line_search_stalled')


def initialize(fields, contract, config, spec):
    """All seeds come from fitting H/counts or declared RNG; no latent oracle."""
    contract.validate(fields)
    config.validate()
    spec.validate()
    if any(t.h.features.device.type != 'cpu' or t.counts.device.type != 'cpu' for t in fields):
        raise ValueError('this implementation is local CPU only')
    scaler = FeatureScaler.fit(fields)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        predictor = ProgrammePredictor(config, contract.panel, scaler)
        dispersion = LocalDispersion(config, len(contract.panel), spec.dispersion_initial)
        with torch.no_grad():
            predictor.W.normal_(0., spec.initialization_scale)
            for head in (predictor.node_head, predictor.edge_head):
                if head is not None:
                    head.weight.normal_(0., spec.initialization_scale)
                    head.bias.zero_()
            for g in range(len(contract.panel)):
                y = torch.cat([t.counts[:, g][t.observed[:, g]] for t in fields])
                predictor.b[g] = torch.log(y.mean().clamp_min(spec.initialization_floor))
            predictor.project_()
            dispersion.project_()
        sources, _ = source_entries(fields)
        q = VariationalState(predictor, fields, sources)
    return predictor, dispersion, q


def fit_programme(fields, contract, config=None, spec=None):
    """Complete finite fitting API; caller owns future execution authorization.

    alpha=0 is actual same-map MSE removal; edge_zero=True removes ONLY prior
    edge head (posterior q may still have edges induced by the likelihood).
    No held/source query RNA is accepted. No file is opened or saved here.
    """
    config, spec = config or ProgrammeConfig(), spec or ProgrammeFitSpec()
    fields = tuple(fields)
    predictor, dispersion, q = initialize(fields, contract, config, spec)
    signatures = [training_signature(t) for t in fields]
    objective = lambda: full_objective(predictor, dispersion, q, fields, spec)
    initial = float(objective().detach())
    if not math.isfinite(initial):
        raise FloatingPointError('nonfinite initialized objective')
    events = []
    for outer in range(spec.outer_steps):
        if spec.alpha > 0:
            for s in range(len(q.sources)):
                events.append(dict(outer=outer, **sequential_source_update(predictor, dispersion, q, fields, spec, s)))
            for sweep in range(spec.q_sweeps):
                for j in range(len(fields)):
                    # Coordinate over one complete q-tree at a time. Parameters
                    # of every other q and the model remain at their incumbent.
                    events.append(dict(outer=outer, sweep=sweep, field_index=j,
                                       **projected_step((q.nodes[j], q.edges[j]),
                                                        lambda: q.project_(config.q_bound), objective, spec, 'q_tree')))
        for m in range(spec.model_steps):
            def project():
                predictor.project_()
                dispersion.project_()
            events.append(dict(outer=outer, model_step=m,
                               **projected_step(tuple(predictor.parameters())+tuple(dispersion.parameters()),
                                                project, objective, spec, 'model')))
    final, parts = full_objective(predictor, dispersion, q, fields, spec, components=True)
    if signatures != [training_signature(t) for t in fields]:
        raise RuntimeError('fitting input changed during finite transaction')
    ancestry = dict(partition=asdict(contract), fit_spec=asdict(spec),
                    fitting_H=[field_identity(t) for t in fields],
                    implementation='d405_programme_model_v039.py+d405_programme_fit_v039.py',
                    status='UNSELECTED finite local optimization; source/H transport unproven')
    return dict(prediction_state=prediction_state(predictor, ancestry),
                report=dict(initial_objective=initial, final_objective=float(final.detach()),
                            components=parts, events=events, training_signatures=signatures,
                            final_r=dispersion.r.detach().tolist(),
                            status='finite budget exhausted; no global optimum or scientific gain claimed'))
