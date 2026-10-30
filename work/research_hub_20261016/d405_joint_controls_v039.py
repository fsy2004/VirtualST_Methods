"""Same-parameter per-gene marginal NB teacher, construction-only D405.

Canonical import: work.research_hub_20261016.d405_joint_controls_v039.
No reader, real fit, selection, encoder extraction or scientific claim.

For pi_ikl=f_ik rho_dkl and b_iklg=NB(y_ig;mu_dklg,phi_dklg),
the joint teacher uses log sum_kl pi_ikl product_g b_iklg. This control
uses sum_{g observed} log sum_kl pi_ikl b_iklg. Thus each gene has its
own latent (k,l); no shared latent event couples observed genes. The parameter
space is IDENTICAL: shared rho across genes, same templates and private deltas.
Parameters and H can still share statistical information. This is removal of
joint likelihood coupling, not removal of all parameter sharing.

The posterior is r_igkl = pi_ikl b_iklg / sum_ab pi_iab b_iabg.
For fixed exact r0, -sum r0 log(pi b) + sum r0 log r0 majorizes the
marginal NLL and equals it at the old parameters. The nonnegative gap is
sum_g KL(r0_g || r_g). The native loss and all penalties are added unchanged.
Teacher NLL is SUM over observed genes / full H vectors per source, as the
joint NLL has one gene-product per vector. No gene-count reweighting is hidden.
All-missing rows contribute exactly zero, with zero posterior slots.
"""
import math

import torch

from work.research_hub_20261016.d405_joint_teacher_model import require_tensor
from work.research_hub_20261016.d405_joint_teacher_fit import (
    FitSpec, _finish, _restore_warm, count_penalty, denominators,
    finite_gradient_step, fit_native_only, predictor_penalty,
    seed_count_teacher, update_A_nnls,
)


def marginal_logjoint(teacher, logf, field):
    """Return N,G,K,L terms; unobserved placeholders never read as counts."""
    field.validate()
    require_tensor(logf, torch.float64, (len(field.h.support_ids), teacher.config.K))
    if not bool(torch.isfinite(logf).all()) or not torch.allclose(
            torch.logsumexp(logf, -1), torch.zeros(len(logf), dtype=torch.float64), atol=1e-10, rtol=0):
        raise ValueError("finite normalized H gate log-probabilities required")
    rho, mu, phi = teacher.source_parameters(field.source_id)
    if mu.shape[-1] != len(field.panel):
        raise ValueError("teacher/panel shape mismatch")
    rows = []
    for i in range(len(logf)):
        genes = []
        for g in range(len(field.panel)):
            prior = logf[i, :, None] + rho
            if bool(field.observed[i, g]):
                y, m, s = field.counts[i, g], mu[..., g], phi[..., g]
                nb = (torch.lgamma(y+s)-torch.lgamma(s)-torch.lgamma(y+1)
                      + s*(torch.log(s)-torch.log(s+m))
                      + y*(torch.log(m)-torch.log(s+m)))
                genes.append(prior + nb)
            else:
                genes.append(prior)
        rows.append(torch.stack(genes))
    return torch.stack(rows)


@torch.no_grad()
def exact_marginal_posteriors(predictor, teacher, fields):
    """Gene-specific posterior; absent-gene slots are exactly zero."""
    result = {}
    for t in fields:
        joint = marginal_logjoint(teacher, predictor.gate_logprob(t.h), t)
        r = torch.softmax(joint.flatten(2), -1).reshape_as(joint)
        result[t.h.field_id] = torch.where(t.observed[..., None, None], r, torch.zeros_like(r)).detach()
    return result


def marginal_composite(predictor, teacher, fields, spec, frozen=None):
    """Actual marginal native composite, or tight complete penalized MM bound."""
    sources, vectors, entries = denominators(fields)
    risk = torch.zeros((), dtype=torch.float64)
    teacher_loss = torch.zeros_like(risk)
    for t in fields:
        logf = predictor.gate_logprob(t.h)
        mean = logf.exp() @ predictor.A.T
        risk = risk + ((mean[t.observed]-t.counts[t.observed])**2).sum()/(len(sources)*entries[t.source_id])
        joint = marginal_logjoint(teacher, logf, t)
        if frozen is None:
            loss = -torch.logsumexp(joint.flatten(2), -1)[t.observed].sum()
        else:
            r = frozen[t.h.field_id]
            require_tensor(r, torch.float64, joint.shape)
            if r.requires_grad or not bool(torch.isfinite(r).all()) or not bool((r >= 0).all()):
                raise ValueError("finite detached nonnegative marginal posterior required")
            if not torch.allclose(r.sum((2, 3)), t.observed.to(torch.float64), atol=1e-10, rtol=0):
                raise ValueError("posterior normalized only at observed genes")
            if bool((r[~t.observed] != 0).any()):
                raise ValueError("all missing posterior slots must be zero")
            rr, jj = r[t.observed], joint[t.observed]
            # xlogy implements 0 log 0 exactly without NaN gradients.
            loss = -(rr*jj).sum() + torch.special.xlogy(rr, rr).sum()
        teacher_loss = teacher_loss + loss/(len(sources)*vectors[t.source_id])
    return risk + spec.alpha*teacher_loss + predictor_penalty(predictor, spec) + count_penalty(teacher, spec)


def fit_marginal_teacher(fields, contract, warm, spec=FitSpec()):
    """Integrated finite GEM/MM, same initializer/seed/budgets/native NNLS head.

    All trials assess the complete native+teacher+penalty bound. Outer acceptance
    additionally checks the actual complete marginal objective; any rejected
    proposal restores BOTH predictor and teacher. Finite acceptance does not
    certify a stationary point, global convergence, or scientific gain.
    """
    spec.validate()
    if spec.alpha == 0:
        return fit_native_only(fields, contract, warm, spec)
    predictor = _restore_warm(warm, fields, contract)
    teacher = seed_count_teacher(predictor, fields, spec)
    trace = []
    for outer in range(spec.outer_steps):
        old_predictor = {k: v.detach().clone() for k, v in predictor.state_dict().items()}
        old_teacher = {k: v.detach().clone() for k, v in teacher.state_dict().items()}
        frozen = exact_marginal_posteriors(predictor, teacher, fields)
        objective = lambda: marginal_composite(predictor, teacher, fields, spec, frozen)
        before = float(marginal_composite(predictor, teacher, fields, spec).detach())
        bound_before = float(objective().detach())
        def project():
            predictor.project_(); teacher.project_()
        steps = [finite_gradient_step(list(predictor.parameters())+list(teacher.parameters()), objective, project, spec)
                 for _ in range(spec.inner_steps)]
        head = update_A_nnls(predictor, fields, spec, objective)
        after = float(marginal_composite(predictor, teacher, fields, spec).detach())
        bound_after = float(objective().detach())
        accepted = all(math.isfinite(x) for x in (before, after, bound_before, bound_after)) and after <= before and bound_after <= bound_before
        if not accepted:
            predictor.load_state_dict(old_predictor, strict=True)
            teacher.load_state_dict(old_teacher, strict=True)
        trace.append({"outer": outer, "actual_observed_composite_before": before,
                      "tight_bound_before": bound_before, "proposed_bound_after": bound_after,
                      "proposed_actual_observed_composite_after": after,
                      "actual_observed_composite_after": after if accepted else before,
                      "outer_accepted": accepted, "steps": steps, "native_head": head})
    state = {"source_map": list(teacher.sources),
             "count_teacher_tensors": {k: v.detach().clone() for k, v in teacher.state_dict().items()},
             "parameterization": "unchanged PrivateCountTeacher; gene-specific latent posterior only",
             "normalization": "observed-gene sum / full H vectors; equal sources",
             "count_seed": "identical seed_count_teacher on identical warm predictor"}
    return _finish(predictor, fields, contract, spec, warm, trace, "private_per_gene_marginal_NB_teacher", state)
