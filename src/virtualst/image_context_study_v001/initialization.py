"""Fit-only common count scale and nonstationary conditional initialization."""
from hashlib import sha256
import torch


def state_hash(state):
    h = sha256()
    for name, value in sorted(state.items()):
        a = value.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(a.dtype).encode()); h.update(str(tuple(a.shape)).encode())
        h.update(a.numpy().tobytes())
    return h.hexdigest()


def initialize_common(system, cases):
    model, c = system.model, system.model.core
    patients = {}
    for case in cases:
        case.validate(model.spec)
        sums, counts = patients.setdefault(case.patient_id, (torch.zeros(len(model.spec.genes), dtype=torch.float64), torch.zeros(len(model.spec.genes), dtype=torch.float64)))
        sums.add_(torch.where(case.observed, case.counts, 0).sum(0))
        counts.add_(case.observed.sum(0))
    if not patients or any(float(n.sum()) <= 0 for _, n in patients.values()):
        raise ValueError('Every fitting patient must have observed entries')
    # The actual objective divides each patient's entire masked count loss by
    # its total observed entries, not by its gene-specific observation count.
    weighted_sum = torch.stack([s/n.sum() for s, n in patients.values()]).sum(0)
    weighted_count = torch.stack([n/n.sum() for _, n in patients.values()]).sum(0)
    if bool((weighted_count == 0).any()):
        raise ValueError('Panel gene entirely unobserved in fitting data')
    mu = (weighted_sum/weighted_count).clamp_min(1e-6)
    def inverse_softplus(x):
        return x + torch.log(-torch.expm1(-x))
    with torch.no_grad():
        if model.spec.mode == 'direct':
            c.direct[-1].weight.zero_()
            c.direct[-1].bias.copy_(inverse_softplus(mu-1e-12))
        else:
            k, g = c.V.shape
            base = mu/mu.sum()
            # Zero-sum program contrasts preserve the mixture exactly while
            # preventing identical program learning trajectories.
            r = torch.arange(k, dtype=torch.float64)-(k-1)/2
            t = torch.linspace(-1., 1., g, dtype=torch.float64)
            if g > 1 and k > 1:
                # Base-weighted centering gives sum_g base_g*t_g=0;
                # centered r gives mean_k r_k=0. Bound each relative
                # perturbation by 0.25 independently of the smallest gene.
                t = t-(base*t).sum()
                t = t/t.abs().max()
                r = r/r.abs().max()
                delta = .25*base[None, :]*r[:, None]*t[None, :]
            else:
                delta = torch.zeros_like(c.V)
            c.V.copy_((base[None, :]+delta).log())
            c.amplitude.weight.zero_()
            c.amplitude.bias.fill_(float(inverse_softplus(mu.sum()/k-1e-12)))
            c.modulation.weight.zero_(); c.modulation.bias.zero_()
            # S and Helmert D remain nonzero; q starts at zero but dq is live.
    return {'mean': mu.tolist(), 'tail_hash': state_hash(model.tail.state_dict()),
            'encoder_hash': state_hash(c.encoder.state_dict()),
            'head_first': True, 'fit_patients': sorted(patients),
            'mean_rule': 'sum_patient(gene_sum/total_observed)/sum_patient(gene_observed/total_observed)',
            'positive_floor': 1e-6, 'program_relative_bound': .25,
            'program_rule': 'base_weighted_centered_gene_ramp_times_centered_program_ramp'}
