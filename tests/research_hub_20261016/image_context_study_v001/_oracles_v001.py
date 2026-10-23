"""Independent literal dense equations and scalar saved-only score arithmetic."""
import torch
from torch.nn import functional as F


def dense_graph(graph, n):
    p = torch.zeros((n, n), dtype=torch.float64)
    # Explicit accumulation also handles a repeated sender in one sparse row.
    for row in range(n):
        for sender, weight in zip(graph.indices[row].tolist(), graph.weights[row].tolist()):
            p[row, sender] += weight
    return p


def rows_literal(model, features, graph, *, retain_z=False):
    """No rows/rows_from_z/native_mean or production objective is called."""
    c = model.core
    z = F.silu(F.linear(features, c.encoder[0].weight, c.encoder[0].bias))
    if retain_z: z.retain_grad()
    context = dense_graph(graph, len(features)) @ z
    if model.spec.mode == 'local': context = torch.zeros_like(z)
    h = torch.cat((z, context, z*context), 1)
    if model.spec.mode == 'direct':
        hidden = F.silu(F.linear(h, c.direct[0].weight, c.direct[0].bias))
        mean = F.softplus(F.linear(hidden, c.direct[2].weight, c.direct[2].bias))+1e-12
    else:
        a = F.softplus(F.linear(h, c.amplitude.weight, c.amplitude.bias))+1e-12
        logits = c.V[None].expand(len(features), -1, -1)
        if model.spec.mode != 'fixed':
            q = F.linear(h, c.modulation.weight, c.modulation.bias)
            d = c.D-c.D.mean(1, keepdim=True)
            logits = logits+torch.stack([(q*c.S[k]) @ d for k in range(model.spec.programs)], 1)
        mean = (a[:, :, None]*logits.softmax(-1)).sum(1)
    return mean, z


def objective_literal(system, cases, *, leaves=None, zs=None):
    denominator = {}
    for case in cases:
        denominator[case.patient_id] = denominator.get(case.patient_id, 0)+int(case.observed.sum())
    loss = torch.zeros((), dtype=torch.float64)
    for case in cases:
        with case.scene.bank.lease([case.scene.case_id]):
            f = system.model.features(case.scene, system.limits.row_block)
            if leaves is not None: f.retain_grad(); leaves.append(f)
            mu, z = rows_literal(system.model, f, case.scene.graph, retain_z=zs is not None)
            if zs is not None: zs.append(z)
            for i in range(len(case.scene.support_ids)):
                for g in range(len(system.model.spec.genes)):
                    if bool(case.observed[i, g]):
                        v = mu[i, g]; y = case.counts[i, g]
                        loss = loss+(v-y*v.log())/denominator[case.patient_id]/len(denominator)
    return loss


def raw_mse_literal(means, truth, mask):
    residual = [(float(means[i][g])-float(truth[i][g]))**2
                for i in range(len(truth)) for g in range(len(truth[i])) if mask[i][g]]
    if not residual: raise ValueError('No observed held entries')
    return sum(residual)/len(residual)


def grouped_relative_literal(case_mse, reference, arm, case_patient, case_source):
    """Equal sources, equal patients within source, equal cases within patient."""
    grouping = {}
    for case, scores in case_mse.items():
        denom = scores[reference]
        if denom <= 0: raise ValueError('Prospective zero-reference policy is reject')
        group = grouping.setdefault(case_source[case], {}).setdefault(case_patient[case], [])
        group.append((denom-scores[arm])/denom)
    return sum(sum(sum(v)/len(v) for v in patients.values())/len(patients)
               for patients in grouping.values())/len(grouping)
