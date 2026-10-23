"""Literal v002 native-count forward with an explicit encoder cut."""
import torch
from torch.nn import functional as F


def rows_from_z(model, z, graph, start, stop):
    c, spec = model.core, model.spec
    local = z[start:stop]
    context = (z[graph.indices[start:stop]] * graph.weights[start:stop, :, None]).sum(1)
    if spec.mode == 'local':
        context = torch.zeros_like(local)
    h = torch.cat((local, context, local * context), 1)
    if spec.mode == 'direct':
        return F.softplus(c.direct(h)) + 1e-12
    a = F.softplus(c.amplitude(h)) + 1e-12
    logits = c.V[None].expand(stop-start, -1, -1)
    if spec.mode != 'fixed':
        q = c.modulation(h)
        d = c.D - c.D.mean(1, keepdim=True)
        logits = logits + torch.einsum('tr,kr,rg->tkg', q, c.S, d)
    return torch.einsum('tk,tkg->tg', a, torch.softmax(logits, -1))
