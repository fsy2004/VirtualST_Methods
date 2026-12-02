"""Shared-anchor CoPIR refinement with a projected node update and signed contacts."""
from collections import defaultdict

import torch

from virtualst.eval.v4_metrics import physical_edges
from virtualst.models.copir_field import CoPIR, Image, SupportBank, SlopeBank, SlopeMoments, edge_difference
from virtualst.models.copir_objective import score_map
from virtualst.models.v4_sota_arch import fit_prototypes


def align_mean(values, level):
    values = values.double()
    return values - values.mean(0) + level.double()


def fit_copir(z, eigen, bank, fit, query, anchors, y, ref, seed):
    torch.manual_seed(seed)
    model = CoPIR().cuda()
    normalized = {s.name: z[s.name][:, :64] / eigen[:64].clamp_min(1e-6).sqrt() for s in [*fit, *query]}
    prototypes, _ = fit_prototypes(fit, {k: (v,) for k, v in normalized.items()})
    images, donors = {}, defaultdict(list)
    for s in [*fit, *query]:
        k = s.name
        v = normalized[k]
        types = (v[:, None] - prototypes).square().mean(2).argmin(1).cpu().numpy()
        images[k] = Image.from_physical_graph(v, v, bank.neighbors[k][:, :6].cpu().numpy(),
                                             bank.morphology[k], anchors[k], s.patient, type_ids=types)
    for s in fit:
        donors[s.patient].append(s.name)

    @torch.no_grad()
    def moments():
        node, edge, descriptor = {}, {}, {}
        for p, names in donors.items():
            n, e, d = [], [], []
            for k in names:
                im = images[k]
                x, f = model.fields(im)
                residual = y[k] - im.anchor.float()
                n.append(SlopeMoments.from_rows(x - x.mean(0), residual, y[k]))
                e.append(SlopeMoments.from_rows(edge_difference(f, im.edge),
                         edge_difference(residual, im.edge), edge_difference(y[k], im.edge), signed=True))
                d.append(im.ref.mean(0))
            node[p], edge[p], descriptor[p] = SlopeMoments.mean(n), SlopeMoments.mean(e), torch.stack(d).mean(0)
        return node, edge, descriptor

    def support(stat, excluded=None):
        node, edge, desc = stat
        ids = tuple(k for k in sorted(donors) if k != excluded)
        return SupportBank(ids, torch.stack([desc[k] for k in ids]),
                           SlopeBank.from_donors([node[k] for k in ids]),
                           SlopeBank.from_donors([edge[k] for k in ids]))

    def predict(im, stats, signed):
        result = model(im, stats, alpha=.5, gamma=.25 if signed else 0.)
        return align_mean(result, im.anchor.double().mean(0))

    opt = torch.optim.AdamW(model.refiner.parameters(), lr=.001, weight_decay=.01)
    span = torch.as_tensor(ref[1], device="cuda")
    top = torch.arange(len(span), device="cuda") < 50
    trace = []
    for _ in range(3):
        stat = moments()
        epoch = []
        opt.zero_grad(set_to_none=True)
        for patient, names in sorted(donors.items()):
            stats = support(stat, patient)
            for k in names:
                im = images[k]
                graph = physical_edges(im.nn6.cpu().numpy(), bank.morphology[k])
                all_edges = torch.as_tensor(graph.edges, device="cuda")
                out = predict(im, stats, True).float()
                score, mask = score_map(out, y[k], all_edges, im.window, span, top)
                loss = score[0] + .5 * (1 - score[2]) * mask[2] + .25 * (1 - score[4]) * mask[4]
                loss = loss + .20 * (1 - score[3])
                (loss / (len(donors) * len(names))).backward()
                epoch.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(model.refiner.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        trace.append(sum(epoch) / len(epoch))

    output, err, mean_error = {}, 0., 0.
    with torch.no_grad():
        stats = support(moments())
        for s in query:
            im = images[s.name]
            projected = predict(im, stats, False)
            diff = edge_difference(projected, im.edge) - edge_difference(im.anchor.double(), im.edge)
            if diff.numel():
                err = max(err, float(diff.abs().max()))
            result = predict(im, stats, True)
            mean_error = max(mean_error, float((result.mean(0) - im.anchor.double().mean(0)).abs().max()))
            output[s.name] = result
    if err > 1e-10 or mean_error > 1e-10:
        raise FloatingPointError(f"CoPIR anchor invariant failed: {err=}, {mean_error=}")
    return output, {"protected_node_edge_max_error": err, "shared_mean_max_error": mean_error,
                    "graph_refinement_train_loss": trace}
