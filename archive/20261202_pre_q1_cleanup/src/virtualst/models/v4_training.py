"""Matched neural budget, patient-weighted selection, and fold-scoped anchoring."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from virtualst.baselines.v4_ridge import crossfit_groups, fit_ridge
from virtualst.data.v4_inputs import fit_pca, spatial_inputs
from virtualst.losses.v4_multi_metric import v4_multi_metric_loss
from virtualst.models.v3_spatial_alloc import paper_mist_loss
from virtualst.models.v4_sota_arch import (
    DeepSpot_Style, PaperMIST_MSE_PCC, RidgeAnchor_GeneModuleQuery, RidgeAnchor_SpatialRes,
    TRIPLEX_Style, build_context, build_ridge_design, fit_prototypes, zero_mean_refine,
)


B0, B1, B2, B3 = ('B0_DecoupledSpatialRidge', 'B1_PaperMIST_MSE_PCC',
                  'B2_TRIPLEX_Style', 'B3_DeepSpot_Style')
A, B, C, ENS = ('V4_A_RidgeAnchor_SpatialRes', 'V4_B_RidgeAnchor_GeneModuleQuery',
                'V4_C_DenoisedSoftTarget', 'V4_Ens_AB')
ARMS = (B0, B1, B2, B3, A, B, C, ENS)
ALPHA_GRID = tuple(np.linspace(0, 1, 11))
CRITERION = (.5, .15, .15)
PATIENCE = 6


def patient_groups(slides):
    groups = defaultdict(list)
    for slide in slides:
        groups[slide.patient].append(slide.name)
    return dict(groups)


def patient_splits(slides, seed):
    from virtualst.baselines.models import grouped_folds

    for index, (development, held) in enumerate(grouped_folds([s.patient for s in slides], 5, seed), 1):
        validation = np.random.default_rng(seed + index).choice(development, 3, replace=False)
        yield ([s for s in slides if s.patient in development and s.patient not in validation],
               [s for s in slides if s.patient in validation],
               [s for s in slides if s.patient in held])


def ridge_oof(train, validation, targets, pooled, moments, geometry, seed):
    """Cross-fit all fitted vision parameters and Ridge weights outside the recipient group."""
    output, ancestry = {}, []
    for i, (fit, held) in enumerate(crossfit_groups(train, seed)):
        val = validation
        if not val:
            select = set(np.random.default_rng(seed + i + 1).choice(sorted(patient_groups(fit)), 3, replace=False))
            fit, val = ([s for s in fit if s.patient not in select],
                        [s for s in fit if s.patient in select])
        train_ids = sorted(patient_groups(fit))
        pca = fit_pca(moments, train_ids)
        spatial = spatial_inputs(fit + val + held, pooled, pca, geometry)
        prototypes = fit_prototypes(fit, spatial)
        design = {name: build_ridge_design(build_context(x, prototypes)) for name, x in spatial.items()}
        model, regularization = fit_ridge(design, targets, fit, val)
        output.update({s.name: model(design[s.name]) for s in held})
        ancestry.append(dict(fit=train_ids, validation=sorted(patient_groups(val)),
                             held=sorted(patient_groups(held)), ridge=regularization))
    return output, ancestry


def build_model(arch, context, basis):
    width, genes = context.cls.shape[1], len(basis)
    if arch == B1:
        return PaperMIST_MSE_PCC(context.shared.shape[1] + 4 * (width + 1), genes)
    classes = {B2: TRIPLEX_Style, B3: DeepSpot_Style, A: RidgeAnchor_SpatialRes,
               B: RidgeAnchor_GeneModuleQuery}
    return classes[arch](width, basis if arch == B else genes)


def forward(model, image):
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=image.cls.is_cuda):
        output = model(image)
    if isinstance(output, tuple):
        prediction, auxiliary = output
        return prediction.float(), [x.float() for x in auxiliary]
    return output.float(), []


def _correlation(x, y, dim):
    y = y.unsqueeze(0)
    xy = (x * y).sum(dim)
    var = x.square().sum(dim) * y.square().sum(dim)
    return (xy / var.clamp_min(1e-12).sqrt()).clamp(-1, 1)


def _masked_mean(x, valid):
    return (x * valid).sum(-1) / valid.sum().clamp_min(1)


def validation_risk(pred, target, mean, edges):
    """An H&E-blind validation score shared by all neural learning arms."""
    y = target - target.mean(0)
    x = pred - pred.mean(1, keepdim=True)
    gene = _masked_mean(1 - _correlation(x, y, 1), y.square().sum(0) > 1e-10)
    ry, rx = target - mean, pred - mean
    ry, rx = ry - ry.mean(-1, keepdim=True), rx - rx.mean(-1, keepdim=True)
    spot = _masked_mean(1 - _correlation(rx, ry, 2), ry.square().sum(1) > 1e-10)
    i, j = edges.T
    dx, dy = pred[:, i] - pred[:, j], target[i] - target[j]
    edge = _masked_mean(1 - _correlation(dx, dy, 1), dy.square().sum(0) > 1e-10)
    return (pred - target).square().mean((1, 2)) + CRITERION[0] * gene + CRITERION[1] * spot + CRITERION[2] * edge


@torch.no_grad()
def _validate(model, validation, contexts, targets, anchors, mean, boundaries, alphas):
    losses = []
    alpha = mean.new_tensor(alphas)[:, None, None]
    for names in validation.values():
        patient = []
        for name in names:
            raw, _ = forward(model, contexts[name])
            pred = (anchors[name][None] + alpha * (raw - raw.mean(0))) if anchors is not None else raw[None]
            truth, mask = targets[name]
            if not bool(mask.all()):
                pred, truth, mu = pred[..., mask], truth[..., mask], mean[mask]
            else:
                mu = mean
            patient.append(validation_risk(pred, truth, mu, boundaries[name]))
        losses.append(torch.stack(patient).mean(0))
    v = torch.stack(losses).mean(0)
    best = int(v.argmin())
    return float(v[best]), float(alphas[best])


def train_neural(arch, contexts, train, validation, targets, val_truth, anchors, molecule, mean,
                 edges, boundaries, seed, epochs, *, soft=False, fixed_alpha=None):
    torch.manual_seed(seed)
    model = build_model(arch, next(iter(contexts.values())), molecule.basis).to(mean.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01, fused=mean.is_cuda)
    groups = list(patient_groups(train).values())
    val_groups = patient_groups(validation)
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch, alpha, trace = float('inf'), None, 0, fixed_alpha, []
    anchored = arch in (A, B)
    alphas = ALPHA_GRID if anchored else (1.,)
    for epoch in range(1, epochs + 1):
        model.train()
        mix = .5 * min(epoch / 4, 1) if soft else 0.
        for i in rng.permutation(len(groups)):
            names = groups[i]
            optimizer.zero_grad(set_to_none=True)
            for name in names:
                pred, aux = forward(model, contexts[name])
                raw = targets[name][0]
                target = raw.lerp(molecule.soft[name], mix) if soft else raw
                if anchored:
                    pred = zero_mean_refine(anchors[name], pred, 1.)
                    loss = v4_multi_metric_loss(pred, target, mean, edges[name],
                                                molecule.edge_weights[name], CRITERION)
                    if arch == B:
                        loss = loss + .01 * model.penalty()
                else:
                    loss = paper_mist_loss(pred, target)
                    if aux:
                        loss = loss + .25 * torch.stack([paper_mist_loss(x, target) for x in aux]).mean()
                (loss / len(names)).backward()
            optimizer.step()
        if val_groups:
            model.eval()
            risk, selected = _validate(model, val_groups, contexts, val_truth,
                                       anchors if anchored else None, mean, boundaries, alphas)
            trace.append([risk, selected])
            if risk < best - 1e-6:
                best, alpha, best_epoch = risk, selected, epoch
                best_state = deepcopy(model.state_dict())
            if epoch - best_epoch >= PATIENCE:
                break
    if val_groups:
        model.load_state_dict(best_state)
    else:
        best_epoch, best = epochs, None
    model.eval()
    selected = dict(epoch=best_epoch, epochs_run=epoch, alpha=alpha if anchored else None,
                    validation_risk=best, gradient_parameters=sum(p.numel() for p in model.parameters()),
                    trace=trace, architecture=arch, target_mix_max=.5 if soft else 0.)
    return model, selected


@torch.no_grad()
def predict(model, contexts, slides, alpha, anchor):
    output = {}
    for slide in slides:
        name = slide.name
        pred, _ = forward(model, contexts[name])
        if alpha is not None:
            pred = zero_mean_refine(anchor[name], pred, alpha)
        output[name] = pred
    return output
