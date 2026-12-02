"""Patient-balanced fitting for the matched V3 Step 1 objective comparison."""
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from virtualst.models.v3_spatial_alloc import (
    PaperMISTBackbone, paper_mist_loss, plain_multinomial_kl, v3_spatial_alloc_kl,
)

RIDGE = 'Strong_SpatialContextRidge'
MSE = 'PaperMIST_MSE_Only'
MIST = 'PaperMIST_MSE_PCC'
PLAIN = 'PaperMIST_PlainMultinomialKL'
V3 = 'V3_SpatialAllocKL'
PLAIN_RAW, PLAIN_EB = PLAIN + '_RawLogP', PLAIN + '_EBCalibrated'
V3_RAW, V3_EB = 'V3_RawLogP', 'V3_EBCalibrated'
LOSSES = {MSE: F.mse_loss, MIST: paper_mist_loss, PLAIN: plain_multinomial_kl,
          V3: v3_spatial_alloc_kl}
ALPHAS = (.01, .1, 1., 10., 100.)


def by_patient(slides):
    groups = defaultdict(list)
    for slide in slides:
        groups[slide.patient].append(slide.name)
    return dict(groups)


@torch.inference_mode()
def validation_pcc(predict, inputs, validation, targets):
    scores = []
    for names in validation.values():
        values = []
        for name in names:
            pred = predict(inputs[name])
            truth = targets[name]
            pred, truth = pred - pred.mean(0), truth - truth.mean(0)
            norm = torch.linalg.vector_norm(pred, dim=0) * torch.linalg.vector_norm(truth, dim=0)
            corr = (pred * truth).sum(0) / norm.clamp_min(1e-8)
            valid = truth.abs().amax(0) > 0
            values.append((corr * valid).sum() / valid.sum().clamp_min(1))
        scores.append(torch.stack(values).mean())
    return torch.stack(scores).mean().item()


def fit_ridge(inputs, train, validation, targets, fixed_alpha=None):
    """Weighted standardized Ridge, with the same slide and patient weights as MIST."""
    names = [s for group in train.values() for s in group]
    x = torch.cat([inputs[s] for s in names]).double()
    y = torch.cat([targets[s] for s in names]).double()
    weight = torch.cat([torch.full((len(inputs[s]),), 1 / (len(train) * len(group) * len(inputs[s])),
                                  device=x.device, dtype=x.dtype)
                        for group in train.values() for s in group])
    xbar, ybar = weight @ x, weight @ y
    x = (x - xbar) * weight.sqrt()[:, None]
    scale = x.square().sum(0).sqrt()
    scale = torch.where(scale > 1e-8, scale, 1)
    x /= scale
    gram = x.T @ x
    rhs = x.T @ ((y - ybar) * weight.sqrt()[:, None])
    del x
    eye = torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
    best_score, best, trace = -np.inf, None, []
    for alpha in ALPHAS if fixed_alpha is None else (fixed_alpha,):
        chol = torch.linalg.cholesky(gram + alpha * eye)
        coef = torch.cholesky_solve(rhs, chol) / scale[:, None]
        bias = (ybar - xbar @ coef).float()
        coef = coef.float()

        def predict(x, coef=coef, bias=bias):
            return x @ coef + bias

        score = validation_pcc(predict, inputs, validation, targets) if validation else None
        trace.append([alpha, score])
        if score is None or score > best_score:
            best_score, best = score, predict
            selected_alpha = alpha
    return best, dict(alpha=selected_alpha, validation_pcc=best_score, trace=trace)


def mist_model(input_dim, n_genes, seed):
    torch.manual_seed(seed)
    return PaperMISTBackbone(input_dim, n_genes, dropout=.1).cuda()


def model_output(model, h_and_e):
    x, neighbors = h_and_e
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        logits = model(x, neighbors=neighbors)
    return logits.float()


def readouts(arm, logits, calibrator):
    if arm in (MSE, MIST):
        return {arm: logits}
    probability = logits.softmax(dim=1)
    raw, eb = (PLAIN_RAW, PLAIN_EB) if arm == PLAIN else (V3_RAW, V3_EB)
    return {raw: calibrator.raw_logcpm(probability), eb: calibrator(probability)}


def fit_neural(arm, model, inputs, train, validation, targets, counts, calibrator, seed, epochs):
    groups = list(train.values())
    order = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01, fused=True)
    loss = LOSSES[arm]
    supervision = counts if arm in (PLAIN, V3) else targets
    best_score, best_epoch, best_state, trace = -np.inf, epochs, None, []

    def predict(h_and_e):
        logits = model_output(model, h_and_e)
        return calibrator(logits.softmax(1)) if arm in (PLAIN, V3) else logits

    for epoch in range(1, epochs + 1):
        model.train()
        for i in order.permutation(len(groups)):
            names = groups[i]
            optimizer.zero_grad(set_to_none=True)
            for j in order.permutation(len(names)):
                name = names[j]
                logits = model_output(model, inputs[name])
                (loss(logits, supervision[name]) / len(names)).backward()
            optimizer.step()
        model.eval()
        if validation:
            score = validation_pcc(predict, inputs, validation, targets)
            trace.append(score)
            if score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            current = f', val E1={trace[-1]:.5f}' if validation else ''
            print(f'  {arm} epoch {epoch}/{epochs}{current}', flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return dict(epoch=best_epoch, validation_pcc=best_score, trace=trace)
