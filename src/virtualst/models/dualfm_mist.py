"""Patient-balanced training and H&E-only inference with the PaperMIST backbone."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
import torch

from virtualst.baselines.dualfm_ridge import slide_weights
from virtualst.models.v3_spatial_alloc import PaperMISTBackbone, paper_mist_loss


def fit_standardization(images, slides):
    d = images(slides[0].name).shape[1]
    first, second = (torch.zeros(d, device="cuda") for _ in range(2))
    for s, w in zip(slides, slide_weights(slides)):
        x = images(s.name).float()
        first.add_(x.mean(0), alpha=w)
        second.add_(x.square_().mean(0), alpha=w)
    return first, (second - first.square()).clamp_min(1e-4).sqrt()


class FrozenMIST:
    def __init__(self, model, mean, std):
        self.model = model.eval()
        self.mean = mean
        self.std = std

    @torch.inference_mode()
    def __call__(self, x, nn):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = ((x.float() - self.mean) / self.std).to(torch.bfloat16)
            return self.model(x, neighbors=nn).float()


def _pcc(pred, truth):
    pred = pred - pred.mean(0)
    centered = truth - truth.mean(0)
    valid = truth.amax(0) > truth.amin(0)
    denom = (pred.square().sum(0) * centered.square().sum(0)).clamp_min(1e-12).sqrt()
    return float(((pred * centered).sum(0)[valid] / denom[valid]).mean())


def fit_mist(images, targets, neighbors, slides, validation, seed, epochs=100, patience=20):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for s in slides:
        groups[s.patient].append(s)
    mean, std = fit_standardization(images, slides)
    normalized = {
        s.name: ((images(s.name).float() - mean) / std).to(torch.bfloat16)
        for s in [*slides, *validation]
    }
    model = PaperMISTBackbone(len(mean), targets[slides[0].name].shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01, fused=True)
    best, best_epoch, best_state = -float("inf"), 0, None
    log = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.param_groups[0]["lr"] = .001 * (.5 + .5 * math.cos(math.pi * (epoch - 1) / 100))
        losses = []
        for patient in rng.permutation(sorted(groups)):
            opt.zero_grad(set_to_none=True)
            cohort = groups[patient]
            for slide in cohort:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(normalized[slide.name], neighbors=neighbors[slide.name])
                loss = paper_mist_loss(pred.float(), targets[slide.name])
                (loss / len(cohort)).backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        row = {"epoch": epoch, "train_slide_loss": float(np.mean(losses))}
        if not np.isfinite(row["train_slide_loss"]):
            raise FloatingPointError(f"MIST nonfinite objective at epoch {epoch}")
        if validation:
            model.eval()
            by_donor = defaultdict(list)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                for slide in validation:
                    pred = model(normalized[slide.name], neighbors=neighbors[slide.name]).float()
                    by_donor[slide.patient].append(_pcc(pred, targets[slide.name]))
            score = float(np.mean([np.mean(v) for v in by_donor.values()]))
            row["validation_top250_pcc"] = score
            if score > best:
                best, best_epoch = score, epoch
                best_state = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
        log.append(row)
        print(f"MIST epoch {epoch}/{epochs}: {row}", flush=True)
        if validation and epoch - best_epoch >= patience:
            break
    if validation:
        model.load_state_dict(best_state)
    return FrozenMIST(model, mean, std), best_epoch if validation else epochs, log
