"""Whole-slide orthogonal readout and replayed BF16 Q/V LoRA training."""
from collections import defaultdict
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss
from torch.utils.checkpoint import checkpoint

from virtualst.baselines.dualfm_bilateral import u_stat
from virtualst.data.dualfm_features import DualEncoder
from virtualst.models.copir_lora import attach_dual_lora
from virtualst.models.copir_objective import score_map


def stain_parameters(generator):
    # Macenko-style approximate unit OD vectors for hematoxylin and eosin.
    basis = torch.tensor([[.65, .70, .29], [.07, .99, .11]], device="cuda")
    scale = torch.empty((2, 1), device="cuda").uniform_(.82, 1.18, generator=generator)
    delta = torch.empty((2, 3), device="cuda").uniform_(-.025, .025, generator=generator)
    return torch.linalg.pinv(basis), (basis + delta).clamp_min(0) * scale


def restyle(rgb, parameters):
    inverse, altered = parameters
    od = -(rgb.mul(255).add(1) / 256).log()
    concentration = (od @ inverse).clamp_min(0)
    shift = concentration @ altered - concentration @ torch.linalg.pinv(inverse)
    rgb = (-(od + shift).clamp_min(0)).exp()
    return ((256 * rgb - 1) / 255).clamp(0, 1)


class DualTail(nn.Module):
    def __init__(self, cache, seed):
        super().__init__()
        torch.manual_seed(seed)
        raw = DualEncoder(cache, capture_middle=False)
        self.models = nn.ModuleDict({key: item[0] for key, item in raw.models.items()})
        self.normalization = {key: (item[4], item[5]) for key, item in raw.models.items()}
        self.adapters = attach_dual_lora(self.models["midnight"], self.models["phikon"],
                                         strict_attention=False, gradient_checkpointing=False)
        self.tails = {"midnight": 8, "phikon": 6}

    @torch.no_grad()
    def prefix(self, key, rgb):
        model = self.models[key]
        mean, std = self.normalization[key]
        hidden = model.embeddings(((rgb.permute(0, 3, 1, 2) - mean) / std).bfloat16())
        for layer in model.encoder.layer[:-self.tails[key]]:
            hidden = layer(hidden)[0]
        return hidden

    def features(self, key, hidden, grad=False):
        model = self.models[key]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for layer in model.encoder.layer[-self.tails[key]:]:
                hidden = (checkpoint(layer, hidden, use_reentrant=False) if grad else layer(hidden))[0]
            hidden = model.layernorm(hidden)
        return torch.cat((hidden[:, 0].float(), hidden[:, 1:].mean(1, dtype=torch.float32)), dim=1)

    def slide(self, patches, microbatch, style=None, remember=False):
        parts, inputs = [], []
        patches = patches.reshape(-1, 2, 224, 224, 3)
        for batch in patches.split(microbatch):
            rgb = batch.to("cuda", non_blocking=True).reshape(-1, 224, 224, 3).float() / 255
            if style is not None:
                rgb = restyle(rgb, style)
            with torch.no_grad():
                middle = [self.prefix(k, rgb) for k in self.models]
                parts.append(torch.cat([self.features(k, h).reshape(len(batch), -1)
                                        for k, h in zip(self.models, middle)], dim=1))
            if remember:
                inputs.append(middle)
        return torch.cat(parts), inputs

    def replay(self, inputs, gradient):
        start = 0
        for parts in inputs:
            n = len(parts[0]) // 2
            outputs = torch.cat([self.features(k, h, True).reshape(n, -1)
                                 for k, h in zip(self.models, parts)], dim=1)
            outputs.backward(gradient[start:start+n])
            start += n


class OrthogonalReadout(nn.Module):
    def __init__(self, genes):
        super().__init__()
        self.encoder = nn.Sequential(nn.LayerNorm(4 * (1536 + 1024)), nn.Linear(4 * (1536 + 1024), 256),
                                     nn.GELU(), nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU())
        self.within = nn.Linear(64 * 2, genes)
        self.level = nn.Linear(64, genes)

    def forward(self, x, neighbors):
        z = self.encoder(x)
        z = z.float()
        mean = z.mean(0)
        centered = z - mean
        local = centered[neighbors].mean(1)
        out = self.within(torch.cat((centered, local), dim=1)).float()
        return self.level(mean).float() + (out - out.mean(0)), centered


def section_loss(readout, features, y, graph, n6, span, top):
    prediction, z = readout(features, n6)
    edge, window = graph
    scores, observed = score_map(prediction, y, edge, window, span, top)
    mse, _, pcc, ssim, signed = scores
    loss = mse + .5 * (1 - pcc) * observed[2] + .25 * (1 - signed) * observed[4] + .20 * (1 - ssim)
    return prediction, z, loss, mse


def association(z, truth):
    x = (z - z.mean(0)) / z.std(0, correction=0).clamp_min(.05)
    y = (truth - truth.mean(0)) / truth.std(0, correction=0).clamp_min(.25)
    return x.T @ y / len(y)


def spectral_penalty(current, reference):
    cur, ref = torch.stack(current), torch.stack(reference)
    pairs = ((cur, ref), (cur.mT, ref.mT))
    errors = []
    for c, r in pairs:
        a, b = u_stat(c), u_stat(r)
        errors.append((a / a.norm().clamp_min(1e-6) - b / b.norm().clamp_min(1e-6)).square().sum())
    return torch.stack(errors).mean()


def patient_groups(slides, rng):
    groups = defaultdict(list)
    for s in slides:
        groups[s.patient].append(s)
    ids = rng.permutation(sorted(groups))
    for pos in range(0, len(ids), 3):
        yield [groups[i] for i in ids[pos:pos + 3]]


class TrainingSection(NamedTuple):
    y: torch.Tensor
    graph: tuple
    neighbors: torch.Tensor
    ridge: torch.Tensor
    morphology: torch.Tensor


def train_epoch(backbone, head, load_group, data, optimizer, batches, span, seed, microbatch):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    top = torch.arange(len(span), device="cuda") < 50
    observed = []
    for group in batches:
        step, risks, updated, original, replay = [], [], [], [], []
        optimizer.zero_grad(set_to_none=True)
        for slides, patches in load_group(group):
            patient_losses, patient_mse, cur, ref = [], [], [], []
            for slide, tile in zip(slides, patches, strict=True):
                y, graph, neighbors, ridge, morphology = data[slide.name]
                clean, clean_stems = backbone.slide(tile, microbatch, remember=True)
                styled, styled_stems = backbone.slide(tile, microbatch, stain_parameters(generator), True)
                clean.requires_grad_()
                styled.requires_grad_()
                a, z, risk, mse = section_loss(head, clean, y, graph, neighbors, span, top)
                b, _, styled_risk, _ = section_loss(head, styled, y, graph, neighbors, span, top)
                feature = z / z.std(0, correction=0).clamp_min(.05)
                patient_losses.append(.5 * (risk + styled_risk)
                                      + .10 * (a - b).square().mean() + .05 * (a - ridge).square().mean()
                                      + .05 * (feature - morphology).square().mean())
                patient_mse.append(mse)
                cur.append(association(z, y))
                ref.append(association(morphology, y))
                replay.append((clean, clean_stems))
                replay.append((styled, styled_stems))
            step.append(torch.stack(patient_losses).mean())
            risks.append(torch.stack(patient_mse).mean())
            updated.append(torch.stack(cur).mean(0))
            original.append(torch.stack(ref).mean(0))
        risk = torch.stack(risks)
        loss = torch.stack(step).mean() + .10 * smooth_l1_loss(
            risk, risk.mean().expand_as(risk), beta=.1)
        if len(updated) > 1:
            loss = loss + .02 * spectral_penalty(updated, original)
        loss.backward()
        for output, inputs in replay:
            backbone.replay(inputs, output.grad)
            inputs.clear()
        params = [*head.parameters(), *backbone.adapters]
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        observed.append(float(loss.detach()))
    return float(np.mean(observed))
