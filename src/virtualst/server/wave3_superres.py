"""Weakly supervised external heads and registered high-resolution scoring."""

import functools
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..baselines.sota_2026_adapters import (
    BLEEPStyleHighResRetriever,
    DeepSpotStyleHighResHead,
    TRIPLEXStyleHighResHead,
    iStarStyleSuperResHead,
    log_mse_cosine,
)

HEADS = dict(iStarStyle=iStarStyleSuperResHead, TRIPLEXStyle=TRIPLEXStyleHighResHead,
             DeepSpotStyle=DeepSpotStyleHighResHead, BLEEPStyle=BLEEPStyleHighResRetriever)
STAGE = "external_sota_highres"


@functools.lru_cache(maxsize=8)
def spatial_indices(children, device):
    """Immediate ring in physical row/column order, excluding each center."""
    quadrants = 1 if children == 1 else 2
    tile_side = math.isqrt(children) // quadrants
    tile = torch.cartesian_prod(torch.arange(4 * tile_side), torch.arange(4 * tile_side))
    sub = torch.cartesian_prod(torch.arange(quadrants), torch.arange(quadrants))
    xy = ((tile[:, None] * quadrants) + sub).reshape(-1, 2)
    if tile_side > 1:
        xy = xy.reshape(4, tile_side, 4, tile_side, quadrants ** 2, 2).transpose(1, 2).reshape(-1, 2)
    distance = (xy[:, None] - xy[None]).abs().amax(-1)
    nearest = (distance + (distance == 0) * (len(xy) + 1)).topk(8, largest=False).indices
    mask = distance.gather(1, nearest) != 1
    return nearest.to(device), mask.to(device)


class HighResAdapter(nn.Module):
    def __init__(self, front, arm, genes, mode, smoke):
        super().__init__()
        self.arm = arm
        base = front.AllocationHead("Paradigm_v3_NoHalo", genes, mode, smoke)
        self.basis = base
        self.head = HEADS[arm](base.backbone.out_dim, genes, hidden=16 if smoke else 128)
        if arm in ("TRIPLEXStyle", "DeepSpotStyle") and hasattr(self.head, "readout"):
            nn.init.constant_(self.head.readout[-1].bias, -4.5)

    def masses(self, h):
        # h follows the same physical order as the Wave 2 allocation head.
        local = h.flatten(1, 2)
        context = local.mean(1, keepdim=True).expand_as(local)
        if self.arm == "iStarStyle":
            mass = self.head(local, context)
        elif self.arm == "BLEEPStyle":
            mass = self.head(local).expm1()
        else:
            ix, mask = spatial_indices(h.size(2), h.device)
            padding = mask[None].expand(len(h), -1, -1)
            if self.arm == "TRIPLEXStyle":
                mass = self.head(local, local[:, ix], context, padding=padding)
            else:
                aperture = h.mean(2, keepdim=True).expand_as(h).flatten(1, 2)
                scales = torch.stack((local, aperture, context), dim=-2)
                mass = self.head(local, scales, local[:, ix], padding=padding)
        return mass.float().reshape(*h.shape[:-1], -1).clamp_min(1e-8)

    def forward(self, optics, windows, mode):
        h = self.basis.basis(optics, windows, mode)
        return self.masses(h).double().log(), None

    def loss(self, optics, windows, mode, counts):
        h = self.basis.basis(optics, windows, mode)
        if self.arm == "BLEEPStyle":
            return self.head.contrastive_loss(h.mean(2).flatten(0, 1), counts.float().flatten(0, 1).log1p())
        mass = self.masses(h)
        if self.arm == "iStarStyle":
            return self.head.parent_loss(mass, counts, poisson=True)
        prediction, target = mass.sum(2).log1p(), counts.float().log1p()
        return log_mse_cosine(prediction, target) if self.arm == "TRIPLEXStyle" else F.mse_loss(prediction, target)


def fit_external(front, args, optics, name, mode, layout, val, counts):
    wave = front.wave
    device = optics.device
    batches = list(front.batches(args, optics, mode, layout[~val]))
    y = wave.tensor(counts[~val], device, torch.float32)
    fits = {}
    for arm in HEADS:
        front.seed_model(args.seed, name, mode, arm)
        rng = np.random.default_rng(args.seed)
        model = HighResAdapter(front, arm, y.size(-1), mode, args.smoke_synthetic).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
        epochs = 1 if args.smoke_synthetic else 12
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, max(1, epochs * len(batches) - 1), eta_min=.0003)
        for epoch in range(epochs):
            for index in rng.permutation(len(batches)):
                rows, windows = batches[index]
                optimizer.zero_grad(set_to_none=True)
                with wave.allocation_precision(device):
                    loss = model.loss(optics, windows, mode, y[rows])
                loss.backward()
                optimizer.step()
                schedule.step()
            wave.progress(STAGE, name, arm, f"epoch {epoch + 1}/{epochs}", device, args.started,
                          mode=mode, loss=float(loss.detach()))
        if arm == "BLEEPStyle":
            reference = y.flatten(0, 1).log1p()
            model.head.set_reference(reference)
        fits[arm] = model.eval().cpu().state_dict()
    return fits


def score(front, args, optics, name, source, mode, panel, output, arms, full_arm):
    wave = front.wave
    target_mode = "xenium" if mode == "xenium" else "fine"
    rc, layout = wave.highres_groups(optics.store, target_mode)
    raw = front.open_assay(args, name, optics)
    counts, measured, _ = front.assay_counts(raw, optics.store, layout, target_mode, panel)
    if not measured.any():
        raise ValueError(f"{name}: no measured genes in the prespecified panel")
    truth = counts[..., measured]
    xy = front.aperture_geometry(optics, layout, target_mode, False).reshape(-1, 2)
    pitch = 13.75 if target_mode == "xenium" else 16.
    windows, edges = front.graph_windows(xy, pitch)
    octave = front.OctaveScaleEvaluator(xy, np.full(len(xy), pitch ** 2), edges=edges, cutoffs_um=(32.,),
                                        method="exact" if args.smoke_synthetic else "chebyshev")
    octave_truth = torch.as_tensor(np.log1p(truth.reshape(-1, truth.shape[-1])))
    blocks = []
    for block in front.macro_blocks(rc):
        idx = (16 * block[:, None] + np.arange(16)).ravel()
        graph = windows[idx][:, idx]
        blocks.append((block, graph.multiply(1. / np.asarray(graph.sum(1))).tocsr()))
    diagnostics, scored, per_gene = {}, {}, []
    audit = wave.load_json(output / "mass_audit.json")
    for arm in arms:
        pred = np.load(output / f"{arm}.npy", mmap_mode="r")[..., measured].sum(2)
        band = octave.evaluate(torch.as_tensor(np.log1p(pred.reshape(-1, pred.shape[-1]))),
                               octave_truth)["prediction"]["0-32um"]["pcc"]
        values = front.scores_per_gene(pred, truth, windows)
        metadata = dict(slide=name, donor=args.donors[name], source=source,
                        donor_role=args.target_roles[name], regime=front.REGIME[mode], arm=arm)
        summary = dict(**metadata, **front.mean_scores(values), Octave_PCC_0_32um=float(band.mean()),
                       **audit[arm], measured_genes=int(measured.sum()), parents=len(truth))
        if arm == "iStarStyle":
            raw_mass = np.load(output / "istar_raw.npy", mmap_mode="r")[..., measured]
            score_mass = truth.sum(1)
            summary["unconstrained_parent_mass_MSE"] = float(np.square(raw_mass - score_mass).mean())
            summary["normalized_parent_mass_MSE"] = float(np.square(pred.sum(1) - score_mass).mean())
        diagnostics[arm] = [front.mean_scores(front.scores_per_gene(pred[idx], truth[idx], graph))
                            for idx, graph in blocks]
        scored[arm] = summary
        per_gene.extend(dict(**metadata, gene=gene, Within_PCC=values["Within_PCC"][i],
                             Multinomial_NLL=values["Multinomial_NLL"][i], Graph_SSIM=values["Graph_SSIM"][i])
                        for i, gene in enumerate(np.asarray(panel)[measured]) if values["Observed"][i])
    for arm, record in scored.items():
        for metric in ("Within_PCC", "Multinomial_NLL", "Graph_SSIM"):
            left, right = (np.asarray([row[metric] for row in diagnostics[k]], dtype=float)
                           for k in (full_arm, arm))
            p, n = front.signed_rank(left, right)
            record[f"{metric}_full_vs_arm_Wilcoxon_p"] = p if arm != full_arm else None
            record[f"{metric}_paired_macro_blocks"] = n
    return list(scored.values()), per_gene, front.diagnostics(truth)
