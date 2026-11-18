"""H-only intracellular localization prototype (construction, not validated biology).

Input: RGB H image in [0,1], Boolean tissue mask, physical spot masks [S,H,W].
Output: expected native gene counts and separately conserved molecular masses.
All spatial distances and compartment capacities use the input pixel grid. No
claim of cell segmentation: dark local maxima and nearest-site territories are
explicit candidate approximations. No labels enter prediction.

Operation: source/program budget B; localized fraction f; directed destination
kernel K within its candidate territory; requested occupancy U=B*f*K. Shared
capacity C accepts A=U*C/(C+sum_program U); rejected mass returns to the source
distribution. Each source/program conserves B exactly. The capacity rule is a
finite phenomenological allocation, not a solved biochemical equilibrium.
Shared program-to-gene composition maps molecule budgets to gene expectations.
Physical masks integrate the field without area/row normalization. Overlapping
windows are separate marginal readouts and must not be summed as disjoint mass.

Run: python tools/research_hub_20261016/molecular_localization_20261118.py --demo
Dependencies: existing PyTorch only. The demo performs no fitting/real-data study.
"""
from __future__ import annotations

import argparse
import io
import json
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def allocate_capacity(requested: Tensor, capacity: Tensor, budgets: Tensor):
    """Finite shared-capacity acceptance; axes are source, program, pixel."""
    accepted = requested * capacity / (capacity + requested.sum(1, keepdim=True))
    return accepted, budgets - accepted.sum(-1)


@dataclass(frozen=True)
class LocalizationConfig:
    genes: int = 3
    programs: int = 2
    max_sources: int = 8
    nucleus_separation: float = 3.0
    territory_radius: float = 8.0
    source_sigma: float = 1.0
    localization_sigma: float = 1.5
    displacement: float = 4.0


class MolecularLocalization(nn.Module):
    """Small differentiable count model with fixed, H-derived candidate geometry.

    Parameters are shared across sources/specimens: RGB-to-budget, RGB-to-fraction,
    RGB-to-signed-displacement, scalar program offsets, RGB-to-capacity, and gene mixture.
    No source-specific fitted parameter or spot-specific intercept is present.
    Capture efficiency is a supplied scalar calibration, fixed during fitting;
    jointly fitting it and B would introduce an unidentifiable multiplicative scale.
    """

    def __init__(self, config: LocalizationConfig = LocalizationConfig()):
        super().__init__()
        self.config = config
        p = config.programs
        self.budget = nn.Linear(3, p)
        self.fraction = nn.Linear(3, p)
        self.direction = nn.Linear(3, p, bias=False)
        self.program_direction = nn.Parameter(torch.zeros(p))
        self.capacity = nn.Linear(3, 1)
        self.gene_logits = nn.Parameter(torch.zeros(p, config.genes))

    @torch.no_grad()
    def candidate_geometry(self, image: Tensor, tissue: Tensor):
        cfg = self.config
        h, w, _ = image.shape
        yy, xx = torch.meshgrid(torch.arange(h, device=image.device),
                                torch.arange(w, device=image.device), indexing="ij")
        xy = torch.stack((xx, yy), -1).to(image.dtype).reshape(-1, 2)
        # Operational candidate detector, not a pretrained nuclear segmenter.
        darkness = 1 - image.mean(-1)
        score = darkness + 0.25 * (image[..., 2] - image[..., 0])
        score = score.flatten().masked_fill(~tissue.flatten(), -torch.inf)
        sites = []
        for _ in range(cfg.max_sources):
            i = score.argmax()
            if not torch.isfinite(score[i]):
                break
            sites.append(i)
            d2 = (xy - xy[i]).square().sum(-1)
            score[d2 <= cfg.nucleus_separation**2] = -torch.inf
        if not sites:
            raise ValueError("Tissue mask contains no candidate source")
        indices = torch.stack(sites)
        centers = xy[indices]
        d2 = (xy[None] - centers[:, None]).square().sum(-1)
        owners = d2.argmin(0)
        territory = (owners[None] == torch.arange(len(sites), device=image.device)[:, None])
        territory &= tissue.flatten()[None] & (d2 <= cfg.territory_radius**2)
        return xy, centers, indices, territory, d2

    def forward(self, image: Tensor, tissue: Tensor, spot_masks: Tensor,
                capture_efficiency: float = 1.0,
                localization: bool = True) -> dict[str, Tensor]:
        """Predict on a whole image; querying different masks leaves the field fixed.

        Tissue/masks use the same registered grid; masks may be fractional pixel
        coverage in [0,1]. No truth, normalization by observed totals or supplied
        target embeddings are used. Memory is O(sources*programs*pixels).
        """
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("Expected image [height,width,3]")
        if tissue.shape != image.shape[:2] or spot_masks.shape[1:] != tissue.shape:
            raise ValueError("Masks and image must share the registered physical grid")
        if not 0 < capture_efficiency <= 1:
            raise ValueError("capture_efficiency must be in (0,1]")
        cfg = self.config
        xy, centers, indices, territory, d2 = self.candidate_geometry(image, tissue.bool())
        features = image.reshape(-1, 3)[indices]
        budgets = F.softplus(self.budget(features))
        fractions = torch.sigmoid(self.fraction(features))
        birth = torch.exp(-d2 / (2 * cfg.source_sigma**2)) * territory
        birth = birth / birth.sum(-1, keepdim=True)
        # An H-derived intracellular intensity centroid supplies tissue polarity.
        # It is computed on the whole fixed territory, independent of query masks.
        compartment_signal = (1 - image.reshape(-1, 3).mean(-1)) + 1e-6
        weights = compartment_signal[None] * territory
        context_center = weights @ xy / weights.sum(-1, keepdim=True)
        tissue_polarity = context_center - centers
        polarity_norm = tissue_polarity.square().sum(-1, keepdim=True).sqrt()
        axis = torch.where(polarity_norm > 1e-10,
                           tissue_polarity / polarity_norm.clamp_min(1e-10),
                           torch.zeros_like(tissue_polarity))
        # Only scalar signed displacements are learned. A coordinate rotation or
        # reflection acts on the H-derived axis, never on a learned screen axis.
        # Symmetric/unresolved H has zero axis and no directed displacement.
        signed_displacement = torch.tanh(self.direction(features) + self.program_direction)
        vectors = signed_displacement[..., None] * axis[:, None]
        targets = centers[:, None] + cfg.displacement * vectors
        target_d2 = (xy[None, None] - targets[:, :, None]).square().sum(-1)
        logits = -target_d2 / (2 * cfg.localization_sigma**2)
        kernels = logits.masked_fill(~territory[:, None], -torch.inf).softmax(-1)
        requested = budgets[..., None] * fractions[..., None] * kernels
        capacity = F.softplus(self.capacity(image.reshape(-1, 3))).T
        accepted, _ = allocate_capacity(requested, capacity[:, None], budgets)
        if not localization:
            accepted = torch.zeros_like(accepted)
        returned = budgets - accepted.sum(-1)
        source_field = accepted + returned[..., None] * birth[:, None]
        mixture = self.gene_logits.softmax(-1)
        gene_field = torch.einsum("cpx,pg->xg", source_field, mixture)
        masks = spot_masks.to(image.dtype).flatten(1)
        counts = capture_efficiency * masks @ gene_field
        # max is the union coverage convention for fractional masks. For exact
        # subpixel unions supply Boolean masks on a sufficiently resolved grid.
        union = masks.max(0).values
        return {
            "counts": counts,
            "gene_field": gene_field.reshape(*tissue.shape, cfg.genes),
            "source_budgets": budgets,
            "source_program_mass": source_field.sum(-1),
            "accepted_localized_mass": accepted.sum(-1),
            "outside_windows_mass": (gene_field * (1 - union[:, None])).sum(0),
            "union_mass": (gene_field * union[:, None]).sum(0),
            "total_gene_mass": gene_field.sum(0),
            "overlap_excess_mass": ((masks.sum(0) - union)[:, None] * gene_field).sum(0),
            "candidate_centers": centers,
            "program_targets": targets,
            "effective_target_centers": torch.einsum("cpx,xd->cpd", kernels, xy),
            "anatomical_axis_surrogate": axis,
        }


def count_loss(expected: Tensor, observed: Tensor) -> Tensor:
    """Poisson negative log likelihood, including the data-only factorial term.

    Overlapping acquisition windows violate independent observations when they
    recount the same molecules. Fit uses disjoint measured masks; arbitrary query
    windows remain supported by forward().
    """
    mean = expected.clamp_min(1e-8)
    return (mean - observed * mean.log() + torch.lgamma(observed + 1)).mean()


def grouped_masked_count_mse(predictions: list[Tensor], observations: list[Tensor],
                             observation_masks: list[Tensor], group_ids: list[str]) -> Tensor:
    """Mean native-count squared error per donor/source, then equal group mean.

    A group may contain several sections; entries pool within that group, so the
    number of sections does not change a donor's weight. False mask entries are
    never read, and may contain NaN. No log/target-total normalization is applied.
    """
    if not (len(predictions) == len(observations) == len(observation_masks) == len(group_ids)):
        raise ValueError("Predictions, observations, masks and group IDs must align")
    grouped = {}
    for pred, obs, valid, group in zip(predictions, observations, observation_masks, group_ids):
        if pred.shape != obs.shape or valid.shape != obs.shape:
            raise ValueError("Observed count mask must have shape [spots,genes]")
        valid = valid.bool()
        n = int(valid.sum())
        if n == 0:
            continue
        squared = (pred[valid] - obs[valid]).square().sum()
        previous, count = grouped.get(group, (0, 0))
        grouped[group] = (previous + squared, count + n)
    if not grouped:
        raise ValueError("At least one observed native count is required")
    return torch.stack([error / count for error, count in grouped.values()]).mean()


def save_predictor(model: MolecularLocalization, destination, metadata: dict):
    """Save predictor-only state; metadata declares gene/grid/stain conventions."""
    required = {"gene_ids", "pixel_size_um", "stain_convention", "fitting_group_ids"}
    if not required <= metadata.keys() or len(metadata["gene_ids"]) != model.config.genes:
        raise ValueError("Provide ordered genes, pixel size, stain and fitting group IDs")
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict(),
                "metadata": metadata}, destination)


def load_predictor(source):
    """Reconstruct prediction using saved parameters/config, with no target object."""
    payload = torch.load(source, map_location="cpu", weights_only=True)
    dtype = next(iter(payload["state_dict"].values())).dtype
    model = MolecularLocalization(LocalizationConfig(**payload["config"])).to(dtype=dtype)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload["metadata"]


def fit_counts(model: MolecularLocalization, specimens: list[dict],
               steps: int = 100, learning_rate: float = 1e-3,
               objective: str = "grouped_masked_native_mse") -> list[float]:
    """Training-only seam; caller supplies fitting specimens and donor split.

    Each dict: image, tissue, spot_masks, counts, observed_mask [S,G], group_id,
    optional capture_efficiency. Default objective equally weights independent
    donor/source groups after pooling observed native-count entries within group.
    Poisson is an optional objective with the same group/observation masking.
    No validation selection or real-data fit is executed by the shipped demo.
    Save model.state_dict() plus dataclass config, gene order, image grid/scale,
    staining convention and training-specimen IDs for an actual deployment.
    """
    if not specimens:
        raise ValueError("At least one fitting specimen is required")
    if objective not in {"grouped_masked_native_mse", "poisson"}:
        raise ValueError("Choose grouped_masked_native_mse or poisson")
    for s in specimens:
        if bool((s["spot_masks"].sum(0) > 1 + 1e-6).any()):
            raise ValueError("Fitting requires disjoint acquired capture masks")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []
    for _ in range(steps):
        optimizer.zero_grad()
        predictions = [model(s["image"], s["tissue"], s["spot_masks"],
                             s.get("capture_efficiency", 1.0))["counts"] for s in specimens]
        observations = [s["counts"] for s in specimens]
        masks = [s["observed_mask"] for s in specimens]
        groups = [s["group_id"] for s in specimens]
        if objective == "grouped_masked_native_mse":
            loss = grouped_masked_count_mse(predictions, observations, masks, groups)
        else:
            grouped = {}
            for pred, obs, mask, group in zip(predictions, observations, masks, groups):
                valid = mask.bool()
                n = int(valid.sum())
                if n:
                    prior, count = grouped.get(group, (0, 0))
                    grouped[group] = (prior + count_loss(pred[valid], obs[valid]) * n, count + n)
            if not grouped:
                raise ValueError("At least one observed native count is required")
            loss = torch.stack([error / n for error, n in grouped.values()]).mean()
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def deterministic_demo() -> dict:
    """Invented algebraic/interface checks only; no accuracy/biology evidence."""
    torch.manual_seed(0)
    model = MolecularLocalization(LocalizationConfig(max_sources=1)).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.budget.bias.fill_(4)
        model.fraction.bias.fill_(3)
        model.capacity.bias.fill_(-3)
        model.program_direction.copy_(torch.tensor([3., -3.]))
        model.gene_logits.copy_(torch.tensor([[8., -8., -8.], [-8., 8., -8.]]))
    h = torch.ones(17, 17, 3, dtype=torch.float64) * .9
    h[8, 8] = torch.tensor([.1, .1, .3])
    h[6:11, 11:14] = .55  # unique nuclear maximum plus an H-derived rightward cue
    tissue = torch.ones(17, 17, dtype=torch.bool)
    masks = torch.zeros(3, 17, 17, dtype=torch.float64)
    masks[0, :, :8] = 1
    masks[1, :, 9:] = 1
    masks[2, 5:12, 5:12] = 1  # deliberately overlapping readout
    new = model(h, tissue, masks)
    old = model(h, tissue, masks, localization=False)
    rotated = model(torch.rot90(h, 1, (0, 1)), torch.rot90(tissue, 1, (0, 1)),
                    torch.rot90(masks, 1, (1, 2)))
    reflected = model(h.flip(1), tissue.flip(1), masks.flip(2))
    rotation_error = float((rotated["counts"] - new["counts"]).abs().max().detach())
    reflection_error = float((reflected["counts"] - new["counts"]).abs().max().detach())
    rotation_field_error = float((rotated["gene_field"] - torch.rot90(new["gene_field"], 1, (0, 1))).abs().max().detach())
    reflection_field_error = float((reflected["gene_field"] - new["gene_field"].flip(1)).abs().max().detach())
    centers = new["candidate_centers"]
    assert torch.equal(rotated["candidate_centers"], torch.stack((centers[:, 1], 16-centers[:, 0]), -1))
    assert torch.equal(reflected["candidate_centers"], torch.stack((16-centers[:, 0], centers[:, 1]), -1))
    assert rotation_error < 1e-12 and reflection_error < 1e-12
    assert rotation_field_error < 1e-12 and reflection_field_error < 1e-12
    symmetric_h = torch.full_like(h, .9)
    symmetric_h[8, 8] = h[8, 8]
    symmetric = model(symmetric_h, tissue, masks)
    assert torch.equal(symmetric["anatomical_axis_surrogate"], torch.zeros(1, 2, dtype=h.dtype))
    assert torch.equal(symmetric["program_targets"], symmetric["candidate_centers"][:, None].expand(-1, 2, -1))
    assert torch.equal(new["candidate_centers"], old["candidate_centers"])
    assert torch.equal(new["source_budgets"], old["source_budgets"])
    assert torch.equal(new["program_targets"], old["program_targets"])
    # Serialize only predictor state/config/metadata, discard the live reference
    # as an input to load_predictor, then query a different H image from bytes.
    archive = io.BytesIO()
    save_predictor(model, archive, {"gene_ids": ["g0", "g1", "g2"],
                   "pixel_size_um": 1.0, "stain_convention": "invented_RGB_0_1",
                   "fitting_group_ids": []})
    archive.seek(0)
    restored, metadata = load_predictor(archive)
    new_h = h.clone()
    new_h[4:7, 9:12] *= .8
    reload_error = float((restored(new_h, tissue, masks)["counts"] -
                          model(new_h, tissue, masks)["counts"]).abs().max().detach())
    assert reload_error == 0 and metadata["gene_ids"] == ["g0", "g1", "g2"]
    # Hand-computable example: birth at x=0, common target x=1, B=(8,4),
    # f=(3/4,1/2), C_target=4. A_target=(2,2/3), return=(6,10/3).
    hand_b = torch.tensor([[8., 4.]], dtype=torch.float64)
    hand_u = torch.tensor([[[0., 6.], [0., 2.]]], dtype=torch.float64)
    hand_a, hand_r = allocate_capacity(hand_u, torch.tensor([[[4., 4.]]]), hand_b)
    assert torch.allclose(hand_a[0, :, 1], torch.tensor([2., 2/3], dtype=torch.float64))
    assert torch.allclose(hand_r[0], torch.tensor([6., 10/3], dtype=torch.float64))
    assert torch.equal(hand_a.sum(-1) + hand_r, hand_b)
    # Group A has two errors 1 and 9, group B has one error 4: (5+4)/2=4.5.
    # A masked NaN must not enter either numerator or denominator.
    hand_mse = grouped_masked_count_mse(
        [torch.tensor([[1., 3., 99.]]), torch.tensor([[2.]])],
        [torch.tensor([[0., 0., float("nan")]]), torch.tensor([[0.]])],
        [torch.tensor([[True, True, False]]), torch.tensor([[True]])], ["A", "B"])
    assert float(hand_mse) == 4.5
    conservation = float((new["source_budgets"] - new["source_program_mass"]).abs().max())
    union_error = float((new["union_mass"] + new["outside_windows_mass"] - new["total_gene_mass"]).abs().max())
    overlap_error = float((new["counts"].sum(0) - new["union_mass"] - new["overlap_excess_mass"]).abs().max())
    # A common gene-independent blur cannot split initially identical gene fields
    # in opposite directions. Here gene 0 goes right and gene 1 goes left.
    directional = float(new["counts"][1, 0] - new["counts"][0, 0])
    assert conservation < 1e-10 and union_error < 1e-10 and overlap_error < 1e-10
    assert directional > .1 and new["counts"][0, 1] > new["counts"][1, 1]
    assert torch.allclose(old["gene_field"][..., 0], old["gene_field"][..., 1])
    subset = model(h, tissue, masks[:1])["counts"]
    assert torch.allclose(subset, new["counts"][:1])
    with torch.no_grad():
        saved_budget = model.budget.bias.clone()
        model.budget.bias[0] = torch.log(torch.expm1(4 * F.softplus(saved_budget[0])))
    competitor = model(h, tissue, masks)
    competition_drop = float((new["accepted_localized_mass"][0, 1] -
                              competitor["accepted_localized_mass"][0, 1]).detach())
    assert competition_drop > 0
    with torch.no_grad():
        model.budget.bias.copy_(saved_budget)
    # Superposition fails under shared finite capacity: doubling both budgets
    # preserves total mass scaling but less than doubles the bound component.
    before = new["accepted_localized_mass"].sum().detach()
    with torch.no_grad():
        b = F.softplus(model.budget.bias)
        model.budget.bias.copy_(torch.log(torch.expm1(2 * b)))
    doubled = model(h, tissue, masks)
    ratio = float(doubled["accepted_localized_mass"].sum().detach() / before)
    assert 1 < ratio < 2
    predicted = doubled["counts"][:2]
    observed = torch.ones_like(predicted)
    observed_mask = torch.ones_like(predicted, dtype=torch.bool)
    observed_mask[0, 2] = False
    loss = grouped_masked_count_mse([predicted], [observed], [observed_mask], ["invented_donor"])
    loss.backward()
    gradients = {name: float(p.grad.abs().sum()) for name, p in model.named_parameters()}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert gradients["program_direction"] > 0 and gradients["capacity.bias"] > 0
    assert gradients["direction.weight"] > 0 and gradients["fraction.weight"] > 0
    return {"status": "DETERMINISTIC_CONSTRUCTION_CHECKS_PASS", "seed": 0,
            "actual_training_steps": 0, "real_data_used": False,
            "default_objective": "grouped_masked_native_mse",
            "hand_grouped_masked_mse": float(hand_mse),
            "hand_capacity_target_accepted": hand_a[0, :, 1].tolist(),
            "hand_capacity_birth_returned": hand_r[0].tolist(),
            "saved_only_new_image_max_error": reload_error,
            "ablation_H_geometry_budgets_equal": True,
            "rotation_90_count_max_error": rotation_error,
            "reflection_count_max_error": reflection_error,
            "rotation_90_field_max_error": rotation_field_error,
            "reflection_field_max_error": reflection_field_error,
            "symmetric_H_directed_displacement": 0.0,
            "conservation_max_error": conservation, "union_max_error": union_error,
            "overlap_max_error": overlap_error,
            "gene0_right_minus_left": directional,
            "bound_mass_ratio_when_budgets_doubled": ratio,
            "program1_bound_mass_drop_when_program0_quadrupled": competition_drop,
            "count_loss_gradients_l1": gradients,
            "source_only_counts": old["counts"].detach().tolist(),
            "localized_counts": new["counts"].detach().tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo:
        print(json.dumps(deterministic_demo(), indent=2))
    else:
        parser.print_help()
