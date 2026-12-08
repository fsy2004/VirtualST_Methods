"""Fixed-reference single-gene contrasts and exact source odds supervision."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from typing import Hashable

import torch
from torch import Tensor, nn

from ..paradigm.observation_and_geometry import UnifiedObservationLoss


@dataclass(frozen=True)
class ObservableSubspace:
    """Source-supported coefficient basis and ordered fixed anchor reference."""

    U: Tensor
    anchor_ids: tuple[Hashable, ...]
    anchor_weights: Tensor
    anchor_mean_raw: Tensor
    descriptor_metadata: dict


class ConditionalGeneRouter(nn.Module):
    """Decode each descriptor through a fixed-shape graph independent of queries.

    Bank IDs and descriptors are persisted. To query a new descriptor outside
    the bank, pass it via `descriptors=`. During fitting the anchor mean follows
    the current decoder (including any ridge prior) on the fixed source bank.
    Seal the trained reference with `freeze_reference()` to persist the final
    mean and freeze all routing weights after stage-2 fitting.
    """

    def __init__(self, gene_ids, gene_descriptors, subspace: ObservableSubspace, *, hidden_dim=64):
        super().__init__()
        bank = torch.as_tensor(gene_descriptors).detach().clone().contiguous()
        U = torch.as_tensor(subspace.U, device=bank.device, dtype=torch.float64).detach().clone().contiguous()
        weights = torch.as_tensor(subspace.anchor_weights, device=bank.device, dtype=torch.float64).detach().clone()
        mean = torch.as_tensor(subspace.anchor_mean_raw, device=bank.device, dtype=torch.float64).detach().clone()
        if (bank.ndim != 2 or not bank.is_floating_point() or not torch.isfinite(bank).all()
                or U.ndim != 2 or not U.size(0) or mean.shape != U.shape[:1] or not torch.isfinite(mean).all()
                or not torch.allclose(U.mT @ U, torch.eye(U.size(1), device=bank.device, dtype=U.dtype),
                                      rtol=0, atol=1e-7)):
            raise ValueError("Expected finite descriptors, an orthonormal basis, and one raw mean per coefficient")
        weight_sum = weights.sum()
        if (weights.shape != (len(subspace.anchor_ids),) or not (torch.isfinite(weights) & (weights >= 0)).all()
                or not (torch.isfinite(weight_sum) & (weight_sum > 0))):
            raise ValueError("Expected nonnegative anchor weights with a positive total")
        self.hypernetwork = nn.Sequential(nn.Linear(bank.size(1), hidden_dim), nn.SiLU(),
                                          nn.Linear(hidden_dim, U.size(0))).to(device=bank.device)
        self.register_buffer("descriptor_bank", bank)
        self.register_buffer("U", U)
        self.register_buffer("anchor_weights", weights / weight_sum)
        self.register_buffer("anchor_mean_raw", mean)
        self.register_buffer("_reference_frozen", torch.tensor(False, device=bank.device))
        self.register_buffer("prior_weight", None, persistent=False)
        self.register_buffer("prior_anchor_mean_desc", None, persistent=False)
        self.register_buffer("prior_scale", U.new_tensor(1.), persistent=False)
        self.register_buffer("residual_scale", U.new_tensor(1.), persistent=False)
        self.register_buffer("has_linear_prior", torch.zeros_like(self._reference_frozen), persistent=False)
        self.set_extra_state({"gene_ids": tuple(gene_ids), "anchor_ids": tuple(subspace.anchor_ids),
                              "descriptor_metadata": subspace.descriptor_metadata})
        self.register_load_state_dict_post_hook(self._restore_reference)

    def get_extra_state(self):
        state = {"gene_ids": self.gene_ids, "anchor_ids": self.anchor_ids,
                 "descriptor_metadata": deepcopy(self.descriptor_metadata)}
        # Keep legacy checkpoint keys and store the optional buffers together.
        if self.prior_weight is not None:
            state["linear_prior"] = (self.prior_weight, self.prior_anchor_mean_desc,
                                     self.prior_scale, self.residual_scale)
        return state

    def set_extra_state(self, state):
        self.gene_ids, self.anchor_ids = tuple(state["gene_ids"]), tuple(state["anchor_ids"])
        self.descriptor_metadata = deepcopy(state["descriptor_metadata"])
        self._gene_index = {gene: index for index, gene in enumerate(self.gene_ids)}
        if len(self._gene_index) != len(self.gene_ids) or len(self.gene_ids) != len(self.descriptor_bank):
            raise ValueError("Expected a unique identifier per descriptor row")
        if (len(set(self.anchor_ids)) != len(self.anchor_weights) or len(self.anchor_ids) != len(self.anchor_weights)
                or any(gene not in self._gene_index for gene in self.anchor_ids)):
            raise ValueError("Anchors must be unique, ordered IDs in the descriptor bank")
        self._anchor_positions = tuple(self._gene_index[gene] for gene in self.anchor_ids)
        prior = state.get("linear_prior")
        if prior is None:
            self.prior_weight = self.prior_anchor_mean_desc = None
            self.prior_scale.fill_(1.)
            self.residual_scale.fill_(1.)
            self.has_linear_prior.fill_(False)
        else:
            self._install_linear_prior(*prior)

    @torch.no_grad()
    def set_linear_prior(self, weight_matrix, anchor_desc_mean, *, prior_scale=1.0, residual_scale=1.0):
        """Install frozen [descriptor, coefficient] ridge weights and source centering."""
        self._install_linear_prior(weight_matrix, anchor_desc_mean, prior_scale, residual_scale)
        if self._reference_frozen:
            self.anchor_mean_raw.copy_(self._fit_anchor_mean())

    def _install_linear_prior(self, weight_matrix, anchor_desc_mean, prior_scale, residual_scale):
        weight = torch.as_tensor(weight_matrix, device=self.U.device, dtype=torch.float64)
        mean = torch.as_tensor(anchor_desc_mean, device=self.U.device, dtype=torch.float64)
        prior_scale, residual_scale = float(prior_scale), float(residual_scale)
        width = self.descriptor_bank.size(1)
        if (weight.shape != (width, self.U.size(0)) or mean.shape != (width,)
                or not torch.isfinite(weight).all() or not torch.isfinite(mean).all()
                or not all(isfinite(s) and s >= 0 for s in (prior_scale, residual_scale))):
            raise ValueError("Expected finite ridge weights, source descriptor mean and nonnegative scales")
        self.prior_weight = weight.detach().clone(memory_format=torch.contiguous_format)
        self.prior_anchor_mean_desc = mean.detach().clone(memory_format=torch.contiguous_format)
        self.prior_scale = weight.new_tensor(prior_scale)
        self.residual_scale = weight.new_tensor(residual_scale)
        self.has_linear_prior.fill_(True)

    def _restore_reference(self, module, incompatible_keys):
        self.hypernetwork.requires_grad_(not bool(self._reference_frozen))

    def _raw(self, descriptor):
        ref = self.hypernetwork[0].weight
        with torch.autocast(device_type=ref.device.type, enabled=False):
            # Give every gene the same shape and storage alignment for BLAS.
            row = descriptor.clone(memory_format=torch.contiguous_format)
            res = self.hypernetwork(row.to(ref)).double()
            # A materialized weight is the flag's equivalent without a GPU sync.
            if self.prior_weight is None:
                return res
            prior = (row.double() - self.prior_anchor_mean_desc.double()) @ self.prior_weight.double()
            return self.prior_scale * prior + self.residual_scale * res

    def _fit_anchor_mean(self):
        raw = torch.stack([self._raw(self.descriptor_bank[i]) for i in self._anchor_positions])
        return self.anchor_weights.double() @ raw

    @torch.no_grad()
    def freeze_reference(self):
        if not self._reference_frozen:
            self.anchor_mean_raw.copy_(self._fit_anchor_mean())
            self._reference_frozen.fill_(True)
            self.hypernetwork.requires_grad_(False).zero_grad(set_to_none=True)

    def reference_state(self):
        mean = self.anchor_mean_raw if self._reference_frozen else self._fit_anchor_mean()
        return ObservableSubspace(self.U.detach().clone(), self.anchor_ids, self.anchor_weights.detach().clone(),
                                  mean.detach().clone(), deepcopy(self.descriptor_metadata))

    def coefficients(self, gene_ids=None, *, descriptors=None):
        """Return [gene, coefficient] FP64 contrasts in the query's supplied order."""
        if (gene_ids is None) == (descriptors is None):
            raise ValueError("Supply either ordered gene IDs or descriptors")
        bank = self.descriptor_bank
        if descriptors is None:
            indices = torch.tensor([self._gene_index[g] for g in gene_ids], device=bank.device, dtype=torch.long)
            descriptors = bank.index_select(0, indices)
        else:
            descriptors = torch.as_tensor(descriptors, device=bank.device)
            if descriptors.ndim != 2 or descriptors.size(1) != bank.size(1) or not torch.isfinite(descriptors).all():
                raise ValueError("Expected finite descriptors with the frozen descriptor width")
        U = self.U.double().contiguous()
        if not len(descriptors):
            return U.new_empty((0, U.size(0)))
        mean = self.anchor_mean_raw.double() if self._reference_frozen else self._fit_anchor_mean()
        return torch.stack([U @ (U.mT @ (self._raw(row) - mean)) for row in descriptors])

    def forward(self, Phi_R, w_R, gene_ids=None, *, descriptors=None):
        """Map [parent, cell, coefficient] basis to [parent, cell, gene].

        A single parent's [cell, coefficient] basis is also supported. Do every
        spatial contraction and DC reduction with the same shape per gene.
        """
        coefficient = self.coefficients(gene_ids, descriptors=descriptors)
        phi = torch.as_tensor(Phi_R, device=coefficient.device, dtype=torch.float64).contiguous()
        area = torch.as_tensor(w_R, device=coefficient.device, dtype=torch.float64).contiguous()
        if (phi.ndim not in (2, 3) or phi.shape[:-1] != area.shape or not area.size(-1)
                or phi.size(-1) != coefficient.size(-1) or not (torch.isfinite(area) & (area > 0)).all()):
            raise ValueError("Expected matched spatial basis and positive physical areas per parent")
        if not len(coefficient):
            return phi.new_empty((*area.shape, 0))
        weight = area / area.sum(-1, keepdim=True)
        flat = phi.flatten(0, -2)
        columns = []
        for gene in coefficient:
            raw = (flat @ gene.clone(memory_format=torch.contiguous_format)).reshape(area.shape)
            columns.append(raw - (raw * weight).sum(-1, keepdim=True))
        return torch.stack(columns, dim=-1)


def conditional_contrast_loss(counts, contrast=None, *, cell_pairs=None, gene_pairs=None,
                              integrated=None, donor_ids=None):
    """Stage-2 NLL on informative fixed-margin source tables.

    Pass `contrast` as [..., 2, 2] in table order, or a [cells, genes] matrix
    with explicit [..., 2] ordered cell/gene pairs. For multi-cell apertures
    pass `integrated` means built with a frozen budget. The cell-level path
    uses contrasts directly, cancelling all multiplicative row/column factors
    before floating-point computation.
    """
    if (contrast is None) == (integrated is None):
        raise ValueError("Supply cell contrasts or positive integrated means")
    if integrated is not None:
        if cell_pairs is not None or gene_pairs is not None:
            raise ValueError("Integrated means already follow the table order")
        odds = UnifiedObservationLoss.conditional_odds(counts, integrated=integrated)
    else:
        if cell_pairs is not None or gene_pairs is not None:
            if cell_pairs is None or gene_pairs is None or contrast.ndim != 2:
                raise ValueError("Provide both pair indices and a [cell, gene] contrast matrix")
            cells = torch.as_tensor(cell_pairs, device=contrast.device)
            genes = torch.as_tensor(gene_pairs, device=contrast.device)
            if (cells.shape != genes.shape or cells.shape[-1:] != (2,)
                    or cells.dtype not in (torch.int32, torch.int64) or genes.dtype not in (torch.int32, torch.int64)
                    or not ((cells >= 0) & (cells < contrast.size(0))).all()
                    or not ((genes >= 0) & (genes < contrast.size(1))).all()):
                raise ValueError("Expected in-range ordered integer cell and gene pairs")
            contrast = contrast[cells[..., :, None], genes[..., None, :]]
        if contrast.shape[-2:] != (2, 2):
            raise ValueError("Contrast tables must end in [2, 2]")
        first, second = contrast.double().unbind(-1)
        difference = first - second
        omega = difference[..., 0] - difference[..., 1]
        odds = UnifiedObservationLoss.conditional_odds(counts, log_odds=omega)
    if donor_ids is not None:
        return UnifiedObservationLoss.donor_mean(odds.nll, donor_ids, odds.valid)
    return odds.nll.sum() / odds.valid.sum().clamp_min(1)
