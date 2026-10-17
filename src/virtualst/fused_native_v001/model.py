"""H-only native means and bounded normalized-lognormal loading fields.

Reference rows are patient-excluded *before* the bank supplies its fitted
normalization. Retrieval averages dimensionless values with a per-gene mask;
learned image keys are always recomputed from the saved, unprojected keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any, Iterator, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Fields:
    """Atomic fields; reference contributions are actual final field changes."""

    m: Tensor
    L: Tensor
    gate: Tensor
    reference_contribution: Tensor
    reference_loading_contribution: Tensor

    def __iter__(self) -> Iterator[Tensor]:
        yield self.m
        yield self.L


def _dtype(value: torch.dtype | str) -> torch.dtype:
    if isinstance(value, str):
        value = {"float64": torch.float64, "float32": torch.float32}.get(value)
    if value not in (torch.float64, torch.float32):
        raise ValueError("dtype must be float32 or float64 (Torch dtype or name)")
    return value


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class FusionModel(nn.Module):
    """A low-rank mean, shrinkable gene residual and fully gated reference path.

    ``m`` has native count-per-support-weight units. ``L`` parametrizes a
    normalized-lognormal intensity, not a rank-q observed-count covariance.
    No case truth, variational state or random simulation enters prediction.
    """

    positive_floor = 1e-8

    def __init__(
        self,
        input_dim: int,
        gene_ids: Sequence[str],
        hidden: int = 32,
        shared_rank: int = 8,
        latent_dim: int = 2,
        seed: int = 20261017,
        *,
        loading_cap: float = 1.0,
        loading_init: float = 0.01,
        reference_cap: float = 2.0,
        dtype: torch.dtype | str = torch.float64,
        reference_quality_features: tuple[str, str] | list[str] = ("max_cosine", "normalized_entropy"),
    ) -> None:
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "input_dim")
        self.hidden = _positive_integer(hidden, "hidden")
        self.shared_rank = _positive_integer(shared_rank, "shared_rank")
        self.latent_dim = _positive_integer(latent_dim, "latent_dim")
        if isinstance(gene_ids, (str, bytes)):
            raise ValueError("gene_ids must be an ordered sequence of unique IDs")
        self.gene_ids = tuple(gene_ids)
        if not self.gene_ids or any(
            not isinstance(g, str) or not g or g.strip() != g for g in self.gene_ids
        ) or len(set(self.gene_ids)) != len(self.gene_ids):
            raise ValueError("gene_ids must be nonempty, unique, stripped strings")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        self.seed = seed
        # This is a declared shared feature basis/recipe ID, never a case's
        # feature-content hash. Training/persistence set and save it explicitly.
        self.expected_feature_identity: str | None = None
        # Saved control state: an explicitly enabled call cannot reactivate a
        # reference branch that was disabled during fitting/deployment export.
        self.reference_enabled: bool = True
        # Label/control metadata only; fitting sets this to whether gamma > 0.
        self.joint_training_enabled: bool = False
        fixed_quality_features = ("max_cosine", "normalized_entropy")
        if not isinstance(reference_quality_features, (tuple, list)) or tuple(reference_quality_features) != fixed_quality_features:
            raise ValueError("reference_quality_features must be ('max_cosine', 'normalized_entropy')")
        self.reference_quality_features = fixed_quality_features
        for name, value, allow_zero in (
            ("loading_cap", loading_cap, False),
            ("loading_init", loading_init, True),
            ("reference_cap", reference_cap, True),
        ):
            if isinstance(value, bool) or not math.isfinite(float(value)) or (
                float(value) < 0 if allow_zero else float(value) <= 0
            ):
                raise ValueError(f"{name} has an invalid value")
            setattr(self, name, float(value))
        parameter_dtype = _dtype(dtype)
        g = len(self.gene_ids)
        # Module construction also consumes RNG; isolate it as well as the
        # explicit final-layer initialization from the caller's RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.image_adapter = nn.Linear(self.input_dim, self.hidden, dtype=parameter_dtype)
            self.shared_programs = nn.Linear(self.hidden, self.shared_rank, dtype=parameter_dtype)
            self.shared_mean_factor = nn.Parameter(torch.empty(self.shared_rank, g, dtype=parameter_dtype))
            self.mean_bias = nn.Parameter(torch.zeros(g, dtype=parameter_dtype))
            self.gene_residual = nn.Linear(self.hidden, g, dtype=parameter_dtype)
            self.residual_logit = nn.Parameter(torch.full((g,), -2.0, dtype=parameter_dtype))
            self.key_projection = nn.Linear(self.input_dim, self.hidden, bias=False, dtype=parameter_dtype)
            self.reference_gate = nn.Linear(self.hidden + 2, 1, dtype=parameter_dtype)
            self.reference_mean_weight = nn.Parameter(torch.empty(g, dtype=parameter_dtype))
            self.reference_mean_bias = nn.Parameter(torch.zeros(g, dtype=parameter_dtype))
            self.loading_head = nn.Linear(self.hidden, g * self.latent_dim, dtype=parameter_dtype)
            self.reference_loading_weight = nn.Parameter(torch.empty(g, self.latent_dim, dtype=parameter_dtype))
            self.reference_loading_bias = nn.Parameter(torch.empty(g, self.latent_dim, dtype=parameter_dtype))
            nn.init.normal_(self.shared_mean_factor, std=1.0 / math.sqrt(self.shared_rank))
            nn.init.zeros_(self.gene_residual.weight)
            nn.init.zeros_(self.gene_residual.bias)
            nn.init.zeros_(self.reference_gate.weight)
            nn.init.zeros_(self.reference_gate.bias)
            nn.init.normal_(self.reference_mean_weight, std=0.01)
            for p in self.loading_parameters():
                if self.loading_init == 0:
                    nn.init.zeros_(p)
                else:
                    nn.init.normal_(p, std=self.loading_init)

    def config(self) -> dict[str, Any]:
        """JSON-compatible constructor arguments; state lives in state_dict."""
        return {
            "input_dim": self.input_dim,
            "gene_ids": list(self.gene_ids),
            "hidden": self.hidden,
            "shared_rank": self.shared_rank,
            "latent_dim": self.latent_dim,
            "seed": self.seed,
            "loading_cap": self.loading_cap,
            "loading_init": self.loading_init,
            "reference_cap": self.reference_cap,
            "dtype": str(self.mean_bias.dtype).removeprefix("torch."),
            "reference_quality_features": list(self.reference_quality_features),
        }

    def loading_parameters(self) -> Iterator[nn.Parameter]:
        """All L0/L1 parameters, including both final biases, for comparators."""
        yield from self.loading_head.parameters()
        yield self.reference_loading_weight
        yield self.reference_loading_bias

    @torch.no_grad()
    def initialize_mean(self, gene_means: Tensor, *, epsilon: float = 0.01) -> dict[str, Any]:
        """Set a common fitting-only mean, without changing seeded loadings.

        Epsilon is solely an initialization offset. It never modifies targets,
        scoring, the likelihood or the support operator. Softplus inversion has
        the usual floating point reconstruction error.
        """
        if not isinstance(gene_means, Tensor) or gene_means.shape != (len(self.gene_ids),):
            raise ValueError("gene_means must be a tensor with one value per gene")
        if not gene_means.is_floating_point() or not bool(torch.isfinite(gene_means).all()):
            raise ValueError("gene_means must be finite floating point values")
        if bool((gene_means < 0).any()):
            raise ValueError("gene_means must be nonnegative")
        if isinstance(epsilon, bool) or not math.isfinite(float(epsilon)) or epsilon <= 0:
            raise ValueError("initialization epsilon must be finite and positive")
        q = gene_means.to(device=self.mean_bias.device, dtype=self.mean_bias.dtype) + float(epsilon)
        if not bool(torch.isfinite(q).all()) or bool((q <= self.positive_floor).any()):
            raise ValueError("initialized means must be finite and exceed the positive floor")
        shifted = q - self.positive_floor
        self.mean_bias.copy_(shifted + torch.log(-torch.expm1(-shifted)))
        self.shared_mean_factor.zero_()
        self.gene_residual.weight.zero_()
        self.gene_residual.bias.zero_()
        self.reference_mean_weight.zero_()
        self.reference_mean_bias.zero_()
        q_bytes = q.detach().cpu().contiguous().numpy().tobytes()
        return {
            "policy": "fit_only_gene_means_plus_epsilon_softplus_inverse",
            "epsilonOnlyInitialization": True,
            "epsilon": float(epsilon),
            "positive_floor": self.positive_floor,
            "q": q.detach().cpu().tolist(),
            "q_sha256": hashlib.sha256(q_bytes).hexdigest(),
            "loading_parameters_unchanged": True,
        }

    def _hidden(self, case: Any) -> tuple[Tensor, Tensor]:
        # Only the H side of the case is read. The cast remains differentiable
        # across the actual float32 encoder -> float64 small-head boundary.
        if self.expected_feature_identity is not None and case.feature_identity != self.expected_feature_identity:
            raise ValueError("query feature_identity does not match the fitted feature basis")
        h = case.features
        if not isinstance(h, Tensor) or h.ndim != 2 or h.shape[1] != self.input_dim:
            raise ValueError("case.features must have shape [J,input_dim]")
        if not h.is_floating_point() or h.shape[0] < 1 or not bool(torch.isfinite(h).all()):
            raise ValueError("case.features must be finite nonempty floating point values")
        h = h.to(device=self.mean_bias.device, dtype=self.mean_bias.dtype)
        if not bool(torch.isfinite(h).all()):
            raise ValueError("case.features cannot be represented in the model dtype")
        return h, torch.tanh(self.image_adapter(h))

    def _retrieved(self, h: Tensor, view: Any) -> tuple[Tensor, Tensor, Tensor]:
        keys = view.base_keys.to(device=h.device, dtype=h.dtype)
        values = view.values.to(device=h.device, dtype=h.dtype)
        mask = view.value_mask.to(device=h.device)
        scale = view.gene_scale.to(device=h.device, dtype=h.dtype)
        g = len(self.gene_ids)
        if keys.ndim != 2 or keys.shape[1] != self.input_dim:
            raise ValueError("bank base keys have incompatible feature shape")
        if values.shape != (keys.shape[0], g) or mask.shape != values.shape or mask.dtype != torch.bool:
            raise ValueError("bank values/mask have incompatible gene shape")
        if scale.shape != (g,) or not bool(torch.isfinite(scale).all()) or bool((scale <= 0).any()):
            raise ValueError("bank gene_scale must be finite and positive")
        if not bool(torch.isfinite(keys).all()) or not bool(torch.isfinite(values).all()):
            raise ValueError("bank keys/values must be finite")
        # No projected-key cache: both query and bank projections use the
        # current parameters in this call and retain their autograd paths.
        query_keys = F.normalize(self.key_projection(h), dim=1, eps=1e-12)
        current_keys = F.normalize(self.key_projection(keys), dim=1, eps=1e-12)
        cosine = (query_keys @ current_keys.T).clamp(-1.0, 1.0)
        similarity = math.sqrt(self.hidden) * cosine
        log_weights = torch.log_softmax(similarity, dim=1)
        weights = torch.softmax(similarity, dim=1)
        max_cosine = cosine.max(dim=1).values
        if keys.shape[0] == 1:
            normalized_entropy = torch.zeros_like(max_cosine)
        else:
            normalized_entropy = (-(weights * log_weights).sum(dim=1) / math.log(keys.shape[0])).clamp(0.0, 1.0)
        quality = torch.stack((max_cosine, normalized_entropy), dim=1)
        denominator = weights @ mask.to(h.dtype)
        numerator = weights @ torch.where(mask, values, torch.zeros_like(values))
        retrieved = numerator / denominator.clamp_min(torch.finfo(h.dtype).tiny)
        supported = denominator > 0
        retrieved = torch.where(supported, retrieved, torch.zeros_like(retrieved))
        # Values were normalized within the permitted fitting boundary. Restore
        # units only after per-gene dimensionless retrieval, never average raw Y.
        reference_input = torch.log1p(scale * (1.0 + retrieved).clamp_min(0.0))
        return reference_input, supported, quality

    def fields(
        self,
        case: Any,
        bank: Any = None,
        *,
        exclude_patient: str | None = None,
        reference_enabled: bool = True,
    ) -> Fields:
        h, hidden = self._hidden(case)
        shared_logits = self.shared_programs(hidden) @ self.shared_mean_factor + self.mean_bias
        residual = torch.sigmoid(self.residual_logit) * self.gene_residual(hidden)
        logits = shared_logits + residual
        m0 = F.softplus(logits) + self.positive_floor
        loading0 = self.loading_head(hidden).reshape(h.shape[0], len(self.gene_ids), self.latent_dim)
        L0 = self.loading_cap * torch.tanh(loading0)
        zero_mean = torch.zeros_like(m0)
        zero_loading = torch.zeros_like(L0)
        zero_gate = h.new_zeros((h.shape[0], 1))
        fallback = Fields(m0, L0, zero_gate, zero_mean, zero_loading)
        # Disabled means no access whatsoever to the bank, including metadata.
        if not reference_enabled or not self.reference_enabled or bank is None:
            return fallback
        if tuple(bank.gene_ids) != self.gene_ids:
            raise ValueError("bank gene_ids must match model order exactly")
        patient = case.patient_id if exclude_patient is None else exclude_patient
        view = bank.view(exclude_patient=patient)
        if view.base_keys.shape[0] == 0:
            return fallback
        reference_input, supported, quality = self._retrieved(h, view)
        if not bool(supported.any()):
            return fallback
        gate = torch.sigmoid(self.reference_gate(torch.cat((hidden, quality), dim=1)))
        mean_correction = gate * self.reference_cap * torch.tanh(
            reference_input * self.reference_mean_weight + self.reference_mean_bias
        )
        mean_correction = torch.where(supported, mean_correction, torch.zeros_like(mean_correction))
        loading_correction = gate.unsqueeze(-1) * self.reference_cap * torch.tanh(
            reference_input.unsqueeze(-1) * self.reference_loading_weight + self.reference_loading_bias
        )
        loading_correction = torch.where(supported.unsqueeze(-1), loading_correction, torch.zeros_like(loading_correction))
        m = F.softplus(logits + mean_correction) + self.positive_floor
        L = self.loading_cap * torch.tanh(loading0 + loading_correction)
        return Fields(m, L, gate, m - m0, L - L0)

    def predict_mean(
        self,
        case: Any,
        bank: Any = None,
        *,
        exclude_patient: str | None = None,
        reference_enabled: bool = True,
    ) -> Tensor:
        """Return exactly W@m; never draw counts or read RNA/posterior state."""
        return case.aggregate(self.fields(
            case, bank, exclude_patient=exclude_patient, reference_enabled=reference_enabled
        ).m)

    def sample_counts(
        self,
        case: Any,
        bank: Any = None,
        *,
        n_samples: int = 1,
        generator: torch.Generator | None = None,
        reference_enabled: bool = True,
    ) -> dict[str, Any]:
        """Model-generated shared-Z lognormal intensities and conditional counts."""
        _positive_integer(n_samples, "n_samples")
        fields = self.fields(case, bank, reference_enabled=reference_enabled)
        z = torch.randn(
            n_samples, self.latent_dim, dtype=fields.m.dtype,
            device=fields.m.device, generator=generator,
        )
        log_ratio = torch.einsum("jgq,sq->sjg", fields.L, z) - 0.5 * fields.L.square().sum(-1)
        intensity = fields.m.unsqueeze(0) * torch.exp(log_ratio)
        rates = torch.stack([case.aggregate(value) for value in intensity])
        return {
            "counts": torch.poisson(rates, generator=generator),
            "rates": rates,
            "latent": z,
            "label": "model_generated_normalized_lognormal_poisson_counts",
        }

    def regularization(
        self,
        fields: Fields,
        *,
        residual: float = 0.0,
        reference: float = 0.0,
        adapter: float = 0.0,
        loadings: float = 0.0,
    ) -> Tensor:
        """Declared mean-square penalties, including actual gated field changes."""
        for name, coefficient in (("residual", residual), ("reference", reference), ("adapter", adapter), ("loadings", loadings)):
            if isinstance(coefficient, bool) or not math.isfinite(float(coefficient)) or coefficient < 0:
                raise ValueError(f"{name} penalty must be finite and nonnegative")
        shrinkage = torch.sigmoid(self.residual_logit)
        residual_penalty = (self.gene_residual.weight * shrinkage[:, None]).square().mean()
        residual_penalty = residual_penalty + (self.gene_residual.bias * shrinkage).square().mean()
        reference_penalty = fields.reference_contribution.square().mean()
        reference_penalty = reference_penalty + fields.reference_loading_contribution.square().mean()
        adapter_penalty = self.image_adapter.weight.square().mean() + self.image_adapter.bias.square().mean()
        return (
            float(residual) * residual_penalty
            + float(reference) * reference_penalty
            + float(adapter) * adapter_penalty
            + float(loadings) * fields.L.square().mean()
        )
