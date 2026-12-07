"""Unified P1/P2/P3 Virtual Spatial Transcriptomics paradigm core.

Modules:
- observation_and_geometry: physical aperture integration, multi-platform conditional odds likelihood,
  and Schur-complement registration-profiled Fisher identifiability.
- alpha_balanced_field: strictly convex entropy-balanced regional gene-odds allocation field
  with implicit differentiation, exact parent-mass conservation, and zero-perturbation unseen-gene queries.
- beta_cell_niche_field: split-invariant cell-native & receiver-niche molecular response field
  with unresolved-tissue support and anchor-only denominator isolation.
- multiscale_bilateral_field: morphology-weighted macro and detail fields with
  descriptor queries and a protected fine-to-coarse root.
"""

from . import alpha_balanced_field, beta_cell_niche_field, multiscale_bilateral_field, observation_and_geometry
from .alpha_balanced_field import BalancedAllocationField, NonlinearGeneQueryScorer, ResidualGeneQueryScorer
from .alpha_balanced_field import (
    budget_kl_penalty,
    calibrate_allocation_hyperparams,
    calibrate_allocation_temperature,
    prior_child_area_from_logits,
    solve_balanced_prices_packed,
)
from .multiscale_bilateral_field import (
    BilateralMultiscaleGeneField,
    ProtectedFineToCoarseRoot,
    build_physical_bilateral_kernel,
)

__all__ = [
    "observation_and_geometry",
    "alpha_balanced_field",
    "beta_cell_niche_field",
    "multiscale_bilateral_field",
    "BalancedAllocationField",
    "NonlinearGeneQueryScorer",
    "ResidualGeneQueryScorer",
    "BilateralMultiscaleGeneField",
    "ProtectedFineToCoarseRoot",
    "build_physical_bilateral_kernel",
    "budget_kl_penalty",
    "calibrate_allocation_hyperparams",
    "calibrate_allocation_temperature",
    "prior_child_area_from_logits",
    "solve_balanced_prices_packed",
]
