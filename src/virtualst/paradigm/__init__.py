"""Unified P1/P2/P3 Virtual Spatial Transcriptomics paradigm core.

Modules:
- observation_and_geometry: physical aperture integration, multi-platform conditional odds likelihood,
  and Schur-complement registration-profiled Fisher identifiability.
- alpha_balanced_field: strictly convex entropy-balanced regional gene-odds allocation field
  with implicit differentiation, exact parent-mass conservation, and zero-perturbation unseen-gene queries.
- beta_cell_niche_field: split-invariant cell-native & receiver-niche molecular response field
  with unresolved-tissue support and anchor-only denominator isolation.
"""

from . import alpha_balanced_field, beta_cell_niche_field, observation_and_geometry
from .alpha_balanced_field import NonlinearGeneQueryScorer

__all__ = [
    "observation_and_geometry",
    "alpha_balanced_field",
    "beta_cell_niche_field",
    "NonlinearGeneQueryScorer",
]
