"""Fixed, lawful microdomain patch evidence; no image I/O or encoder acquisition.

Learned representations belong inside hierarchy.HierarchicalImagePrior. This
boundary must not be used to relabel native spot embeddings as patch evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
import torch
from torch import Tensor


@dataclass(frozen=True)
class EvidenceIdentity:
    scene_id: str
    coordinate_id: str
    feature_recipe_id: str
    extractor_id: str
    pretraining_id: str
    provenance: tuple[str, ...]
    feature_unit: str = "microdomain_patch"

    def validate(self) -> None:
        for key in ("scene_id", "coordinate_id", "feature_recipe_id", "extractor_id", "pretraining_id"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise ValueError(f"explicit evidence {key} required")
        if self.feature_unit != "microdomain_patch":
            raise ValueError("native spot descriptors are not microdomain patch evidence")
        if not isinstance(self.provenance, tuple) or not self.provenance or not all(
                isinstance(x, str) and x for x in self.provenance):
            raise ValueError("explicit immutable evidence provenance required")


@dataclass(frozen=True)
class FixedImageEvidence:
    values: Tensor
    token_weights: Tensor
    atom_ids: tuple[str, ...]
    identity: EvidenceIdentity

    def __post_init__(self) -> None:
        for key in ("values", "token_weights"):
            value = getattr(self, key)
            if not isinstance(value, Tensor) or value.requires_grad:
                raise ValueError("evidence tensors must be fixed")
            object.__setattr__(self, key, value.detach().clone())
        self.validate()

    def validate(self) -> None:
        self.identity.validate()
        x, w = self.values, self.token_weights
        if x.ndim != 3 or min(x.shape) < 1 or x.dtype not in (torch.float32, torch.float64):
            raise ValueError("evidence values require nonempty floating [A,T,F]")
        if w.shape != x.shape[:2] or w.dtype != x.dtype or w.device != x.device:
            raise ValueError("evidence token weight shape/dtype/device mismatch")
        if x.requires_grad or w.requires_grad or not bool(torch.isfinite(x).all()):
            raise ValueError("evidence values must remain fixed and finite")
        if not bool(torch.isfinite(w).all()) or not bool((w >= 0).all()) or not bool((w.sum(1) > 0).all()):
            raise ValueError("token weights must be nonnegative with positive atom totals")
        if not bool((x[w == 0] == 0).all()):
            raise ValueError("invalid token storage must be zero with weight zero")
        if not isinstance(self.atom_ids, tuple) or len(self.atom_ids) != x.shape[0] or len(set(self.atom_ids)) != len(self.atom_ids) or not all(isinstance(a, str) and a for a in self.atom_ids):
            raise ValueError("unique ordered atom IDs required")
