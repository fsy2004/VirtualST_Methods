"""Strict atomic H/support/count contracts for the new constructed learner.

``patient_id`` is the caller's conservative patient/alias-group identifier.  The
contract cannot infer undisclosed aliases from image or molecular measurements.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


_FLOAT_DTYPES = (torch.float32, torch.float64)


def _identifier(value: object, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a nonempty, already-trimmed string")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{name} cannot contain control characters")
    return value


def _ids(values: Sequence[str], length: int, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of identifiers")
    result = tuple(_identifier(value, name) for value in values)
    if len(result) != length or len(set(result)) != length:
        raise ValueError(f"{name} must contain {length} unique identifiers")
    return result


def _floating(tensor: object, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor) or tensor.dtype not in _FLOAT_DTYPES:
        raise TypeError(f"{name} must be a float32 or float64 Torch tensor")
    return tensor


@dataclass(frozen=True)
class AtomicCase:
    """One case with fixed sparse W, graph-preserving H and optional native Y.

    ``feature_identity`` names the shared base-feature recipe/basis, not a hash
    of a case's feature values. Float32/float64 feature, fixed-weight and count dtypes may differ on the same
    device.  COO indices are int64; all observed targets are integer-valued native
    counts, while missing targets are exactly NaN paired with ``observed=False``.
    """

    case_id: str
    patient_id: str
    features: torch.Tensor
    row: torch.Tensor
    col: torch.Tensor
    weight: torch.Tensor
    n_supports: int
    targets: torch.Tensor | None = None
    observed: torch.Tensor | None = None
    support_ids: Sequence[str] | None = None
    feature_identity: str = "declared"
    measurement_id: str | None = None
    derived_observation: bool = False

    def __post_init__(self) -> None:
        _identifier(self.case_id, "case_id")
        _identifier(self.patient_id, "patient_id")
        _identifier(self.feature_identity, "feature_identity")
        measurement_id = self.case_id if self.measurement_id is None else self.measurement_id
        object.__setattr__(self, "measurement_id", _identifier(measurement_id, "measurement_id"))
        if type(self.derived_observation) is not bool:
            raise TypeError("derived_observation must be bool")
        features = _floating(self.features, "features")
        if features.ndim != 2 or min(features.shape) <= 0 or not bool(torch.isfinite(features).all()):
            raise ValueError("features must be finite nonempty [J,D]")
        if type(self.n_supports) is not int or self.n_supports <= 0:
            raise ValueError("n_supports must be a positive integer")
        weight = _floating(self.weight, "weight")
        if weight.requires_grad:
            raise ValueError("W must be fixed: weight cannot require gradients")
        for name, index in (("row", self.row), ("col", self.col)):
            if not isinstance(index, torch.Tensor) or index.dtype != torch.int64 or index.ndim != 1:
                raise TypeError(f"{name} must be an int64 vector")
            if index.device != features.device:
                raise ValueError("all case tensors must share one device")
        if weight.ndim != 1 or weight.numel() == 0 or weight.shape != self.row.shape or weight.shape != self.col.shape:
            raise ValueError("row, col and weight must be nonempty equal-length COO vectors")
        if weight.device != features.device:
            raise ValueError("all case tensors must share one device")
        if not bool(torch.isfinite(weight).all()) or bool((weight < 0).any()):
            raise ValueError("W weights must be finite and nonnegative")
        if bool((self.row < 0).any()) or bool((self.row >= self.n_supports).any()):
            raise ValueError("COO row index outside n_supports")
        if bool((self.col < 0).any()) or bool((self.col >= features.shape[0]).any()):
            raise ValueError("COO col index outside features")
        # Own the fixed sparse operator; features deliberately retain their graph.
        object.__setattr__(self, "row", self.row.detach().clone())
        object.__setattr__(self, "col", self.col.detach().clone())
        object.__setattr__(self, "weight", weight.detach().clone())
        mass = self.row_mass
        if not bool(torch.isfinite(mass).all()) or bool((mass <= 0).any()):
            raise ValueError("every support row must have finite positive W mass")
        support_ids = tuple(f"{self.case_id}:{index}" for index in range(self.n_supports)) if self.support_ids is None else self.support_ids
        object.__setattr__(self, "support_ids", _ids(support_ids, self.n_supports, "support_ids"))
        if (self.targets is None) != (self.observed is None):
            raise ValueError("targets and observed must be jointly present or absent")
        if self.targets is not None:
            targets = _floating(self.targets, "targets")
            observed = self.observed
            if targets.ndim != 2 or targets.shape[0] != self.n_supports or targets.shape[1] <= 0:
                raise ValueError("targets must have shape [n_supports,G] with G positive")
            if not isinstance(observed, torch.Tensor) or observed.dtype != torch.bool or observed.shape != targets.shape:
                raise TypeError("observed must be a bool tensor matching targets")
            if targets.device != features.device or observed.device != features.device:
                raise ValueError("all case tensors must share one device")
            if targets.requires_grad:
                raise ValueError("count targets must be fixed observations")
            if not bool(torch.isnan(targets).eq(~observed).all()):
                raise ValueError("missing counts must be exactly NaN/False; observed zeros are valid")
            counts = targets[observed]
            if not bool(torch.isfinite(counts).all()) or bool((counts < 0).any()) or not bool(counts.eq(counts.round()).all()):
                raise ValueError("observed counts must be finite nonnegative integers")

    @property
    def row_mass(self) -> torch.Tensor:
        return self.weight.new_zeros(self.n_supports).index_add(0, self.row, self.weight)

    def aggregate(self, values: torch.Tensor) -> torch.Tensor:
        """Compute W@values without constructing dense W or detaching values."""
        values = _floating(values, "values")
        if values.ndim < 1 or values.shape[0] != self.features.shape[0]:
            raise ValueError("values first axis must equal the atomic feature count")
        if values.device != self.features.device:
            raise ValueError("aggregate values must share the case device")
        selected = values.index_select(0, self.col)
        weights = self.weight.to(dtype=values.dtype).reshape((-1,) + (1,) * (values.ndim - 1))
        return values.new_zeros((self.n_supports,) + tuple(values.shape[1:])).index_add(0, self.row, weights * selected)

    def without_truth(self) -> AtomicCase:
        return AtomicCase(
            self.case_id, self.patient_id, self.features, self.row, self.col, self.weight,
            self.n_supports, support_ids=self.support_ids, feature_identity=self.feature_identity,
            measurement_id=self.measurement_id, derived_observation=self.derived_observation,
        )


# Explicit alias for callers using the Torch qualifier in construction notes.
AtomicCaseTorch = AtomicCase


def validate_cases(cases: Iterable[AtomicCase], require_truth: bool = False) -> tuple[AtomicCase, ...]:
    """Validate an independent-factor boundary; all-missing cases are permitted."""
    result = tuple(cases)
    if not result or not all(isinstance(case, AtomicCase) for case in result):
        raise ValueError("cases must be a nonempty sequence of AtomicCase objects")
    if len({case.case_id for case in result}) != len(result):
        raise ValueError("case_ids must be unique within a fitting boundary")
    if len({case.measurement_id for case in result}) != len(result):
        raise ValueError("duplicate measurement origins cannot be independent count factors")
    if any(case.derived_observation for case in result):
        raise ValueError("derived/duplicate aggregates cannot be independent count factors")
    anchor = result[0]
    truth_contract: tuple[int, torch.dtype] | None = None
    for case in result:
        if case.features.shape[1] != anchor.features.shape[1] or case.features.dtype != anchor.features.dtype or case.features.device != anchor.features.device:
            raise ValueError("cases must share feature width, feature dtype and device")
        if case.feature_identity != anchor.feature_identity:
            raise ValueError("cases must share one declared base-feature recipe/basis identity")
        if require_truth and case.targets is None:
            raise ValueError("training/reference cases require native targets and observed mask")
        if case.targets is not None:
            contract = (case.targets.shape[1], case.targets.dtype)
            if truth_contract is None:
                truth_contract = contract
            elif contract != truth_contract:
                raise ValueError("truth-bearing cases must share gene width and target dtype")
    return result
