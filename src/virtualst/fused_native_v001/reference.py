"""Fit-boundary reference banks with complete patient-excluded normalization.

Only normalized dimensionless values and H-derived base keys are retained.  A
known fitting patient's excluded view has its own transform learned exclusively
from other patients; masking a globally normalized bank would leak query RNA.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import torch

from .contracts import AtomicCase, _floating, _identifier, _ids, validate_cases


_SCHEMA = "virtualst.fused_native_reference_bank.v001"
_MAX_PATIENTS = 64
_MAX_EXCLUDED_ELEMENTS = 20_000_000


def _owned(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone()


def _tensor_digest(tensor: torch.Tensor) -> dict[str, object]:
    array = tensor.detach().cpu().contiguous().numpy()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch."),
            "sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest()}


@dataclass(frozen=True)
class BankView:
    base_keys: torch.Tensor
    values: torch.Tensor
    value_mask: torch.Tensor
    gene_scale: torch.Tensor
    case_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    support_ids: tuple[str, ...]
    effective_fit_case_ids: tuple[str, ...]
    effective_fit_patient_ids: tuple[str, ...]
    excluded_patient_id: str | None = None


class ReferenceBank:
    """Owned finite bank plus bounded patient-excluded value/scale variants.

    State keys use numeric variant ordinals, never case/patient strings or paths.
    Keys/masks are shared once in storage; each variant stores only its allowed
    molecular rows and scale. The hard 64-patient/20M-value limits bound storage.
    """

    def __init__(
        self, base_keys: torch.Tensor, values: torch.Tensor, value_mask: torch.Tensor,
        gene_scale: torch.Tensor, patient_ids: Sequence[str], case_ids: Sequence[str],
        gene_ids: Sequence[str], *, support_ids: Sequence[str],
        feature_identities: Sequence[str], fitted_case_ids: Sequence[str],
        fitted_patient_ids: Sequence[str],
        excluded_transforms: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
        epsilon: float = 1e-6,
    ) -> None:
        if isinstance(epsilon, bool) or not math.isfinite(float(epsilon)) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.epsilon = float(epsilon)
        _floating(base_keys, "base_keys")
        _floating(values, "values")
        _floating(gene_scale, "gene_scale")
        if base_keys.ndim != 2 or min(base_keys.shape) <= 0 or values.ndim != 2 or values.shape[0] != base_keys.shape[0] or values.shape[1] <= 0:
            raise ValueError("bank base_keys/values must be nonempty aligned matrices")
        if not isinstance(value_mask, torch.Tensor) or value_mask.dtype != torch.bool or value_mask.shape != values.shape:
            raise TypeError("value_mask must be bool and match values")
        if gene_scale.shape != (values.shape[1],) or gene_scale.dtype != values.dtype:
            raise ValueError("gene_scale must match molecular value width/dtype")
        if any(tensor.device != base_keys.device for tensor in (values, value_mask, gene_scale)):
            raise ValueError("bank tensors must share a device")
        if not all(bool(torch.isfinite(tensor).all()) for tensor in (base_keys, values, gene_scale)) or bool((gene_scale <= 0).any()):
            raise ValueError("bank tensors must be finite and gene_scale positive")
        if bool((values[~value_mask] != 0).any()):
            raise ValueError("missing reference values must be zero with an explicit false mask")
        rows, genes = values.shape
        self.gene_ids = _ids(gene_ids, genes, "gene_ids")
        self.patient_ids = tuple(_identifier(value, "patient_ids") for value in patient_ids)
        self.case_ids = tuple(_identifier(value, "case_ids") for value in case_ids)
        self.support_ids = tuple(_identifier(value, "support_ids") for value in support_ids)
        if not (len(self.patient_ids) == len(self.case_ids) == len(self.support_ids) == rows):
            raise ValueError("row identity lengths must match bank rows")
        if len(set(zip(self.case_ids, self.support_ids))) != rows:
            raise ValueError("case/support row identities must be unique")
        self.fitted_case_ids = _ids(fitted_case_ids, len(set(self.case_ids)), "fitted_case_ids")
        self.fitted_patient_ids = _ids(fitted_patient_ids, len(set(self.patient_ids)), "fitted_patient_ids")
        if set(self.fitted_case_ids) != set(self.case_ids) or set(self.fitted_patient_ids) != set(self.patient_ids):
            raise ValueError("fitted identities must exactly match the supplied rows")
        case_patient: dict[str, str] = {}
        for case_id, patient_id in zip(self.case_ids, self.patient_ids):
            if case_id in case_patient and case_patient[case_id] != patient_id:
                raise ValueError("one case cannot belong to multiple patient groups")
            case_patient[case_id] = patient_id
        self.feature_identities = _ids(feature_identities, len(feature_identities), "feature_identities")
        if len(self.feature_identities) != 1:
            raise ValueError("one shared base-feature recipe/basis identity must be declared")
        if len(self.fitted_patient_ids) > _MAX_PATIENTS or set(excluded_transforms) != set(self.fitted_patient_ids):
            raise ValueError("one complete excluded transform per fitting patient is required (at most 64)")
        excluded_entries = sum(int(pair[0].numel()) + int(pair[1].numel()) for pair in excluded_transforms.values())
        if excluded_entries > _MAX_EXCLUDED_ELEMENTS:
            raise ValueError("patient-excluded transforms exceed the 20M-element storage bound")
        self.base_keys, self.values = _owned(base_keys), _owned(values)
        self.value_mask, self.gene_scale = _owned(value_mask), _owned(gene_scale)
        self._excluded: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for patient_id in self.fitted_patient_ids:
            variant_values, variant_scale = excluded_transforms[patient_id]
            allowed = self.allowed(patient_id)
            _floating(variant_values, "excluded values")
            _floating(variant_scale, "excluded gene_scale")
            if variant_values.shape != (int(allowed.sum()), genes) or variant_values.dtype != values.dtype or variant_scale.shape != (genes,) or variant_scale.dtype != values.dtype:
                raise ValueError("excluded transform shape/dtype does not match allowed bank rows")
            if variant_values.device != base_keys.device or variant_scale.device != base_keys.device:
                raise ValueError("excluded transforms must share the bank device")
            if not bool(torch.isfinite(variant_values).all()) or not bool(torch.isfinite(variant_scale).all()) or bool((variant_scale <= 0).any()):
                raise ValueError("excluded transform must be finite with positive scale")
            if bool((variant_values[~self.value_mask[allowed]] != 0).any()):
                raise ValueError("excluded missing reference values must remain zero")
            self._excluded[patient_id] = (_owned(variant_values), _owned(variant_scale))

    @classmethod
    def from_cases(cls, cases: Sequence[AtomicCase], gene_ids: Sequence[str], *, epsilon: float = 1e-6) -> ReferenceBank:
        cases = validate_cases(cases, require_truth=True)
        genes = _ids(gene_ids, cases[0].targets.shape[1], "gene_ids")
        if isinstance(epsilon, bool) or not math.isfinite(float(epsilon)) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        patients = tuple(dict.fromkeys(case.patient_id for case in cases))
        if len(patients) > _MAX_PATIENTS:
            raise ValueError("reference bank supports at most 64 fitting patient groups")
        rows = sum(case.n_supports for case in cases)
        variant_elements = sum((rows - sum(case.n_supports for case in cases if case.patient_id == patient)) * len(genes) + len(genes) for patient in patients)
        if variant_elements > _MAX_EXCLUDED_ELEMENTS:
            raise ValueError("patient-excluded transforms exceed the 20M-element storage bound")
        base_keys = torch.cat([case.aggregate(case.features) / case.row_mass.to(case.features.dtype)[:, None] for case in cases])
        value_mask = torch.cat([case.observed for case in cases])

        def transform(allowed_cases: Sequence[AtomicCase]) -> tuple[torch.Tensor, torch.Tensor]:
            target = cases[0].targets
            if not allowed_cases:
                return target.new_empty((0, len(genes))), target.new_full((len(genes),), float(epsilon))
            patient_means, patient_present = [], []
            for patient in dict.fromkeys(case.patient_id for case in allowed_cases):
                patient_cases = [case for case in allowed_cases if case.patient_id == patient]
                density = torch.cat([torch.where(case.observed, case.targets, torch.zeros_like(case.targets)) / case.row_mass.to(target.dtype)[:, None] for case in patient_cases])
                mask = torch.cat([case.observed for case in patient_cases])
                observed_count = mask.sum(0)
                patient_means.append(density.sum(0) / observed_count.clamp_min(1).to(target.dtype))
                patient_present.append(observed_count > 0)
            means, present = torch.stack(patient_means), torch.stack(patient_present)
            scale = (means.sum(0) / present.sum(0).clamp_min(1).to(target.dtype)).clamp_min(float(epsilon))
            transformed = torch.cat([torch.where(case.observed, case.targets / (case.row_mass.to(target.dtype)[:, None] * scale) - 1., torch.zeros_like(case.targets)) for case in allowed_cases])
            return transformed, scale

        values, scale = transform(cases)
        excluded = {patient: transform(tuple(case for case in cases if case.patient_id != patient)) for patient in patients}
        return cls(base_keys, values, value_mask, scale,
                   [case.patient_id for case in cases for _ in range(case.n_supports)],
                   [case.case_id for case in cases for _ in range(case.n_supports)], genes,
                   support_ids=[support for case in cases for support in case.support_ids],
                   feature_identities=tuple(dict.fromkeys(case.feature_identity for case in cases)),
                   fitted_case_ids=tuple(case.case_id for case in cases), fitted_patient_ids=patients,
                   excluded_transforms=excluded, epsilon=epsilon)

    def allowed(self, exclude_patient: str | None = None) -> torch.Tensor:
        if exclude_patient is not None:
            _identifier(exclude_patient, "exclude_patient")
        return torch.tensor([patient != exclude_patient for patient in self.patient_ids], dtype=torch.bool, device=self.base_keys.device)

    def view(self, exclude_patient: str | None = None) -> BankView:
        allowed = self.allowed(exclude_patient)
        indices = allowed.nonzero(as_tuple=True)[0]
        if exclude_patient in self._excluded:
            values, scale = self._excluded[exclude_patient]
        else:
            values, scale = self.values, self.gene_scale
        row_indices = indices.detach().cpu().tolist()
        case_ids = tuple(self.case_ids[index] for index in row_indices)
        patient_ids = tuple(self.patient_ids[index] for index in row_indices)
        return BankView(self.base_keys.index_select(0, indices), _owned(values),
                        self.value_mask.index_select(0, indices), _owned(scale),
                        case_ids, patient_ids, tuple(self.support_ids[index] for index in row_indices),
                        tuple(case_id for case_id in self.fitted_case_ids if case_id in set(case_ids)),
                        tuple(patient for patient in self.fitted_patient_ids if patient != exclude_patient),
                        exclude_patient)

    def state_dict(self) -> dict[str, torch.Tensor]:
        state = {"base_keys": _owned(self.base_keys), "values": _owned(self.values),
                 "value_mask": _owned(self.value_mask), "gene_scale": _owned(self.gene_scale)}
        for index, patient in enumerate(self.fitted_patient_ids):
            values, scale = self._excluded[patient]
            state[f"excluded_{index:04d}_values"] = _owned(values)
            state[f"excluded_{index:04d}_gene_scale"] = _owned(scale)
        return state

    def metadata(self) -> dict[str, object]:
        body: dict[str, object] = {
            "schema": _SCHEMA, "epsilon": self.epsilon, "gene_ids": list(self.gene_ids),
            "patient_ids": list(self.patient_ids), "case_ids": list(self.case_ids),
            "support_ids": list(self.support_ids), "feature_identities": list(self.feature_identities),
            "fitted_case_ids": list(self.fitted_case_ids), "fitted_patient_ids": list(self.fitted_patient_ids),
            "normalization": "patient_equal_observed_mean_native_count_per_support_mass_then_ratio_minus_one",
            "patient_exclusion": "refit_scale_and_values_using_only_other_patient_groups",
            "support_convention": "fixed_nonnegative_COO_W_row_mass_positive",
            "storage_limits": {"max_patients": _MAX_PATIENTS, "max_excluded_elements": _MAX_EXCLUDED_ELEMENTS},
            "tensors": {key: _tensor_digest(tensor) for key, tensor in self.state_dict().items()},
        }
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
        body["identity"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return body

    @property
    def identity(self) -> str:
        return str(self.metadata()["identity"])

    @classmethod
    def from_state(cls, metadata: Mapping[str, object], state: Mapping[str, torch.Tensor]) -> ReferenceBank:
        if not isinstance(metadata, Mapping) or metadata.get("schema") != _SCHEMA:
            raise ValueError("unsupported reference bank metadata schema")
        patients = metadata["fitted_patient_ids"]
        expected = {"base_keys", "values", "value_mask", "gene_scale"}
        expected.update(f"excluded_{index:04d}_{name}" for index in range(len(patients)) for name in ("values", "gene_scale"))
        if set(state) != expected:
            raise ValueError("reference state has missing or undeclared tensor members")
        bank = cls(state["base_keys"], state["values"], state["value_mask"], state["gene_scale"],
                   metadata["patient_ids"], metadata["case_ids"], metadata["gene_ids"],
                   support_ids=metadata["support_ids"], feature_identities=metadata["feature_identities"],
                   fitted_case_ids=metadata["fitted_case_ids"], fitted_patient_ids=patients,
                   excluded_transforms={patient: (state[f"excluded_{index:04d}_values"], state[f"excluded_{index:04d}_gene_scale"]) for index, patient in enumerate(patients)},
                   epsilon=metadata["epsilon"])
        if bank.metadata() != dict(metadata):
            raise ValueError("reference metadata/tensor identity mismatch")
        return bank
