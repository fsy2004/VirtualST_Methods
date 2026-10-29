"""Shared immutable observation semantics, separate from H evidence and truth.

These are declared provenance IDs, not proof of physical calibration, assay
equivalence or raw-count origin. Unknown physical flags belong elsewhere.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from collections.abc import Mapping


OBSERVATION_KEYS = frozenset(("assay_id", "count_unit_id", "capture_convention_id"))


@dataclass(frozen=True)
class ObservationContract:
    assay_id: str
    count_unit_id: str
    capture_convention_id: str

    def __post_init__(self):
        if not all(isinstance(getattr(self, key), str) and getattr(self, key).strip() for key in OBSERVATION_KEYS):
            raise ValueError("explicit nonempty assay/count-unit/capture-convention IDs required")

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping | "ObservationContract") -> "ObservationContract":
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping) or set(value) != OBSERVATION_KEYS:
            raise ValueError("observation contract requires exactly assay_id, count_unit_id, capture_convention_id")
        return cls(**dict(value))

    def validate_request(self, requested: Mapping | "ObservationContract" | None = None) -> "ObservationContract":
        if requested is None:
            return self
        if self.from_dict(requested) != self:
            raise ValueError("requested observation units/convention differ from the fitted target")
        return self


def normalize_observation_contract(value: Mapping | ObservationContract) -> dict[str, str]:
    """Normalize a typed contract or mapping for JSON-compatible family state."""
    return ObservationContract.from_dict(value).to_dict()
