"""Canonical current-response tensor geometry; original FitConfig owns eta."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class TensorMetricConfig:
    max_resident_bytes: int
    max_operations: int
    external_reserved_bytes: int
    tau: float = 1.
    metric_rtol: float = 1e-10
    tangent_rtol: float = 1e-10
    stationary_atol: float = 1e-12
    stationary_rtol: float = 1e-10

    def __post_init__(self):
        if type(self.tau) not in (int, float) or self.tau != 1.:
            raise ValueError('This tensor recipe requires canonical tau=1')
        for key in ('max_resident_bytes', 'max_operations'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError('Positive integer tensor '+key+' required')
        if (type(self.external_reserved_bytes) is not int
                or not 0 <= self.external_reserved_bytes <= self.max_resident_bytes):
            raise ValueError('Bounded nonnegative opaque reservation required')
        for key in ('metric_rtol', 'tangent_rtol', 'stationary_rtol'):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1e-6:
                raise ValueError('Finite positive bounded tensor '+key+' required')
        if (type(self.stationary_atol) not in (int, float)
                or not math.isfinite(self.stationary_atol) or self.stationary_atol < 0):
            raise ValueError('Finite nonnegative tensor stationary_atol required')

    def to_dict(self):
        return asdict(self)
