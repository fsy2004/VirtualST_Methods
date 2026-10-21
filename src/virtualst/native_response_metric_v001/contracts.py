"""Prospective optimizer settings; the original FitConfig owns operator eta."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class MetricConfig:
    tau: float
    max_resident_bytes: int
    max_operations: int
    external_reserved_bytes: int
    metric_rtol: float = 1e-10
    tangent_rtol: float = 1e-10
    stationary_atol: float = 1e-12
    stationary_rtol: float = 1e-10

    def __post_init__(self):
        for key in ('tau', 'metric_rtol', 'tangent_rtol', 'stationary_rtol'):
            v = getattr(self, key)
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError('Positive finite metric '+key+' required')
        if (type(self.stationary_atol) not in (int, float)
                or not math.isfinite(self.stationary_atol) or self.stationary_atol < 0):
            raise ValueError('Finite nonnegative stationary_atol required')
        for key in ('max_resident_bytes', 'max_operations'):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError('Positive integer metric '+key+' required')
        if type(self.external_reserved_bytes) is not int or self.external_reserved_bytes < 0:
            raise ValueError('Nonnegative integer external reservation required')
        if self.external_reserved_bytes > self.max_resident_bytes:
            raise ValueError('External reservation exceeds total metric resident limit')
        for key in ('metric_rtol', 'tangent_rtol', 'stationary_rtol'):
            if getattr(self, key) > 1e-6:
                raise ValueError('Metric arithmetic tolerance cannot exceed 1e-6')

    def to_dict(self):
        return asdict(self)
