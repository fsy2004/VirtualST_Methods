"""A1 scalar energy replay; original fit configuration owns all rates."""
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class EnergyReplayConfig:
    max_extra_bytes: int
    max_cases: int = 1024

    def __post_init__(self):
        for name in ('max_extra_bytes','max_cases'):
            if type(getattr(self,name)) is not int or getattr(self,name)<1:
                raise ValueError('Positive exact integer energy replay '+name+' required')

    def to_dict(self):
        return asdict(self)
