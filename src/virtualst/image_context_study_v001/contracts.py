"""Standard-library-only prospective study contract."""
from dataclasses import dataclass, asdict
import math
import re

ARMS = {'dynamic': ('dynamic', 4, False), 'fixed_smallK': ('fixed', 4, False),
        'fixed_wideK': ('fixed', 7, False), 'local_dynamic': ('local', 4, False),
        'flexible_context_direct': ('direct', 4, False),
        'frozen_image_direct': ('direct', 4, True)}


@dataclass(frozen=True)
class StudyPlan:
    genes: tuple
    fit_ids: tuple
    held_ids: tuple
    identity: dict
    data_pins: dict
    panel_pin: dict
    split_pin: dict
    steps: int
    lr: float
    seconds_per_arm: float
    seed: int = 41
    primary_reference: str = 'frozen_image_direct'

    def validate(self):
        if not self.genes or len(set(self.genes)) != len(self.genes):
            raise ValueError('Panel')
        ids = self.fit_ids+self.held_ids
        if any(not isinstance(c, str) or re.fullmatch(r'[A-Za-z0-9_-]+', c) is None for c in ids):
            raise ValueError('Safe case identifiers')
        if not self.fit_ids or not self.held_ids or len(set(ids)) != len(ids):
            raise ValueError('Split')
        if set(self.identity) != set(ids) or not all(self.data_pins.values()) or not self.data_pins or not self.panel_pin or not self.split_pin:
            raise ValueError('Frozen identity and pins required')
        for item in self.identity.values():
            if not all(item.get(k) for k in ('patient_id', 'source_id', 'support_ids', 'H_identity')):
                raise ValueError('Identity binding')
        fitpatients = {self.identity[c]['patient_id'] for c in self.fit_ids}
        if fitpatients & {self.identity[c]['patient_id'] for c in self.held_ids}:
            raise ValueError('Patient split leakage')
        if type(self.steps) is not int or self.steps < 1 or not all(math.isfinite(x) and x > 0 for x in (self.lr, self.seconds_per_arm)):
            raise ValueError('Finite training budget')
        if self.primary_reference != 'frozen_image_direct':
            raise ValueError('Prospective primary changed')
        return self

    def record(self):
        self.validate()
        return asdict(self)
