"""Source defaults; these are not released real-data hyperparameters."""
from dataclasses import dataclass
import math
from ..image_context_measure_v002.contracts import Graph, Scene, FitScene


@dataclass(frozen=True)
class ProjectionConfig:
    genes: tuple
    embedding_dim: int = 768
    frozen_width: int = 8
    learned_width: int = 8
    seed: int = 41
    epsilon: float = 1e-8
    ridge: float = 1e-3
    scale_floor: float = 1e-4
    trust: float = 1e-4
    head_steps: int = 16
    head_backtracks: int = 8
    head_tolerance: float = 1e-6
    outer_steps: int = 2
    outer_backtracks: int = 4
    step_size: float = 1e-3
    max_step_norm: float = .1
    row_block: int = 16

    def validate(self):
        if not isinstance(self.genes, tuple) or not self.genes or len(set(self.genes)) != len(self.genes):
            raise ValueError('Unique nonempty gene tuple required')
        for name in ('embedding_dim', 'frozen_width', 'learned_width', 'head_steps', 'head_backtracks', 'outer_steps', 'outer_backtracks', 'row_block'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(name)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError('seed')
        for name in ('epsilon', 'ridge', 'scale_floor', 'trust', 'head_tolerance', 'step_size', 'max_step_norm'):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(name)
        return self
